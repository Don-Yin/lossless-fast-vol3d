"""Native NDHWC Triton GroupNorm+SiLU kernels, zero-save-y replay, and streaming inference.

Triton is imported lazily inside CUDA execution paths so importing ``lossless_fast_vol3d``
and running CPU polyphase/conversion checks work cleanly without Triton installed.
Compatible with PyTorch 2.1 (eager autograd Function) and PyTorch 2.6/2.7
(``torch.library.triton_op`` / ``custom_op`` with ``torch.compile(fullgraph=True)``).
"""

from __future__ import annotations

from functools import cache
import importlib.util
from typing import Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .polyphase import _CL, _is_compiling, _same_conv

_MODERN = torch.version.cuda is not None and hasattr(torch.library, "triton_op")
_STREAM_INFER_MAX_S = 65536


def triton_available() -> bool:
    """Return True when CUDA is active and the Triton runtime can be imported."""
    return bool(torch.cuda.is_available() and importlib.util.find_spec("triton") is not None)


_MAX_STREAM_PARTITIONS = 256
_MAX_COMBINE_ELEMS = 4096


@cache
def _kernels():
    # Triton 2.1 resolves language symbols in globals and can drop constexpr across
    # nested JIT helpers after Inductor runs in-process. Keep index math inlined and
    # keep Triton imports off the CPU import path.
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def _moments(
        X, PartMean, PartM2, S, blocks_per_pid, num_blocks,
        C: tl.constexpr, B: tl.constexpr, P: tl.constexpr,
    ):
        # Persistent-CTA Chan parallel variance: bounds workspace to <=256 L2-resident tiles.
        pid, n = tl.program_id(0), tl.program_id(1)
        b0 = pid * blocks_per_pid
        b1 = tl.minimum(num_blocks, b0 + blocks_per_pid)
        c = tl.arange(0, P)
        c_mask = c < C
        c_i64 = c[None, :].to(tl.int64)
        n_s_i64 = n.to(tl.int64) * S
        s_offs = tl.arange(0, B).to(tl.int64)
        mean_acc = tl.zeros((P,), dtype=tl.float32)
        m2_acc = tl.zeros((P,), dtype=tl.float32)
        for blk in range(b0, b1):
            s_base = blk * B
            s = s_base + s_offs
            i = (n_s_i64 + s[:, None]) * C + c_i64
            mask = (s[:, None] < S) & (c[None, :] < C)
            x = tl.load(X + i, mask, 0.0).to(tl.float32)
            cnt_acc = ((blk - b0) * B).to(tl.float32)
            cnt_blk = tl.minimum(S - s_base, B).to(tl.float32)
            m_blk = tl.sum(x, 0) / cnt_blk
            d = tl.where(mask, x - m_blk[None, :], 0.0)
            m2_blk = tl.sum(d * d, 0)
            new_cnt = cnt_acc + cnt_blk
            delta = m_blk - mean_acc
            mean_acc = mean_acc + delta * (cnt_blk / new_cnt)
            m2_acc = m2_acc + m2_blk + delta * delta * (cnt_acc * cnt_blk / new_cnt)
        j = (n.to(tl.int64) * tl.num_programs(0) + pid) * C + c.to(tl.int64)
        tl.store(PartMean + j, mean_acc, c_mask)
        tl.store(PartM2 + j, m2_acc, c_mask)

    @triton.jit
    def _combine(
        PartMean, PartM2, Mean, Rstd, eps, S, inv_group_size, blocks_per_pid, p_tiles,
        C: tl.constexpr, K: tl.constexpr, B: tl.constexpr, PK: tl.constexpr,
    ):
        # Exact Chan parallel variance merge across bounded spatial partitions and group channels.
        g, n = tl.program_id(0), tl.program_id(1)
        a = tl.arange(0, PK)
        t = a // K
        valid = t < p_tiles
        i = (n.to(tl.int64) * p_tiles + t.to(tl.int64)) * C + g * K + a % K
        stride_s = blocks_per_pid * B
        s_start = t.to(tl.int64) * stride_s
        count = tl.where(valid, tl.maximum(0, tl.minimum(S - s_start, stride_s)).to(tl.float32), 0.0)
        m = tl.load(PartMean + i, valid, 0.0)
        m2 = tl.load(PartM2 + i, valid, 0.0)
        mean = tl.sum(count * m, 0) * inv_group_size
        d = tl.where(valid, m - mean, 0.0)
        var = tl.sum(m2 + count * d * d, 0) * inv_group_size
        j = n.to(tl.int64) * (C // K) + g
        tl.store(Mean + j, mean)
        tl.store(Rstd + j, 1.0 / tl.sqrt(var + eps))

    @triton.jit
    def _bwd_partial(
        X, W, Bias, M, R, DY, Partial, S, blocks_per_pid, num_blocks,
        C: tl.constexpr, K: tl.constexpr, B: tl.constexpr, P: tl.constexpr,
    ):
        # Persistent-CTA backward partial accumulation: loads affine/moments once per CTA
        # and keeps workspace <=256 L2-resident tiles instead of O(S/B) HBM traffic.
        pid, n = tl.program_id(0), tl.program_id(1)
        b0 = pid * blocks_per_pid
        b1 = tl.minimum(num_blocks, b0 + blocks_per_pid)
        c = tl.arange(0, P)
        c_mask = c < C
        c_i64 = c[None, :].to(tl.int64)
        n_s_i64 = n.to(tl.int64) * S
        s_offs = tl.arange(0, B).to(tl.int64)
        g = n.to(tl.int64) * (C // K) + (c // K).to(tl.int64)
        m = tl.load(M + g, c_mask, 0.0)
        r = tl.load(R + g, c_mask, 0.0)
        w = tl.load(W + c, c_mask, 0.0)
        bias = tl.load(Bias + c, c_mask, 0.0)
        acc_dz = tl.zeros((P,), dtype=tl.float32)
        acc_du = tl.zeros((P,), dtype=tl.float32)
        for blk in range(b0, b1):
            s = blk * B + s_offs
            i = (n_s_i64 + s[:, None]) * C + c_i64
            mask = (s[:, None] < S) & (c[None, :] < C)
            x = tl.load(X + i, mask, 0.0).to(tl.float32)
            z = (x - m[None, :]) * r[None, :]
            u = z * w[None, :] + bias[None, :]
            sig = tl.sigmoid(u)
            du = tl.load(DY + i, mask, 0.0).to(tl.float32) * sig * (1.0 + u * (1.0 - sig))
            acc_dz += tl.sum(du * z, 0)
            acc_du += tl.sum(du, 0)
        j = (n.to(tl.int64) * tl.num_programs(0) + pid) * C + c.to(tl.int64)
        stride = tl.num_programs(1).to(tl.int64) * tl.num_programs(0) * C
        tl.store(Partial + j, acc_dz, c_mask)
        tl.store(Partial + stride + j, acc_du, c_mask)

    @triton.jit
    def _activation(
        X, W, Bias, M, R, Out, DY, Corr, S,
        C: tl.constexpr, K: tl.constexpr, B: tl.constexpr, P: tl.constexpr, PASS: tl.constexpr,
    ):
        t, n = tl.program_id(0), tl.program_id(1)
        s = t.to(tl.int64) * B + tl.arange(0, B).to(tl.int64)
        c = tl.arange(0, P)
        i = (n.to(tl.int64) * S + s[:, None]) * C + c[None, :].to(tl.int64)
        mask = (s[:, None] < S) & (c[None, :] < C)
        c_mask = c < C
        g = n.to(tl.int64) * (C // K) + (c // K).to(tl.int64)
        r = tl.load(R + g, c_mask, 0.0)
        w = tl.load(W + c, c_mask, 0.0)
        x = tl.load(X + i, mask, 0.0).to(tl.float32)
        z = (x - tl.load(M + g, c_mask, 0.0)[None, :]) * r[None, :]
        u = z * w[None, :] + tl.load(Bias + c, c_mask, 0.0)[None, :]
        sig = tl.sigmoid(u)
        if PASS == 0:
            tl.store(Out + i, u * sig, mask)
        else:
            du = tl.load(DY + i, mask, 0.0).to(tl.float32) * sig * (1.0 + u * (1.0 - sig))
            h = tl.load(Corr + g, c_mask, 0.0)
            a = tl.load(Corr + tl.num_programs(1).to(tl.int64) * (C // K) + g, c_mask, 0.0)
            dx = (du * w[None, :] - a[None, :] - z * h[None, :]) * r[None, :]
            tl.store(Out + i, dx, mask)

    @triton.jit
    def _reduce_affine(
        Partial, W, Grad, Corr, inv_group_size, p_tiles,
        N: tl.constexpr, C: tl.constexpr,
        K: tl.constexpr, PN: tl.constexpr, PK: tl.constexpr,
    ):
        g, kind = tl.program_id(0), tl.program_id(1)
        n, k = tl.arange(0, PN), tl.arange(0, PK)
        c = g * K + k
        mask = (n[:, None] < N) & (k[None, :] < K)
        base = (kind * N + n[:, None]).to(tl.int64) * p_tiles * C + c[None, :].to(tl.int64)
        a = tl.zeros((PN, PK), dtype=tl.float32)
        for pt in range(0, p_tiles):
            a += tl.load(Partial + base + pt * C, mask, 0.0)
        w = tl.load(W + c, k < K, 0.0)
        tl.store(Grad + kind * C + c, tl.sum(a, 0), k < K)
        tl.store(Corr + (kind * N + n) * (C // K) + g, tl.sum(a * w[None, :], 1) * inv_group_size, n < N)

    @triton.jit
    def _infer_streaming(
        X, W, Bias, Out, eps, S,
        C: tl.constexpr, K: tl.constexpr, B: tl.constexpr, PK: tl.constexpr,
    ):
        # Single-launch zero-workspace streaming inference kernel using Chan's
        # parallel variance recurrence in FP32 registers. Safe when Out aliases X.
        g, n = tl.program_id(0), tl.program_id(1)
        k = tl.arange(0, PK)
        k_mask = k < K
        c = g * K + k
        c_i64 = c[None, :].to(tl.int64)
        n_s_i64 = n.to(tl.int64) * S
        s_offs = tl.arange(0, B).to(tl.int64)
        acc_s = tl.zeros([PK], dtype=tl.float32)
        acc_mean = tl.zeros([PK], dtype=tl.float32)
        acc_m2 = tl.zeros([PK], dtype=tl.float32)
        for s0 in range(0, S, B):
            s = s0 + s_offs
            mask = (s[:, None] < S) & k_mask[None, :]
            idx = (n_s_i64 + s[:, None]) * C + c_i64
            x = tl.load(X + idx, mask, 0.0).to(tl.float32)
            tile_s = tl.minimum(S - s0, B).to(tl.float32)
            tile_mean = tl.sum(x, 0) / tile_s
            dx = tl.where(mask, x - tile_mean[None, :], 0.0)
            tile_m2 = tl.sum(dx * dx, 0)
            new_s = acc_s + tile_s
            delta = tile_mean - acc_mean
            acc_mean = acc_mean + delta * (tile_s / new_s)
            acc_m2 = acc_m2 + tile_m2 + delta * delta * (acc_s * tile_s / new_s)
            acc_s = new_s
        s_total = tl.sum(tl.where(k == 0, acc_s, 0.0), 0)
        group_mean = tl.sum(tl.where(k_mask, acc_mean, 0.0), 0) / K
        d_ch = tl.where(k_mask, acc_mean - group_mean, 0.0)
        group_var = tl.sum(tl.where(k_mask, acc_m2 + s_total * d_ch * d_ch, 0.0), 0) / (s_total * K)
        rstd = 1.0 / tl.sqrt(group_var + eps)
        w = tl.load(W + c, k_mask, 0.0).to(tl.float32)
        bias = tl.load(Bias + c, k_mask, 0.0).to(tl.float32)
        for s0 in range(0, S, B):
            s = s0 + s_offs
            mask = (s[:, None] < S) & k_mask[None, :]
            idx = (n_s_i64 + s[:, None]) * C + c_i64
            x = tl.load(X + idx, mask, 0.0).to(tl.float32)
            u = (x - group_mean) * rstd * w[None, :] + bias[None, :]
            tl.store(Out + idx, u * tl.sigmoid(u), mask)

    return _moments, _combine, _bwd_partial, _activation, _reduce_affine, _infer_streaming


def _pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


def _shape(x: Tensor, groups: int):
    n, c, d, h, w = x.shape
    s = d * h * w
    p = _pow2(c)
    b = max(1, 8192 // p)
    return n, s, c, c // groups, b, p, (s + b - 1) // b


def _partition_tiles(num_blocks: int, k: int) -> tuple[int, int]:
    max_tiles = max(1, min(_MAX_STREAM_PARTITIONS, _MAX_COMBINE_ELEMS // k))
    blocks_per_pid = max(1, (num_blocks + max_tiles - 1) // max_tiles)
    p_tiles = (num_blocks + blocks_per_pid - 1) // blocks_per_pid
    return blocks_per_pid, p_tiles


@cache
def _wrapped_kernels():
    """Cache ``torch.library.wrap_triton`` wrappers once for ``torch.compile`` tracing."""
    return tuple(torch.library.wrap_triton(k) for k in _kernels())


def _launch_idx(idx: int, *, wrapped: bool = False):
    return _wrapped_kernels()[idx] if (_MODERN and wrapped) else _kernels()[idx]


def _replay_raw(
    x: Tensor,
    w: Tensor,
    bias: Tensor,
    mean: Tensor,
    rstd: Tensor,
    out_dtype: torch.dtype | None = None,
    *,
    wrapped: bool = False,
) -> Tensor:
    n, s, c, k, b, p, t = _shape(x, mean.size(1))
    dtype = x.dtype if out_dtype is None else out_dtype
    y = (
        torch.empty_like(x)
        if dtype == x.dtype
        else torch.empty(x.shape, device=x.device, dtype=dtype, memory_format=_CL)
    )
    _launch_idx(3, wrapped=wrapped)[t, n](
        x, w, bias, mean, rstd, y, None, None, s,
        c, k, b, p, 0, num_warps=4, num_stages=2,
    )
    return y


def _replay_impl(x: Tensor, w: Tensor, bias: Tensor, mean: Tensor, rstd: Tensor) -> Tensor:
    return _replay_raw(x, w, bias, mean, rstd, wrapped=True)


def _norm_raw(
    x: Tensor,
    w: Tensor,
    bias: Tensor,
    groups: int,
    eps: float,
    out_dtype: torch.dtype | None = None,
    *,
    wrapped: bool = False,
) -> Tuple[Tensor, Tensor, Tensor]:
    n, s, c, k, b, p, t = _shape(x, groups)
    blocks_per_pid, p_tiles = _partition_tiles(t, k)
    part_mean = w.new_empty((n, p_tiles, c))
    part_m2 = torch.empty_like(part_mean)
    mean = w.new_empty((n, groups))
    rstd = torch.empty_like(mean)
    _launch_idx(0, wrapped=wrapped)[p_tiles, n](
        x, part_mean, part_m2, s, blocks_per_pid, t, c, b, p, num_warps=4, num_stages=2,
    )
    _launch_idx(1, wrapped=wrapped)[groups, n](
        part_mean, part_m2, mean, rstd, eps, s, 1.0 / float(s * k), blocks_per_pid, p_tiles,
        c, k, b, _pow2(p_tiles * k), num_warps=4,
    )
    if _MODERN and wrapped and (out_dtype is None or out_dtype == x.dtype):
        return _replay(x, w, bias, mean, rstd), mean, rstd
    return _replay_raw(x, w, bias, mean, rstd, out_dtype=out_dtype, wrapped=wrapped), mean, rstd


def _norm_impl(x: Tensor, w: Tensor, bias: Tensor, groups: int, eps: float) -> Tuple[Tensor, Tensor, Tensor]:
    return _norm_raw(x, w, bias, groups, eps, wrapped=True)


def _norm_backward_raw(
    x: Tensor,
    w: Tensor,
    bias: Tensor,
    mean: Tensor,
    rstd: Tensor,
    dy: Tensor,
    *,
    clone_db: bool = True,
) -> Tuple[Tensor, Tensor, Tensor]:
    _, _, bwd_partial, activation, reduce_affine, _ = _kernels()
    groups = mean.size(1)
    n, s, c, k, b, p, t = _shape(x, groups)
    blocks_per_pid, p_tiles = _partition_tiles(t, k)
    if not dy.is_contiguous(memory_format=_CL):
        dy = dy.contiguous(memory_format=_CL)
    partial = mean.new_empty((2, n, p_tiles, c))
    grad = mean.new_empty((2, c))
    corr = mean.new_empty((2, n, groups))
    dx = torch.empty_like(x)
    with torch.cuda.device(x.device):
        bwd_partial[p_tiles, n](
            x, w, bias, mean, rstd, dy, partial, s, blocks_per_pid, t,
            c, k, b, p, num_warps=4, num_stages=2,
        )
        reduce_affine[groups, 2](
            partial, w, grad, corr, 1.0 / float(s * k), p_tiles,
            n, c, k, _pow2(n), _pow2(k), num_warps=1,
        )
        activation[t, n](
            x, w, bias, mean, rstd, dx, dy, corr, s,
            c, k, b, p, 2, num_warps=4, num_stages=2,
        )
    return dx, grad[0], (grad[1].clone() if clone_db else grad[1])


def _norm_backward_impl(
    x: Tensor, w: Tensor, bias: Tensor, mean: Tensor, rstd: Tensor, dy: Tensor,
) -> Tuple[Tensor, Tensor, Tensor]:
    return _norm_backward_raw(x, w, bias, mean, rstd, dy, clone_db=True)


def _zero_impl(
    x: Tensor, w: Tensor, b: Tensor, kernel: Tensor, bias: Tensor, groups: int, eps: float,
) -> Tuple[Tensor, Tensor, Tensor]:
    y, mean, rstd = _norm(x, w, b, groups, eps)
    if y.dtype != kernel.dtype:
        y = y.to(kernel.dtype)
    return F.conv3d(y, kernel, bias, padding=1), mean, rstd


def _save(ctx, inputs, output):
    _, mean, rstd = output
    ctx.mark_non_differentiable(mean, rstd)
    ctx.save_for_backward(*inputs[:3], mean, rstd, inputs[3] if len(inputs) == 7 else None)


def _backward(ctx, dout, _dm, _dr, *, eager: bool = False):
    x, w, b, mean, rstd, kernel = ctx.saved_tensors
    need_x, need_w, need_b = ctx.needs_input_grad[:3]
    need_dy = need_x or need_w or need_b
    use_eager = eager or not _MODERN
    if kernel is None:
        if not need_dy:
            return (None, None, None, None, None)
        dx, dw, db = (
            _norm_backward_raw(x, w, b, mean, rstd, dout, clone_db=False)
            if use_eager
            else _norm_backward(x, w, b, mean, rstd, dout)
        )
        return (
            dx if need_x else None,
            dw if need_w else None,
            db if need_b else None,
            None,
            None,
        )
    need_dk, need_dbias = ctx.needs_input_grad[3], ctx.needs_input_grad[4]
    if not (need_dy or need_dk or need_dbias):
        return (None, None, None, None, None, None, None)
    if need_dk:
        y = (
            _replay_raw(x, w, b, mean, rstd, out_dtype=kernel.dtype)
            if use_eager
            else _replay(x, w, b, mean, rstd).to(kernel.dtype)
        )
        dy, dk, dbias = torch.ops.aten.convolution_backward.default(
            dout, y, kernel, [kernel.size(0)], [1] * 3, [1] * 3, [1] * 3,
            False, [0] * 3, 1, [need_dy, True, need_dbias],
        )
        del y
    else:
        # Frozen Conv3d weights (FiLM / Norm-Steering / LoRA / adapters):
        # dgrad depends only on (dout, kernel), skipping both GN+SiLU replay and 3D wgrad.
        dy = F.conv_transpose3d(dout, kernel, padding=1) if need_dy else None
        dk = None
        dbias = (
            dout.sum(dim=(0, 2, 3, 4), dtype=torch.float32).to(dout.dtype)
            if need_dbias
            else None
        )
    if need_dy:
        assert dy is not None
        dx, dw, db = (
            _norm_backward_raw(x, w, b, mean, rstd, dy, clone_db=False)
            if use_eager
            else _norm_backward(x, w, b, mean, rstd, dy)
        )
        del dy
    else:
        dx = dw = db = None
    return (
        dx if need_x else None,
        dw if need_w else None,
        db if need_b else None,
        dk,
        dbias,
        None,
        None,
    )


_replay = _replay_impl
_norm = _norm_impl
_zero = _zero_impl
_norm_backward = _norm_backward_impl
_OPS_REGISTERED = False


def _ensure_modern_ops() -> None:
    """Register triton_op/custom_op lazily so CPU-only jobs never import triton/inductor."""
    global _OPS_REGISTERED, _replay, _norm, _zero, _norm_backward
    if _OPS_REGISTERED or not _MODERN:
        return
    # AOTAutograd must not save y across the convolution boundary. Expose only
    # the activation replay and standalone normalization to Triton lowering.
    _replay = torch.library.triton_op("lossless_fast_vol3d::replay", mutates_args=())(_replay_impl)
    _norm = torch.library.triton_op("lossless_fast_vol3d::gn_silu", mutates_args=())(_norm_impl)
    _zero = torch.library.custom_op("lossless_fast_vol3d::zero_save", mutates_args=())(_zero_impl)
    _norm_backward = torch.library.custom_op("lossless_fast_vol3d::gn_silu_backward", mutates_args=())(_norm_backward_impl)

    @_zero.register_fake
    def _fake_zero(x, w, b, kernel, bias, groups, eps):
        stats = w.new_empty((x.size(0), groups))
        out = kernel.new_empty((x.size(0), kernel.size(0), *x.shape[2:]))
        return out.to(memory_format=_CL), stats, torch.empty_like(stats)

    @_norm_backward.register_fake
    def _fake_backward(x, w, bias, mean, rstd, dy):
        return torch.empty_like(x), torch.empty_like(w), torch.empty_like(bias)

    _norm.register_autograd(_backward, setup_context=_save)
    _zero.register_autograd(_backward, setup_context=_save)
    _OPS_REGISTERED = True


class _Eager(torch.autograd.Function):
    """Direct eager autograd path bypassing ``torch.library.custom_op`` boxing overhead."""

    @staticmethod
    def forward(ctx, *inputs):
        device = inputs[0].device
        ctx.device = device
        with torch.cuda.device(device):
            if len(inputs) == 7:
                x, w, b, kernel, bias, groups, eps = inputs
                y, mean, rstd = _norm_raw(x, w, b, groups, eps, out_dtype=kernel.dtype)
                output = (F.conv3d(y, kernel, bias, padding=1), mean, rstd)
            else:
                x, w, b, groups, eps = inputs
                output = _norm_raw(x, w, b, groups, eps)
        _save(ctx, inputs, output)
        return output

    @staticmethod
    def backward(ctx, *grads):
        with torch.cuda.device(ctx.device):
            return _backward(ctx, *grads, eager=True)


def _validate_inputs(x: Tensor, weight: Tensor, bias: Tensor, num_groups: int) -> Tensor:
    if not x.is_cuda or x.ndim != 5 or x.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("expected 5D FP32/FP16/BF16 CUDA input")
    c = x.size(1)
    if not 1 <= c <= 512 or c % num_groups != 0 or x.numel() <= 0:
        raise ValueError("channel mismatch or empty input tensor")
    if weight.shape != (c,) or bias.shape != (c,):
        raise ValueError("expected 1D affine parameters matching input channels")
    for p in (weight, bias):
        if p.dtype != torch.float32 or p.device != x.device or not p.is_contiguous():
            raise ValueError("expected contiguous FP32 affine on input device")
    return x if x.is_contiguous(memory_format=_CL) else x.contiguous(memory_format=_CL)


def fused_group_norm_silu_infer(
    x: Tensor,
    weight: Tensor,
    bias: Tensor,
    num_groups: int,
    eps: float = 1e-5,
    *,
    inplace: bool = False,
    streaming: bool | None = None,
    out_dtype: torch.dtype | None = None,
) -> Tensor:
    """No-grad NDHWC Triton GroupNorm+SiLU inference with zero-workspace streaming option.

    When ``streaming`` is ``True`` (or ``None`` with ``inplace=True`` or spatial
    volume ``D*H*W <= 65536``), executes a single-launch Chan-variance streaming
    kernel that allocates zero statistics workspace and supports safe ``inplace=True``.
    For larger volumes with ``inplace=False``, uses the SM-parallel tiled path
    without saving autograd state.
    """
    x = _validate_inputs(x, weight, bias, num_groups)
    n, c, d, h, w = x.shape
    s = d * h * w
    k = c // num_groups
    dtype = x.dtype if out_dtype is None else out_dtype
    use_streaming = (inplace or s <= _STREAM_INFER_MAX_S) if streaming is None else streaming
    if inplace and not use_streaming:
        raise ValueError("inplace=True requires streaming=True")
    if inplace and dtype != x.dtype:
        raise ValueError("inplace=True requires out_dtype matching x.dtype")
    if use_streaming:
        _, _, _, _, _, infer_streaming = _kernels()
        pk = _pow2(k)
        b = min(256, max(16, 4096 // pk))
        if inplace:
            out = x
        elif dtype == x.dtype:
            out = torch.empty_like(x)
        else:
            out = torch.empty(x.shape, device=x.device, dtype=dtype, memory_format=_CL)
        with torch.cuda.device(x.device):
            infer_streaming[num_groups, n](
                x, weight, bias, out, eps, s, c, k, b, pk, num_warps=4, num_stages=2,
            )
        return out
    with torch.cuda.device(x.device):
        y, _, _ = _norm_raw(x, weight, bias, num_groups, eps, out_dtype=dtype)
    return y


def _check_pair(norm: nn.GroupNorm, conv: nn.Conv3d) -> None:
    if not norm.affine or not 1 <= norm.num_channels <= 512 or norm.num_channels != conv.in_channels:
        raise ValueError("expected affine GroupNorm matching 1..512 convolution input channels")
    if not _same_conv(conv) or conv.bias is None or conv.groups != 1:
        raise ValueError("expected biased dense zero-padded 3x3x3 convolution with unit stride and dilation")


def _cast_conv_params(conv: nn.Conv3d, dtype: torch.dtype) -> Tuple[Tensor, Tensor]:
    """Cast Conv3d weight/bias to ``dtype`` with version-checked caching for frozen convs."""
    w, b = conv.weight, conv.bias
    assert b is not None
    if w.dtype == dtype and b.dtype == dtype:
        return w, b
    if not _is_compiling() and not w.requires_grad and not b.requires_grad:
        key = (dtype, w.device, w.data_ptr(), b.data_ptr(), w._version, b._version)
        cached = getattr(conv, "_vol3d_cast_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1], cached[2]
        wc, bc = w.to(dtype), b.to(dtype)
        conv._vol3d_cast_cache = (key, wc, bc)
        return wc, bc
    return w.to(dtype), b.to(dtype)


def _fused(x: Tensor, norm: nn.GroupNorm, conv: nn.Conv3d | None = None) -> Tensor:
    if norm.weight is None or norm.bias is None or x.size(1) != norm.num_channels:
        raise ValueError("channel mismatch or non-affine GroupNorm")
    x = _validate_inputs(x, norm.weight, norm.bias, norm.num_groups)
    if not torch.is_grad_enabled() and not _is_compiling():
        if conv is None:
            return fused_group_norm_silu_infer(x, norm.weight, norm.bias, norm.num_groups, norm.eps)
        dtype = torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else x.dtype
        wc, bc = _cast_conv_params(conv, dtype)
        y = fused_group_norm_silu_infer(
            x, norm.weight, norm.bias, norm.num_groups, norm.eps, out_dtype=dtype,
        )
        return F.conv3d(y, wc, bc, padding=1)
    compiling = _MODERN and _is_compiling()
    if compiling and not _OPS_REGISTERED:
        _ensure_modern_ops()
    args = (x, norm.weight, norm.bias)
    if conv is not None:
        dtype = torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else x.dtype
        args += _cast_conv_params(conv, dtype)
    if compiling:
        op = _zero if conv is not None else _norm
        return op(*args, norm.num_groups, norm.eps)[0]
    return _Eager.apply(*args, norm.num_groups, norm.eps)[0]


class TritonFusedGroupNormSiLU(nn.GroupNorm):
    """Affine GroupNorm and SiLU in physical NDHWC, with FP32 Chan reductions."""

    def __init__(self, groups: int, channels: int, eps: float = 1e-5) -> None:
        if not 1 <= channels <= 512:
            raise ValueError("expected 1..512 channels")
        super().__init__(groups, channels, eps)
        if _MODERN and torch.cuda.is_available():
            _ensure_modern_ops()

    def forward(self, x: Tensor) -> Tensor:
        return _fused(x, self)


class ZeroSaveGNSiLUConv3d(nn.Module):
    """Replay only the GN-SiLU activation in backward, never saving y across Conv3d."""

    def __init__(self, norm: nn.GroupNorm, conv: nn.Conv3d) -> None:
        super().__init__()
        _check_pair(norm, conv)
        self.norm, self.conv = norm, conv
        if _MODERN and torch.cuda.is_available():
            _ensure_modern_ops()

    def forward(self, x: Tensor) -> Tensor:
        return _fused(x, self.norm, self.conv)
