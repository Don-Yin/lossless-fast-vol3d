"""Lossless 3D inference engine: pre-folded polyphase upsampling, streaming NDHWC GN, and CUDA Graphs.

Triton is imported lazily inside GPU-only kernel factories so CPU and macOS callers
import this module with zero Triton dependency.
"""

from __future__ import annotations

import importlib.util
from contextlib import nullcontext
from dataclasses import dataclass
from functools import cache
from typing import Any, Callable

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from dataclasses import asdict
from .convert import _infer_device, configure_cuda_backend
from .kernels import _MODERN, triton_available
from .polyphase import (
    _CL,
    PolyphaseNearestConv3d,
    _is_compiling,
    _same_conv,
    _transfer_hooks,
    fold_nearest_weight,
)

_MAX_INFER_TRITON_CHANNELS = 2048
_MAX_STREAM_PARTITIONS = 256
_MAX_COMBINE_ELEMS = 8192
# Check spec once without importing triton; avoids importlib calls inside torch.compile graphs.
_TRITON_INSTALLED = importlib.util.find_spec("triton") is not None
_LEGACY_CUDNN_32BIT = (torch.backends.cudnn.version() or 0) < 90000


def _safe_conv3d(conv: nn.Conv3d, x: Tensor) -> Tensor:
    # 1x1x1 pointwise Conv3d on NDHWC is an exact cuBLAS GEMM (avoids cuDNN 8.x >=2 GiB
    # illegal memory access on 1x1x1 FP32 shortcuts like MAISI dec.7 = 2.94 GiB).
    if (
        conv.kernel_size == (1, 1, 1)
        and conv.stride == (1, 1, 1)
        and conv.padding == (0, 0, 0)
        and conv.dilation == (1, 1, 1)
        and conv.groups == 1
        and x.ndim == 5
        and x.is_contiguous(memory_format=_CL)
    ):
        x_cl = x.permute(0, 2, 3, 4, 1)
        w2d = conv.weight.reshape(conv.out_channels, conv.in_channels)
        return F.linear(x_cl, w2d, conv.bias).permute(0, 4, 1, 2, 3)

    # Upstream cuDNN 8.x crashes or stalls in benchmark autotuning on >=2 GiB FP32
    # channels_last_3d Conv3d (e.g. MAISI dec.7 = 2.94 GiB). Split along depth with
    # exact halo overlap so every sub-call stays <2 GiB in native channels_last_3d.
    if (
        _LEGACY_CUDNN_32BIT
        and x.is_cuda
        and x.ndim == 5
        and x.element_size() * x.numel() >= (1 << 31)
        and conv.stride == (1, 1, 1)
        and conv.dilation == (1, 1, 1)
        and conv.kernel_size[0] == 3
        and conv.padding[0] == 1
        and x.size(2) >= 4
    ):
        d = x.size(2)
        mid = d // 2
        prev_bench = torch.backends.cudnn.benchmark
        torch.backends.cudnn.benchmark = False
        try:
            y0 = conv(x[:, :, : mid + 1, :, :])[:, :, :mid, :, :]
            y1 = conv(x[:, :, mid - 1 :, :, :])[:, :, 1:, :, :]
        finally:
            torch.backends.cudnn.benchmark = prev_bench
        return torch.cat((y0, y1), dim=2).contiguous(memory_format=_CL)
    return conv(x)


def _package_version() -> str:
    from . import __version__

    return __version__


@dataclass(frozen=True)
class InferenceReport:
    """Provenance record returned on ``model._vol3d_inference_report`` after ``optimize_inference``."""

    package_version: str
    torch_version: str
    device_type: str
    triton_available: bool
    optimized: bool
    prefolded_nearest: int
    prefolded_trilinear: int
    fused_gn_silu_blocks: int
    fused_gn_standalone: int
    channels_last: bool
    compiled: bool
    fullgraph: bool
    cudnn_benchmark: bool
    allow_tf32: bool | None
    inductor_cache_disabled: bool
    maisi_save_mem_disabled: int = 0
    cuda_graph: bool = False
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["notes"] = list(self.notes)
        return data


def _pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


def _fold_nearest_weight_channel_fastest(w: Tensor) -> Tensor:
    """Fold nearest 2x + 3x3x3 conv weight into ``(pd, ph, pw, c_out)`` order for coalesced NDHWC."""
    for axis in (2, 4, 6):
        left, middle, right = w.unbind(axis)
        even = torch.stack((left, middle + right), dim=axis)
        odd = torch.stack((left + middle, right), dim=axis)
        w = torch.stack((even, odd), dim=axis)
    return w.permute(2, 4, 6, 0, 1, 3, 5, 7).flatten(0, 3)


def fold_trilinear_weight(w: Tensor, *, channel_fastest: bool = False) -> Tensor:
    """Fold 3x3x3 conv weight with 2x trilinear interpolation (``align_corners=False``).

    In 1D, for replicate-padded low-res input ``x_rep``, the 2x clamped linear upsample
    ``u[2m] = 0.25*x_rep[m-1] + 0.75*x_rep[m]`` and ``u[2m+1] = 0.75*x_rep[m] + 0.25*x_rep[m+1]``
    composes with a 3-tap kernel ``(w0, w1, w2)`` into exact 3-tap even/odd polyphase filters:
      - even: ``(0.75*w0 + 0.25*w1, 0.25*w0 + 0.75*w1 + 0.75*w2, 0.25*w2)``
      - odd:  ``(0.25*w0, 0.75*w0 + 0.75*w1 + 0.25*w2, 0.25*w1 + 0.75*w2)``
    """
    for axis in (2, 4, 6):
        w0, w1, w2 = w.unbind(axis)
        even = torch.stack(
            (0.75 * w0 + 0.25 * w1, 0.25 * w0 + 0.75 * w1 + 0.75 * w2, 0.25 * w2),
            dim=axis,
        )
        odd = torch.stack(
            (0.25 * w0, 0.75 * w0 + 0.75 * w1 + 0.25 * w2, 0.25 * w1 + 0.75 * w2),
            dim=axis,
        )
        w = torch.stack((even, odd), dim=axis)
    if channel_fastest:
        return w.permute(2, 4, 6, 0, 1, 3, 5, 7).flatten(0, 3)
    return w.permute(0, 2, 4, 6, 1, 3, 5, 7).flatten(0, 3)


def _replicate_pad3d_ndhwc(x: Tensor) -> Tensor:
    """Replicate-pad 1 voxel on all 6 faces while preserving physical ``channels_last_3d``."""
    if x.is_contiguous(memory_format=_CL):
        n, c, d, h, w = x.shape
        xc = x.permute(0, 2, 3, 4, 1)
        out = xc.new_empty((n, d + 2, h + 2, w + 2, c))
        out[:, 1:-1, 1:-1, 1:-1, :] = xc
        out[:, 0, 1:-1, 1:-1, :] = xc[:, 0, :, :, :]
        out[:, -1, 1:-1, 1:-1, :] = xc[:, -1, :, :, :]
        out[:, :, 0, 1:-1, :] = out[:, :, 1, 1:-1, :]
        out[:, :, -1, 1:-1, :] = out[:, :, -2, 1:-1, :]
        out[:, :, :, 0, :] = out[:, :, :, 1, :]
        out[:, :, :, -1, :] = out[:, :, :, -2, :]
        return out.permute(0, 4, 1, 2, 3)
    return F.pad(x, (1, 1, 1, 1, 1, 1), mode="replicate")


def _refresh_folded_post_hook(module: Any, _incompatible_keys: Any) -> None:
    module.refresh_folded_weights()


class _PreFoldedPolyphaseBase(nn.Conv3d):
    """Shared base for inference-only pre-folded 8-phase upsampling convolutions."""

    _folded_weight: Tensor
    _folded_bias: Tensor | None

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        groups: int = 1,
        bias: bool = True,
        channels_last: bool = True,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(
            in_channels,
            out_channels,
            3,
            padding=1,
            groups=groups,
            bias=bias,
            device=device,
            dtype=dtype,
        )
        self._channel_fastest = groups == 1
        self._prefer_channels_last = bool(channels_last)
        self.register_buffer("_folded_weight", torch.empty(0, device=device, dtype=dtype), persistent=False)
        self.register_buffer("_folded_bias", None, persistent=False)
        self.register_load_state_dict_post_hook(_refresh_folded_post_hook)
        if self.weight.device.type != "meta":
            self.weight.requires_grad_(False)
            if self.bias is not None:
                self.bias.requires_grad_(False)
            self.refresh_folded_weights()

    def _fold_weight(self, w: Tensor) -> Tensor:
        raise NotImplementedError

    @torch.no_grad()
    def refresh_folded_weights(self, *, channels_last: bool | None = None) -> None:
        """Recompute pre-folded 8-phase buffers from ``self.weight`` and ``self.bias``."""
        if channels_last is not None:
            self._prefer_channels_last = bool(channels_last)
        if self.weight.device.type == "meta":
            return
        wf = self._fold_weight(self.weight.detach())
        if self.bias is None:
            bf = None
        elif self._channel_fastest:
            bf = self.bias.detach().repeat(8).contiguous()
        else:
            bf = self.bias.detach().repeat_interleave(8).contiguous()
        self._folded_weight = wf.contiguous(memory_format=_CL) if self._prefer_channels_last else wf.contiguous()
        self._folded_bias = bf

    @classmethod
    def from_conv(cls, conv: nn.Conv3d, *, channels_last: bool = True):
        """Wrap an existing zero-padded 3x3x3 Conv3d with unit stride and dilation."""
        if not _same_conv(conv):
            raise ValueError("expected a zero-padded 3x3x3 Conv3d with unit stride and dilation")
        result = cls(
            conv.in_channels,
            conv.out_channels,
            groups=conv.groups,
            bias=conv.bias is not None,
            channels_last=channels_last,
            device="meta",
            dtype=conv.weight.dtype,
        )
        result.weight = conv.weight
        result.bias = conv.bias
        result.weight.requires_grad_(False)
        if result.bias is not None:
            result.bias.requires_grad_(False)
        _transfer_hooks(conv, result)
        result.eval()
        result.refresh_folded_weights(channels_last=channels_last)
        return result


class PreFoldedPolyphaseNearestConv3d(_PreFoldedPolyphaseBase):
    """Inference-only pre-folded ``Nearest2x + Conv3d(3x3x3, pad=1)`` with zero per-call folding.

    Pre-folds the 8-phase 2x2x2 kernel once at conversion time (and automatically refreshes
    it if ``load_state_dict`` is called). Keeps exact ``weight``/``bias`` checkpoint keys.
    """

    def _fold_weight(self, w: Tensor) -> Tensor:
        return _fold_nearest_weight_channel_fastest(w) if self._channel_fastest else fold_nearest_weight(w)

    def forward(self, x: Tensor) -> Tensor:
        unbatched = x.ndim == 4
        if unbatched:
            x = x.unsqueeze(0)
        z = F.conv3d(x, self._folded_weight, self._folded_bias, padding=1, groups=self.groups)
        n, cp, dh, hh, wh = z.shape
        d, h, w = dh - 1, hh - 1, wh - 1
        co = cp // 8
        sn, sc, sd, sh, sw = z.stride()
        if self._channel_fastest:
            y = z.as_strided(
                (n, d, 2, h, 2, w, 2, co),
                (sn, sd, sd + 4 * co * sc, sh, sh + 2 * co * sc, sw, sw + co * sc, sc),
            )
        else:
            y = z.as_strided(
                (n, d, 2, h, 2, w, 2, co),
                (sn, sd, sd + 4 * sc, sh, sh + 2 * sc, sw, sw + sc, 8 * sc),
            )
        out = y.reshape(n, 2 * d, 2 * h, 2 * w, co).permute(0, 4, 1, 2, 3)
        return out.squeeze(0) if unbatched else out


class PolyphaseTrilinearConv3d(_PreFoldedPolyphaseBase):
    """Exact pre-folded ``Trilinear2x(align_corners=False) + Conv3d(3x3x3, pad=1)`` on low-res ``x``.

    Interior voxels come from a single pre-folded 8-phase 3x3x3 convolution on replicate-padded
    low-res ``x`` (never allocating the 8x intermediate upsampled volume). The outer 1-voxel
    shell is computed exactly on the 6 boundary slabs so all faces, 12 edges, and 8 corners
    match PyTorch's zero-padded ``Conv3d(F.interpolate(x, scale_factor=2, mode='trilinear',
    align_corners=False))`` to FP64/FP32 precision (< 1e-5 in FP32, < 1e-12 in FP64).
    """

    def _fold_weight(self, w: Tensor) -> Tensor:
        return fold_trilinear_weight(w, channel_fastest=self._channel_fastest)

    def _apply_exact_borders(self, x: Tensor, y: Tensor) -> None:
        """Overwrite the 1-voxel outer shell so zero-padded Conv3d boundaries are exact."""
        n, ci = x.shape[:2]
        w, b, g = self.weight, self.bias, self.groups
        for axis in (2, 3, 4):
            dim_len = x.size(axis)
            x0 = x.select(axis, 0)
            x1 = x.select(axis, 1) if dim_len > 1 else x0
            xm1 = x.select(axis, -1)
            xm2 = x.select(axis, -2) if dim_len > 1 else xm1
            s1, s2 = x0.shape[2], x0.shape[3]
            slab = torch.stack((x0, 0.75 * x0 + 0.25 * x1, 0.25 * xm2 + 0.75 * xm1, xm1), dim=1)
            u = F.interpolate(
                slab.reshape(4 * n, ci, s1, s2), scale_factor=2, mode="bilinear", align_corners=False
            ).reshape(n, 4, ci, 2 * s1, 2 * s2)
            # Permute the 4-slice axis into spatial dim `axis` (2, 3, or 4).
            perm = (0, 2, 1, 3, 4) if axis == 2 else ((0, 2, 3, 1, 4) if axis == 3 else (0, 2, 3, 4, 1))
            u = u.permute(*perm)
            pad = (0 if axis == 2 else 1, 0 if axis == 3 else 1, 0 if axis == 4 else 1)
            lo_sl = [slice(None)] * 5
            hi_sl = [slice(None)] * 5
            lo_sl[axis], hi_sl[axis] = slice(0, 1), slice(-1, None)
            u_lo, u_hi = list(lo_sl), list(hi_sl)
            u_lo[axis], u_hi[axis] = slice(0, 2), slice(2, 4)
            w_lo, w_hi = list(lo_sl), list(hi_sl)
            w_lo[axis], w_hi[axis] = slice(1, 3), slice(0, 2)
            y[tuple(lo_sl)] = F.conv3d(u[tuple(u_lo)], w[tuple(w_lo)], b, padding=pad, groups=g).to(y.dtype)
            y[tuple(hi_sl)] = F.conv3d(u[tuple(u_hi)], w[tuple(w_hi)], b, padding=pad, groups=g).to(y.dtype)

    def forward(self, x: Tensor) -> Tensor:
        unbatched = x.ndim == 4
        if unbatched:
            x = x.unsqueeze(0)
        n, _, d, h, w = x.shape
        co = self.out_channels
        x_rep = _replicate_pad3d_ndhwc(x)
        out_nbytes = n * co * (2 * d) * (2 * h) * (2 * w) * x.element_size()
        if _LEGACY_CUDNN_32BIT and x.is_cuda and out_nbytes >= (1 << 31) and d >= 2:
            # Avoid cuDNN 8.x >=2 GiB FP32 autotune stalls / 32-bit overflow by splitting D.
            mid = d // 2
            prev_bench = torch.backends.cudnn.benchmark
            torch.backends.cudnn.benchmark = False
            try:
                z0 = F.conv3d(
                    x_rep[:, :, : mid + 2, :, :],
                    self._folded_weight,
                    self._folded_bias,
                    padding=0,
                    groups=self.groups,
                )
                z1 = F.conv3d(
                    x_rep[:, :, mid:, :, :],
                    self._folded_weight,
                    self._folded_bias,
                    padding=0,
                    groups=self.groups,
                )
            finally:
                torch.backends.cudnn.benchmark = prev_bench
            z = torch.cat((z0, z1), dim=2)
            del z0, z1
        else:
            z = F.conv3d(x_rep, self._folded_weight, self._folded_bias, padding=0, groups=self.groups)
        del x_rep
        if z.is_contiguous(memory_format=_CL):
            z_cl = z.permute(0, 2, 3, 4, 1)
            if self._channel_fastest:
                y_cl = (
                    z_cl.view(n, d, h, w, 2, 2, 2, co)
                    .permute(0, 1, 4, 2, 5, 3, 6, 7)
                    .reshape(n, 2 * d, 2 * h, 2 * w, co)
                )
            else:
                y_cl = (
                    z_cl.view(n, d, h, w, co, 2, 2, 2)
                    .permute(0, 1, 5, 2, 6, 3, 7, 4)
                    .reshape(n, 2 * d, 2 * h, 2 * w, co)
                )
            del z, z_cl
        else:
            if self._channel_fastest:
                y_cl = (
                    z.contiguous()
                    .view(n, 2, 2, 2, co, d, h, w)
                    .permute(0, 5, 1, 6, 2, 7, 3, 4)
                    .reshape(n, 2 * d, 2 * h, 2 * w, co)
                )
            else:
                y_cl = (
                    z.contiguous()
                    .view(n, co, 2, 2, 2, d, h, w)
                    .permute(0, 5, 2, 6, 3, 7, 4, 1)
                    .reshape(n, 2 * d, 2 * h, 2 * w, co)
                )
            del z
        y = y_cl.permute(0, 4, 1, 2, 3)
        self._apply_exact_borders(x, y)
        return y.squeeze(0) if unbatched else y


# ---------------------------------------------------------------------------
# Streaming forward-only NDHWC Triton GroupNorm (+ optional SiLU)
# ---------------------------------------------------------------------------


@cache
def _infer_kernels():
    # Triton 2.1 resolves language symbols via module globals and can drop constexpr
    # qualifiers across nested @triton.jit helpers after Inductor runs in-process.
    # Keep all index math inlined inside top-level kernels and off the CPU import path.
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def _gn_stream_stats(
        X,
        PartMean,
        PartM2,
        S,
        blocks_per_pid,
        num_blocks,
        C: tl.constexpr,
        B: tl.constexpr,
        P: tl.constexpr,
    ):
        pid, n = tl.program_id(0), tl.program_id(1)
        b0 = pid * blocks_per_pid
        b1 = tl.minimum(num_blocks, b0 + blocks_per_pid)
        c = tl.arange(0, P)
        c_mask = c < C
        c_i64 = c[None, :].to(tl.int64)
        n_s_i64 = n.to(tl.int64) * S
        s_offs = tl.arange(0, B)
        mean_acc = tl.zeros((P,), dtype=tl.float32)
        m2_acc = tl.zeros((P,), dtype=tl.float32)
        for blk in range(b0, b1):
            s_base = blk * B
            s = s_base + s_offs
            # 64-bit offsets avoid 32-bit byte overflow on >2 GiB FP32 volumes in Triton 2.1.
            i = (n_s_i64 + s[:, None].to(tl.int64)) * C + c_i64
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
    def _gn_combine_stats(
        PartMean,
        PartM2,
        Mean,
        Rstd,
        eps,
        S,
        inv_group_size,
        blocks_per_pid,
        p_tiles,
        C: tl.constexpr,
        K: tl.constexpr,
        B: tl.constexpr,
        PK: tl.constexpr,
    ):
        g, n = tl.program_id(0), tl.program_id(1)
        a = tl.arange(0, PK)
        t = a // K
        valid = t < p_tiles
        i = (n.to(tl.int64) * p_tiles + t.to(tl.int64)) * C + g * K + a % K
        stride_s = blocks_per_pid * B
        s_start = t * stride_s
        count = tl.where(valid, tl.maximum(0, tl.minimum(S - s_start, stride_s)).to(tl.float32), 0.0)
        m = tl.load(PartMean + i, valid, 0.0)
        m2 = tl.load(PartM2 + i, valid, 0.0)
        mean = tl.sum(count * m, 0) * inv_group_size
        d = tl.where(valid, m - mean, 0.0)
        var = tl.sum(m2 + count * d * d, 0) * inv_group_size
        j = n * (C // K) + g
        tl.store(Mean + j, mean)
        tl.store(Rstd + j, 1.0 / tl.sqrt(var + eps))

    @triton.jit
    def _gn_apply_infer(
        X,
        W,
        Bias,
        Mean,
        Rstd,
        Out,
        S,
        C: tl.constexpr,
        K: tl.constexpr,
        B: tl.constexpr,
        P: tl.constexpr,
        APPLY_SILU: tl.constexpr,
    ):
        t, n = tl.program_id(0), tl.program_id(1)
        s = t * B + tl.arange(0, B)
        c = tl.arange(0, P)
        i = (n.to(tl.int64) * S + s[:, None].to(tl.int64)) * C + c[None, :].to(tl.int64)
        mask = (s[:, None] < S) & (c[None, :] < C)
        c_mask = c < C
        g = n.to(tl.int64) * (C // K) + (c // K).to(tl.int64)
        m = tl.load(Mean + g, c_mask, 0.0)
        r = tl.load(Rstd + g, c_mask, 0.0)
        w = tl.load(W + c, c_mask, 1.0).to(tl.float32)
        b = tl.load(Bias + c, c_mask, 0.0).to(tl.float32)
        x = tl.load(X + i, mask, 0.0).to(tl.float32)
        u = (x - m[None, :]) * r[None, :] * w[None, :] + b[None, :]
        if APPLY_SILU:
            u = u * tl.sigmoid(u)
        tl.store(Out + i, u, mask)

    return _gn_stream_stats, _gn_combine_stats, _gn_apply_infer


@cache
def _wrapped_infer_kernels():
    """Cache ``torch.library.wrap_triton`` wrappers once for ``torch.compile`` tracing."""
    return tuple(torch.library.wrap_triton(k) for k in _infer_kernels())


def _launch_infer_idx(idx: int, *, wrapped: bool = False):
    return _wrapped_infer_kernels()[idx] if (_MODERN and wrapped) else _infer_kernels()[idx]


def _infer_gn_raw(
    x: Tensor,
    w: Tensor,
    bias: Tensor,
    groups: int,
    eps: float,
    apply_silu: bool,
    *,
    wrapped: bool = False,
) -> Tensor:
    n, c, d, h, w_dim = x.shape
    s = d * h * w_dim
    k = c // groups
    p = _pow2(c)
    b = max(1, 8192 // p)
    num_blocks = (s + b - 1) // b
    max_tiles = max(1, min(_MAX_STREAM_PARTITIONS, _MAX_COMBINE_ELEMS // k))
    blocks_per_pid = max(1, (num_blocks + max_tiles - 1) // max_tiles)
    p_tiles = (num_blocks + blocks_per_pid - 1) // blocks_per_pid
    pk = _pow2(p_tiles * k)

    part_mean = torch.empty((n, p_tiles, c), device=x.device, dtype=torch.float32)
    part_m2 = torch.empty_like(part_mean)
    mean = torch.empty((n, groups), device=x.device, dtype=torch.float32)
    rstd = torch.empty_like(mean)
    out = torch.empty_like(x)

    _launch_infer_idx(0, wrapped=wrapped)[p_tiles, n](
        x, part_mean, part_m2, s, blocks_per_pid, num_blocks, c, b, p,
        num_warps=4, num_stages=2,
    )
    _launch_infer_idx(1, wrapped=wrapped)[groups, n](
        part_mean, part_m2, mean, rstd, eps, s, 1.0 / float(s * k),
        blocks_per_pid, p_tiles, c, k, b, pk,
        num_warps=4,
    )
    _launch_infer_idx(2, wrapped=wrapped)[num_blocks, n](
        x, w, bias, mean, rstd, out, s, c, k, b, p, apply_silu,
        num_warps=4, num_stages=2,
    )
    return out


def _infer_gn_impl(
    x: Tensor,
    w: Tensor,
    bias: Tensor,
    groups: int,
    eps: float,
    apply_silu: bool,
) -> Tensor:
    return _infer_gn_raw(x, w, bias, groups, eps, apply_silu, wrapped=True)


_INFER_OP_REGISTERED = False


def _infer_gn_eager(
    x: Tensor,
    w: Tensor,
    bias: Tensor,
    groups: int,
    eps: float,
    apply_silu: bool,
) -> Tensor:
    with torch.cuda.device(x.device):
        return _infer_gn_raw(x, w, bias, groups, eps, apply_silu, wrapped=False)


_infer_gn_op = _infer_gn_eager


def _ensure_infer_op() -> None:
    """Register lossless_fast_vol3d::infer_gn lazily so CPU jobs skip triton/inductor import."""
    global _INFER_OP_REGISTERED, _infer_gn_op
    if _INFER_OP_REGISTERED or not _MODERN:
        return
    _infer_gn_op = torch.library.triton_op("lossless_fast_vol3d::infer_gn", mutates_args=())(_infer_gn_impl)
    _INFER_OP_REGISTERED = True


def _infer_gn_call(x: Tensor, norm: nn.GroupNorm, *, apply_silu: bool) -> Tensor:
    """Run forward-only streaming NDHWC Triton GN (+ optional SiLU), with safe fallback."""
    can_triton = (
        x.is_cuda
        and x.ndim == 5
        and x.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and norm.affine
        and norm.weight is not None
        and norm.bias is not None
        and x.size(1) == norm.num_channels
        and 1 <= norm.num_channels <= _MAX_INFER_TRITON_CHANNELS
        and x.numel() > 0
        and norm.weight.device == x.device
        and norm.bias.device == x.device
        and _TRITON_INSTALLED
    )
    if not can_triton:
        y = F.group_norm(x, norm.num_groups, norm.weight, norm.bias, norm.eps)
        return F.silu(y) if apply_silu else y
    x_cl = x if x.is_contiguous(memory_format=_CL) else x.contiguous(memory_format=_CL)
    w = norm.weight if norm.weight.is_contiguous() else norm.weight.contiguous()
    b = norm.bias if norm.bias.is_contiguous() else norm.bias.contiguous()
    if _MODERN and _is_compiling():
        if not _INFER_OP_REGISTERED:
            _ensure_infer_op()
        return _infer_gn_op(x_cl, w, b, norm.num_groups, float(norm.eps), bool(apply_silu))
    return _infer_gn_eager(x_cl, w, b, norm.num_groups, float(norm.eps), bool(apply_silu))


class TritonInferGroupNorm(nn.GroupNorm):
    """Forward-only streaming NDHWC GroupNorm (optionally fused with SiLU)."""

    def __init__(
        self,
        num_groups: int,
        num_channels: int,
        eps: float = 1e-5,
        *,
        affine: bool = True,
        apply_silu: bool = False,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(num_groups, num_channels, eps=eps, affine=affine, device=device, dtype=dtype)
        self.apply_silu = bool(apply_silu)
        if _MODERN and torch.cuda.is_available():
            _ensure_infer_op()

    @classmethod
    def from_group_norm(
        cls,
        norm: nn.GroupNorm,
        *,
        apply_silu: bool = False,
    ) -> "TritonInferGroupNorm":
        result = cls(
            norm.num_groups,
            norm.num_channels,
            eps=norm.eps,
            affine=norm.affine,
            apply_silu=apply_silu,
            device="meta",
            dtype=norm.weight.dtype if norm.weight is not None else None,
        )
        result.weight = norm.weight
        result.bias = norm.bias
        if result.weight is not None:
            result.weight.requires_grad_(False)
        if result.bias is not None:
            result.bias.requires_grad_(False)
        _transfer_hooks(norm, result)
        result.eval()
        return result

    def forward(self, x: Tensor) -> Tensor:
        return _infer_gn_call(x, self, apply_silu=self.apply_silu)


# ---------------------------------------------------------------------------
# Residual & MAISI inference adapters (exact state_dict keys & hook identity)
# ---------------------------------------------------------------------------


class _InferResidualLayers(nn.Sequential):
    def forward(self, x: Tensor) -> Tensor:
        h = _infer_gn_call(x, self[0], apply_silu=True)
        h = self[2](h)
        h = _infer_gn_call(h, self[3], apply_silu=True)
        return self[5](h)


class _InferMonaiResidual(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        h = _infer_gn_call(x, self.norm1, apply_silu=True)
        h = self.conv1(h)
        h = _infer_gn_call(h, self.norm2, apply_silu=True)
        h = self.conv2(h)
        skip = x if getattr(self, "nin_shortcut", None) is None else self.nin_shortcut(x)
        return skip + h


class _InferMaisiResidual(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        h = _infer_gn_call(x, self.norm1, apply_silu=True)
        h = _safe_conv3d(self.conv1.conv.conv, h)
        h = _infer_gn_call(h, self.norm2, apply_silu=True)
        h = _safe_conv3d(self.conv2.conv.conv, h)
        shortcut = self.nin_shortcut
        skip = x if isinstance(shortcut, nn.Identity) else _safe_conv3d(shortcut.conv.conv, x)
        return skip + h


class _MaisiPolyphaseUpsample(nn.Module):
    """Drop-in replacement for MONAI ``MaisiUpsample`` preserving ``conv.conv.conv.*`` keys."""

    def forward(self, x: Tensor) -> Tensor:
        return self.conv.conv.conv(x)


def _is_aekl_resblock(child: nn.Module) -> bool:
    if isinstance(child, _InferMonaiResidual):
        return False
    if type(child).__name__ not in ("AEKLResBlock", "ResBlock"):
        return False
    return (
        isinstance(getattr(child, "norm1", None), nn.GroupNorm)
        and isinstance(getattr(child, "norm2", None), nn.GroupNorm)
        and isinstance(getattr(getattr(child, "conv1", None), "conv", None), nn.Conv3d)
        and isinstance(getattr(getattr(child, "conv2", None), "conv", None), nn.Conv3d)
    )


def _maisi_inner_conv3d(wrapper: Any) -> nn.Conv3d | None:
    if wrapper is None or getattr(wrapper, "num_splits", 1) > 1:
        return None
    inner = getattr(wrapper, "conv", None)
    conv = getattr(inner, "conv", None)
    return conv if isinstance(conv, nn.Conv3d) else None


def _is_maisi_resblock(child: nn.Module) -> bool:
    if isinstance(child, _InferMaisiResidual) or type(child).__name__ != "MaisiResBlock":
        return False
    norm1 = getattr(child, "norm1", None)
    norm2 = getattr(child, "norm2", None)
    if not (isinstance(norm1, nn.GroupNorm) and isinstance(norm2, nn.GroupNorm)):
        return False
    if getattr(norm1, "norm_float16", False) or getattr(norm2, "norm_float16", False):
        return False
    if not (norm1.affine and norm2.affine):
        return False
    if _maisi_inner_conv3d(getattr(child, "conv1", None)) is None:
        return False
    if _maisi_inner_conv3d(getattr(child, "conv2", None)) is None:
        return False
    shortcut = getattr(child, "nin_shortcut", None)
    if not isinstance(shortcut, nn.Identity) and _maisi_inner_conv3d(shortcut) is None:
        return False
    return True


def _is_maisi_trilinear_upsample(child: nn.Module) -> bool:
    if isinstance(child, _MaisiPolyphaseUpsample) or type(child).__name__ != "MaisiUpsample":
        return False
    if getattr(child, "use_convtranspose", False):
        return False
    conv = _maisi_inner_conv3d(getattr(child, "conv", None))
    return _same_conv(conv) and not isinstance(conv, PolyphaseTrilinearConv3d)


def _swap_residual_for_inference(child: nn.Module) -> nn.Module:
    if isinstance(child, (_InferResidualLayers, _InferMonaiResidual, _InferMaisiResidual)):
        return child
    if _is_maisi_resblock(child):
        replacement: nn.Module = _InferMaisiResidual()
    elif _is_aekl_resblock(child):
        replacement = _InferMonaiResidual()
    elif (
        type(child) is nn.Sequential
        and len(child) == 6
        and all(
            isinstance(layer, kind)
            for layer, kind in zip(child, (nn.GroupNorm, nn.SiLU, nn.Conv3d) * 2)
        )
        and child[0].affine
        and child[3].affine
    ):
        replacement = _InferResidualLayers()
    else:
        return child
    for key, layer in child._modules.items():
        replacement.add_module(key, layer)
    _transfer_hooks(child, replacement)
    replacement.eval()
    return replacement


# ---------------------------------------------------------------------------
# CUDA Graph capture & replay wrapper
# ---------------------------------------------------------------------------


def _clone_tree(obj: Any) -> Any:
    if isinstance(obj, Tensor):
        return obj.detach().clone()
    if isinstance(obj, tuple):
        return tuple(_clone_tree(v) for v in obj)
    if isinstance(obj, list):
        return [_clone_tree(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _clone_tree(v) for k, v in obj.items()}
    return obj


def _copy_tree_(dst: Any, src: Any) -> None:
    if isinstance(dst, Tensor):
        if not isinstance(src, Tensor):
            raise ValueError(f"Expected Tensor input, got {type(src).__name__}")
        if src.shape != dst.shape or src.dtype != dst.dtype or src.device != dst.device:
            raise ValueError(
                "CUDAGraphRunner input mismatch: "
                f"expected shape={tuple(dst.shape)} dtype={dst.dtype} device={dst.device}, "
                f"got shape={tuple(src.shape)} dtype={src.dtype} device={src.device}"
            )
        dst.copy_(src)
        return
    if isinstance(dst, (tuple, list)):
        if not isinstance(src, (tuple, list)) or len(src) != len(dst):
            raise ValueError("CUDAGraphRunner sequence input mismatch")
        for d_item, s_item in zip(dst, src, strict=True):
            _copy_tree_(d_item, s_item)
        return
    if isinstance(dst, dict):
        if not isinstance(src, dict) or set(src.keys()) != set(dst.keys()):
            raise ValueError("CUDAGraphRunner dict input keys mismatch")
        for key in dst:
            _copy_tree_(dst[key], src[key])
        return
    if dst != src:
        raise ValueError(f"CUDAGraphRunner non-tensor input mismatch: {src!r} != {dst!r}")


def _first_cuda_device(obj: Any) -> torch.device | None:
    if isinstance(obj, Tensor):
        return obj.device if obj.is_cuda else None
    if isinstance(obj, (tuple, list)):
        for item in obj:
            dev = _first_cuda_device(item)
            if dev is not None:
                return dev
    elif isinstance(obj, dict):
        for item in obj.values():
            dev = _first_cuda_device(item)
            if dev is not None:
                return dev
    return None


class CUDAGraphRunner(nn.Module):
    """Fixed-shape CUDA Graph capture and replay wrapper for inference callables/modules."""

    def __init__(
        self,
        module: Callable[..., Any],
        example_input: Any,
        *,
        warmup: int = 3,
        clone_output: bool = True,
        autocast_dtype: torch.dtype | None = None,
        unpack_tuple_inputs: bool = False,
    ) -> None:
        super().__init__()
        if not torch.cuda.is_available():
            raise RuntimeError("CUDAGraphRunner requires an active CUDA device")
        dev = _first_cuda_device(example_input)
        if dev is None:
            raise ValueError("CUDAGraphRunner example_input must contain at least one CUDA tensor")
        if warmup < 1:
            raise ValueError(f"warmup must be >= 1, got {warmup}")

        self.device = dev
        self.clone_output = bool(clone_output)
        self.autocast_dtype = autocast_dtype
        self._unpack_tuple_inputs = bool(unpack_tuple_inputs)
        self._callable = module
        if isinstance(module, nn.Module):
            self.module: nn.Module | None = module
        else:
            self.module = None

        self._static_input = _clone_tree(example_input)
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=autocast_dtype, enabled=True)
            if autocast_dtype is not None
            else nullcontext()
        )

        # Warm up on a side stream before capture (PyTorch CUDA Graph protocol).
        stream = torch.cuda.Stream(device=dev)
        stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(stream), torch.no_grad(), amp_ctx:
            for _ in range(warmup):
                _ = self._invoke(self._static_input)
        torch.cuda.current_stream(dev).wait_stream(stream)
        torch.cuda.synchronize(dev)

        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph), torch.no_grad(), amp_ctx:
            self._static_output = self._invoke(self._static_input)
        torch.cuda.synchronize(dev)

    def _invoke(self, inp: Any) -> Any:
        if self._unpack_tuple_inputs and isinstance(inp, tuple):
            return self._callable(*inp)
        return self._callable(inp)

    def forward(self, *args: Any) -> Any:
        if self._unpack_tuple_inputs:
            incoming: Any = args
        elif len(args) == 1:
            incoming = args[0]
        else:
            raise ValueError(
                f"Expected a single input argument (got {len(args)}); "
                "pass unpack_tuple_inputs=True to capture multi-argument signatures"
            )
        _copy_tree_(self._static_input, incoming)
        self._graph.replay()
        return _clone_tree(self._static_output) if self.clone_output else self._static_output

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            mod = self.__dict__.get("_modules", {}).get("module")
            if mod is not None:
                return getattr(mod, name)
            raise


# ---------------------------------------------------------------------------
# Unified inference optimization facade
# ---------------------------------------------------------------------------


def optimize_inference(
    model: nn.Module,
    *,
    device: torch.device | str | None = None,
    prefold_nearest: bool = True,
    prefold_trilinear: bool = True,
    fused_gn_silu: bool = True,
    channels_last: bool = True,
    compile_model: bool = False,
    fullgraph: bool = False,
    cuda_graph: bool = False,
    example_input: Any = None,
    allow_tf32: bool | None = None,
    cudnn_benchmark: bool = True,
    cuda_graph_warmup: int = 3,
    cuda_graph_clone_output: bool = True,
    cuda_graph_autocast_dtype: torch.dtype | None = None,
) -> nn.Module:
    """Optimize a 3D model in place for lossless inference while preserving hooks and keys.

    Always sets ``.eval().requires_grad_(False)`` and attaches an ``InferenceRuntimeReport``
    attached to ``model._vol3d_inference_report``. Pre-folded polyphase
    upsampling works on both CPU and CUDA; streaming NDHWC Triton GroupNorm(+SiLU),
    ``torch.compile``, and CUDA Graphs activate safely only on CUDA (no-op on CPU/non-3D).
    """
    model.eval()
    model.requires_grad_(False)

    dev = _infer_device(model, device)
    backend = configure_cuda_backend(
        allow_tf32=allow_tf32,
        cudnn_benchmark=cudnn_benchmark,
        deterministic=False,
    )
    has_triton = triton_available()
    notes: list[str] = []

    # Disable MAISI's per-layer torch.cuda.empty_cache() calls when num_splits <= 1.
    maisi_save_mem_disabled = 0
    for mod in model.modules():
        if getattr(mod, "save_mem", False) is True and getattr(mod, "num_splits", 1) <= 1:
            mod.save_mem = False
            maisi_save_mem_disabled += 1

    prefolded_nearest = 0
    prefolded_trilinear = 0
    fused_resblocks = 0
    fused_gn_standalone = 0

    use_triton_gn = bool(fused_gn_silu and dev.type == "cuda" and has_triton)
    if use_triton_gn and _MODERN:
        _ensure_infer_op()
    if fused_gn_silu:
        if dev.type != "cuda":
            notes.append("fused_gn_skipped:non_cuda")
        elif not has_triton:
            notes.append("fused_gn_skipped:no_triton")

    has_conv3d = any(isinstance(layer, nn.Conv3d) for layer in model.modules())
    use_cl = bool(channels_last and has_conv3d)

    # Pass 1: rewrite residual blocks (CUDA+Triton) and polyphase upsamplers (CPU & CUDA).
    fused_norm_ids: set[int] = set()
    for parent in list(model.modules()):
        children = list(parent._modules.items())
        for i, (name, child) in enumerate(children):
            if child is None:
                continue

            # Fused streaming NDHWC GN+SiLU inside residual blocks (CUDA+Triton only).
            if use_triton_gn and (
                name == "block"
                or isinstance(child, (_InferResidualLayers, _InferMonaiResidual, _InferMaisiResidual))
                or _is_aekl_resblock(child)
                or _is_maisi_resblock(child)
            ):
                updated = _swap_residual_for_inference(child)
                if updated is not child:
                    setattr(parent, name, updated)
                    fused_resblocks += 1
                    child = updated
                if isinstance(child, _InferResidualLayers):
                    fused_norm_ids.add(id(child[0]))
                    fused_norm_ids.add(id(child[3]))
                elif isinstance(child, (_InferMonaiResidual, _InferMaisiResidual)):
                    fused_norm_ids.add(id(child.norm1))
                    fused_norm_ids.add(id(child.norm2))

            # Pre-folded Nearest2x + 3x3x3 Conv3d (CPU & CUDA).
            if prefold_nearest:
                if isinstance(child, PolyphaseNearestConv3d) and not isinstance(
                    child, PreFoldedPolyphaseNearestConv3d
                ):
                    setattr(
                        parent,
                        name,
                        PreFoldedPolyphaseNearestConv3d.from_conv(child, channels_last=use_cl),
                    )
                    prefolded_nearest += 1
                elif (
                    isinstance(parent, nn.Sequential)
                    and isinstance(child, nn.Upsample)
                    and child.mode == "nearest"
                    and child.scale_factor in (2.0, (2.0,) * 3)
                    and i + 1 < len(children)
                ):
                    key, conv = children[i + 1]
                    owner: nn.Module = parent
                    if name == "upsample_non_trainable" and key == "postconv":
                        owner, key, conv = conv, "conv", getattr(conv, "conv", None)
                    if _same_conv(conv) and not isinstance(conv, PreFoldedPolyphaseNearestConv3d):
                        setattr(
                            owner,
                            key,
                            PreFoldedPolyphaseNearestConv3d.from_conv(conv, channels_last=use_cl),
                        )
                        setattr(parent, name, nn.Identity())
                        prefolded_nearest += 1

            # Pre-folded Trilinear2x(align_corners=False) + 3x3x3 Conv3d (CPU & CUDA).
            if prefold_trilinear:
                if _is_maisi_trilinear_upsample(child):
                    inner_conv = _maisi_inner_conv3d(child.conv)
                    assert inner_conv is not None
                    child.conv.conv.conv = PolyphaseTrilinearConv3d.from_conv(
                        inner_conv, channels_last=use_cl
                    )
                    replacement = _MaisiPolyphaseUpsample()
                    for k, layer in child._modules.items():
                        replacement.add_module(k, layer)
                    _transfer_hooks(child, replacement)
                    replacement.eval()
                    setattr(parent, name, replacement)
                    prefolded_trilinear += 1
                elif (
                    isinstance(parent, nn.Sequential)
                    and isinstance(child, nn.Upsample)
                    and child.mode == "trilinear"
                    and child.align_corners in (None, False)
                    and child.scale_factor in (2.0, (2.0,) * 3)
                    and i + 1 < len(children)
                ):
                    key, conv = children[i + 1]
                    owner = parent
                    if name == "upsample_non_trainable" and key == "postconv":
                        owner, key, conv = conv, "conv", getattr(conv, "conv", None)
                    if _same_conv(conv) and not isinstance(conv, PolyphaseTrilinearConv3d):
                        setattr(
                            owner,
                            key,
                            PolyphaseTrilinearConv3d.from_conv(conv, channels_last=use_cl),
                        )
                        setattr(parent, name, nn.Identity())
                        prefolded_trilinear += 1

    # Pass 2: convert remaining standalone 3D GroupNorms (e.g. terminal encoder/decoder norms)
    # on CUDA+Triton models that contain 3D convolutions.
    if use_triton_gn and has_conv3d:
        for parent in list(model.modules()):
            if isinstance(parent, (_InferResidualLayers, _InferMonaiResidual, _InferMaisiResidual)):
                continue
            for name, child in list(parent._modules.items()):
                if (
                    isinstance(child, nn.GroupNorm)
                    and not isinstance(child, TritonInferGroupNorm)
                    and id(child) not in fused_norm_ids
                    and child.affine
                    and not getattr(child, "norm_float16", False)
                    and 1 <= child.num_channels <= _MAX_INFER_TRITON_CHANNELS
                ):
                    setattr(parent, name, TritonInferGroupNorm.from_group_norm(child, apply_silu=False))
                    fused_gn_standalone += 1

    # Pass 3: convert Conv3d weights and pre-folded buffers to channels_last_3d.
    if use_cl:
        for layer in model.modules():
            if isinstance(layer, (PreFoldedPolyphaseNearestConv3d, PolyphaseTrilinearConv3d)):
                layer.to(memory_format=_CL)
                layer.refresh_folded_weights(channels_last=True)
            elif isinstance(layer, nn.Conv3d):
                layer.to(memory_format=_CL)

    if not has_conv3d:
        notes.append("inference_3d_noop:no_conv3d_modules")

    compiled = False
    wrapped: nn.Module = model
    if compile_model:
        if dev.type == "cuda" and hasattr(torch, "compile") and not torch.__version__.startswith("2.1."):
            wrapped = torch.compile(model, fullgraph=fullgraph)
            compiled = True
        else:
            notes.append("compile_skipped:unsupported_device_or_torch_2_1")

    used_cuda_graph = False
    if cuda_graph:
        if dev.type != "cuda" or not torch.cuda.is_available():
            notes.append("cuda_graph_skipped:non_cuda")
        elif example_input is None:
            raise ValueError("cuda_graph=True requires example_input on CUDA")
        else:
            wrapped = CUDAGraphRunner(
                wrapped,
                example_input,
                warmup=cuda_graph_warmup,
                clone_output=cuda_graph_clone_output,
                autocast_dtype=cuda_graph_autocast_dtype,
            )
            used_cuda_graph = True

    total_upsamplers = prefolded_nearest + prefolded_trilinear
    optimized = bool(fused_resblocks or fused_gn_standalone or total_upsamplers)

    report = InferenceReport(
        package_version=_package_version(),
        torch_version=str(torch.__version__),
        device_type=dev.type,
        triton_available=has_triton,
        optimized=optimized,
        prefolded_nearest=prefolded_nearest,
        prefolded_trilinear=prefolded_trilinear,
        fused_gn_silu_blocks=fused_resblocks,
        fused_gn_standalone=fused_gn_standalone,
        channels_last=use_cl,
        compiled=compiled,
        fullgraph=bool(fullgraph and compiled),
        cudnn_benchmark=bool(backend["cudnn_benchmark"]),
        allow_tf32=backend["allow_tf32"],
        inductor_cache_disabled=bool(backend["inductor_cache_disabled"]),
        maisi_save_mem_disabled=maisi_save_mem_disabled,
        cuda_graph=used_cuda_graph,
        notes=tuple(notes),
    )
    model._vol3d_inference_report = report
    if wrapped is not model:
        wrapped._vol3d_inference_report = report
    return wrapped
