"""Lossless acceleration for 2.5D MONAI PerceptualLoss / LPIPS backbones.

Eliminates the dominant CPU/GPU bottlenecks measured on 4x A100 3D VAE training:
1. Generates ``torch.randperm`` directly on the input device (removes 3 blocking
   CPU-to-GPU ``Tensor.to`` sync barriers per step).
2. Gathers only the selected ``fake_3d_ratio`` 2D slices directly from the 5D
   volume instead of copying and casting 100% of both 3D volumes 3 times.
3. Batches axes with identical 2D slice shapes (all 3 axes on cubic patches like
   ``64^3`` / ``112^3``) into a single high-occupancy LPIPS pass.
4. Runs frozen LPIPS 2D ConvNet backbones in ``channels_last`` (NHWC) with
   ``torch.no_grad()`` on frozen targets and active autocast precision on Conv2d
   layers, while preserving exact FP32 L2 feature normalization and calibration.
5. Preserves every ``state_dict`` key and ``isinstance(..., PerceptualLoss)`` check
   in place with zero MONAI hard dependency at import time.
"""

from __future__ import annotations

from contextlib import nullcontext
from functools import cache
import importlib.util
from typing import Any

import torch
from torch import Tensor, nn

_FAST_LPIPS_SUBCLASSES: dict[type[nn.Module], type[nn.Module]] = {}
_FAST_PERCEPTUAL_SUBCLASSES: dict[type[nn.Module], type[nn.Module]] = {}
_TRITON_INSTALLED = importlib.util.find_spec("triton") is not None
_MAX_TRITON_LPIPS_CHANNELS = 512


def _pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


@cache
def _lpips_triton_kernel():
    # Single unified kernel (IS_BWD constexpr) avoids nested JIT bugs on Triton 2.1
    # and keeps Triton imports off CPU/macOS paths.
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def _lpips_l2_kernel(
        S,
        R,
        W,
        OutOrGradOut,
        GradS,
        HW,
        inv_hw,
        C: tl.constexpr,
        P: tl.constexpr,
        B_PIX: tl.constexpr,
        IS_BWD: tl.constexpr,
    ):
        pid, n = tl.program_id(0), tl.program_id(1)
        p = pid * B_PIX + tl.arange(0, B_PIX)
        c = tl.arange(0, P)
        p_mask = p < HW
        c_mask = c < C
        mask = p_mask[:, None] & c_mask[None, :]
        idx = (n.to(tl.int64) * HW + p[:, None].to(tl.int64)) * C + c[None, :].to(tl.int64)
        s = tl.load(S + idx, mask, 0.0).to(tl.float32)
        r = tl.load(R + idx, mask, 0.0).to(tl.float32)
        w = tl.load(W + c, c_mask, 0.0).to(tl.float32)
        ns = tl.sqrt(tl.sum(s * s, axis=1))
        ds = ns + 1e-10
        dr = tl.sqrt(tl.sum(r * r, axis=1)) + 1e-10
        s_hat = s / ds[:, None]
        diff = s_hat - r / dr[:, None]
        if IS_BWD == 0:
            pix = tl.sum(tl.where(mask, w[None, :] * diff * diff, 0.0), axis=1)
            tile_sum = tl.sum(tl.where(p_mask, pix, 0.0), axis=0)
            tl.store(OutOrGradOut + n.to(tl.int64) * tl.num_programs(0) + pid, tile_sum)
        else:
            alpha = tl.load(OutOrGradOut + n).to(tl.float32) * inv_hw
            g = tl.where(mask, (2.0 * alpha) * w[None, :] * diff, 0.0)
            dot = tl.sum(g * s_hat, axis=1)
            proj = tl.where(ns > 0.0, dot / (ns * ds), 0.0)
            tl.store(GradS + idx, g / ds[:, None] - proj[:, None] * s, mask)

    return _lpips_l2_kernel


class _FusedLPIPSNormDiffFn(torch.autograd.Function):
    """Single-pass NHWC Triton L2-norm + calibrated squared diff (saves zero FP32 copies)."""

    @staticmethod
    def forward(ctx, source: Tensor, reference: Tensor, weight_1d: Tensor) -> Tensor:
        src = source.contiguous(memory_format=torch.channels_last)
        ref = reference.contiguous(memory_format=torch.channels_last)
        w = weight_1d.contiguous()
        n, c, h, w_dim = src.shape
        hw = h * w_dim
        p = _pow2(c)
        b_pix = max(1, min(64, 4096 // p))
        tiles = (hw + b_pix - 1) // b_pix
        part = torch.empty((n, tiles), device=src.device, dtype=torch.float32)
        kernel = _lpips_triton_kernel()
        with torch.cuda.device(src.device):
            kernel[(tiles, n)](
                src, ref, w, part, src, hw, 0.0, c, p, b_pix, 0, num_warps=4, num_stages=2
            )
        ctx.save_for_backward(src, ref, w)
        ctx.meta = (hw, c, p, b_pix, tiles)
        return (part.sum(dim=1) / float(hw)).view(n, 1, 1, 1)

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        src, ref, w = ctx.saved_tensors
        hw, c, p, b_pix, tiles = ctx.meta
        n = src.shape[0]
        g_out = grad_output.reshape(n).float().contiguous()
        grad_src = torch.empty_like(src)
        kernel = _lpips_triton_kernel()
        with torch.cuda.device(src.device):
            kernel[(tiles, n)](
                src, ref, w, g_out, grad_src, hw, 1.0 / float(hw), c, p, b_pix, 1,
                num_warps=4, num_stages=2,
            )
        return grad_src, None, None


def _extract_frozen_lin_weight(layer: nn.Module) -> Tensor | None:
    """Return 1D FP32 calibration weight if ``layer`` is a frozen hook-free MONAI NetLinLayer."""
    if layer.training or getattr(layer, "_forward_hooks", None) or getattr(layer, "_backward_hooks", None):
        return None
    inner = getattr(layer, "model", None)
    if not isinstance(inner, nn.Sequential) or len(inner) < 2:
        return None
    conv = inner[1]
    if (
        not isinstance(conv, nn.Conv2d)
        or conv.bias is not None
        or conv.out_channels != 1
        or conv.kernel_size != (1, 1)
        or conv.weight.requires_grad
    ):
        return None
    if getattr(conv, "_forward_hooks", None) or getattr(conv, "_backward_hooks", None):
        return None
    return conv.weight.detach().reshape(conv.in_channels).float()


def _is_fake_3d_perceptual(module: nn.Module) -> bool:
    return (
        getattr(module, "spatial_dims", None) == 3
        and bool(getattr(module, "is_fake_3d", False))
        and hasattr(module, "perceptual_function")
        and hasattr(module, "fake_3d_ratio")
    )


def _is_monai_lpips(module: nn.Module) -> bool:
    return (
        type(module).__name__ == "LPIPS"
        and hasattr(module, "scaling_layer")
        and hasattr(module, "net")
        and hasattr(module, "lins")
    )


def _gather_axis_slices(x: Tensor, b_idx: Tensor, s_idx: Tensor, axis: int) -> Tensor:
    """Gather selected 2D slices ``(k, C, P0, P1)`` matching MONAI's ``batchify_axis`` order."""
    if axis == 2:
        return x[b_idx, :, s_idx, :, :]
    if axis == 3:
        return x[b_idx, :, :, s_idx, :]
    if axis == 4:
        return x[b_idx, :, :, :, s_idx]
    raise ValueError(f"expected spatial axis in (2, 3, 4), got {axis}")


def _convert_2d_convs_channels_last(module: nn.Module) -> bool:
    converted = False
    for child in module.modules():
        if isinstance(child, nn.Conv2d) and child.weight.ndim == 4:
            child.to(memory_format=torch.channels_last)
            converted = True
    return converted


def _cuda_autocast_dtype() -> torch.dtype:
    if hasattr(torch, "get_autocast_dtype"):
        return torch.get_autocast_dtype("cuda")
    return torch.get_autocast_gpu_dtype()


def _make_fast_lpips_subclass(base_cls: type[nn.Module]) -> type[nn.Module]:
    cached = _FAST_LPIPS_SUBCLASSES.get(base_cls)
    if cached is not None:
        return cached

    class _FastLPIPS(base_cls):  # type: ignore[valid-type, misc]
        _mr_fast_lpips = True

        def forward(
            self,
            input: Tensor,
            target: Tensor,
            retPerLayer: bool = False,
            normalize: bool = False,
        ) -> Tensor:
            if (
                retPerLayer
                or getattr(self, "spatial", False)
                or not getattr(self, "lpips", True)
                or getattr(self, "version", "0.1") != "0.1"
            ):
                return super().forward(input, target, retPerLayer=retPerLayer, normalize=normalize)
            if normalize:
                input = 2.0 * input - 1.0
                target = 2.0 * target - 1.0
            weight_dtype = self.scaling_layer.shift.dtype
            in_cuda = input.is_cuda
            use_cl = bool(getattr(self, "_mr_channels_last", False)) and in_cuda
            autocast_on = in_cuda and torch.is_autocast_enabled()
            compute_dtype = _cuda_autocast_dtype() if autocast_on else weight_dtype

            shift = self.scaling_layer.shift.to(device=input.device, dtype=compute_dtype)
            scale = self.scaling_layer.scale.to(device=input.device, dtype=compute_dtype)

            scaled_in = (input.to(dtype=compute_dtype) - shift) / scale
            if use_cl:
                scaled_in = scaled_in.contiguous(memory_format=torch.channels_last)
            features_input = self.net(scaled_in)

            target_ctx = nullcontext() if target.requires_grad else torch.no_grad()
            with target_ctx:
                scaled_tgt = (target.to(dtype=compute_dtype) - shift) / scale
                if use_cl:
                    scaled_tgt = scaled_tgt.contiguous(memory_format=torch.channels_last)
                features_target = self.net(scaled_tgt)

            fp32_ctx = torch.amp.autocast("cuda", enabled=False) if in_cuda else nullcontext()
            is_compiling = bool(
                getattr(getattr(torch, "compiler", None), "is_compiling", lambda: False)()
            )
            use_triton_norm = (
                in_cuda
                and _TRITON_INSTALLED
                and not target.requires_grad
                and not is_compiling
            )
            results: list[Tensor] = []
            with fp32_ctx:
                for layer, source, reference in zip(self.lins, features_input, features_target):
                    w1d = _extract_frozen_lin_weight(layer) if use_triton_norm else None
                    if (
                        w1d is not None
                        and source.ndim == 4
                        and source.shape[1] <= _MAX_TRITON_LPIPS_CHANNELS
                    ):
                        results.append(_FusedLPIPSNormDiffFn.apply(source, reference, w1d))
                        continue
                    src_f = source.float()
                    ref_f = reference.float()
                    src_n = src_f / (torch.sqrt(torch.sum(src_f * src_f, dim=1, keepdim=True)) + 1e-10)
                    ref_n = ref_f / (torch.sqrt(torch.sum(ref_f * ref_f, dim=1, keepdim=True)) + 1e-10)
                    diff_sq = (src_n - ref_n).square()
                    results.append(layer(diff_sq).mean(dim=(2, 3), keepdim=True))

            total = results[0]
            for val in results[1:]:
                total = total + val
            return total

    _FastLPIPS.__name__ = base_cls.__name__
    _FastLPIPS.__qualname__ = base_cls.__qualname__
    _FAST_LPIPS_SUBCLASSES[base_cls] = _FastLPIPS
    return _FastLPIPS


def _make_fast_perceptual_subclass(base_cls: type[nn.Module]) -> type[nn.Module]:
    cached = _FAST_PERCEPTUAL_SUBCLASSES.get(base_cls)
    if cached is not None:
        return cached

    class _FastFake3DPerceptualLoss(base_cls):  # type: ignore[valid-type, misc]
        _mr_fast_perceptual = True

        def _calculate_axis_loss(
            self,
            input: Tensor,
            target: Tensor,
            spatial_axis: int,
            *,
            indices: Tensor | None = None,
        ) -> Tensor:
            b = input.shape[0]
            axis_len = input.shape[spatial_axis]
            total = b * axis_len
            if indices is None:
                k = int(total * self.fake_3d_ratio)
                indices = torch.randperm(total, device=input.device)[:k]
            else:
                indices = indices.to(device=input.device)
            b_idx = torch.div(indices, axis_len, rounding_mode="floor")
            s_idx = indices - b_idx * axis_len
            in_slices = _gather_axis_slices(input, b_idx, s_idx, spatial_axis)
            tgt_slices = _gather_axis_slices(target, b_idx, s_idx, spatial_axis)
            fn = self.perceptual_function
            if not getattr(fn, "_mr_fast_lpips", False):
                in_slices = in_slices.float().contiguous()
                tgt_slices = tgt_slices.float().contiguous()
            return torch.mean(fn(in_slices, tgt_slices))

        def forward(self, input: Tensor, target: Tensor) -> Tensor:
            if target.shape != input.shape:
                raise ValueError(
                    f"ground truth has differing shape ({target.shape}) from input ({input.shape})"
                )

            if self.spatial_dims == 3 and self.is_fake_3d:
                fn = self.perceptual_function
                batch_axes = bool(getattr(self, "_mr_batch_equal_axes", True)) and bool(
                    getattr(fn, "_mr_fast_lpips", False)
                )
                if not batch_axes:
                    loss = (
                        self._calculate_axis_loss(input, target, spatial_axis=2)
                        + self._calculate_axis_loss(input, target, spatial_axis=3)
                        + self._calculate_axis_loss(input, target, spatial_axis=4)
                    )
                else:
                    b = input.shape[0]
                    grouped: dict[tuple[int, int], list[tuple[Tensor, Tensor, int]]] = {}
                    for axis in (2, 3, 4):
                        axis_len = input.shape[axis]
                        total = b * axis_len
                        k = int(total * self.fake_3d_ratio)
                        indices = torch.randperm(total, device=input.device)[:k]
                        b_idx = torch.div(indices, axis_len, rounding_mode="floor")
                        s_idx = indices - b_idx * axis_len
                        in_sl = _gather_axis_slices(input, b_idx, s_idx, axis)
                        tgt_sl = _gather_axis_slices(target, b_idx, s_idx, axis)
                        grouped.setdefault((in_sl.shape[2], in_sl.shape[3]), []).append(
                            (in_sl, tgt_sl, k)
                        )

                    axis_losses: list[Tensor] = []
                    for items in grouped.values():
                        if len(items) == 1:
                            axis_losses.append(torch.mean(fn(items[0][0], items[0][1])))
                        else:
                            in_cat = torch.cat([it[0] for it in items], dim=0)
                            tgt_cat = torch.cat([it[1] for it in items], dim=0)
                            per_slice = fn(in_cat, tgt_cat)
                            sizes = [it[2] for it in items]
                            if all(s == sizes[0] for s in sizes):
                                axis_losses.append(torch.mean(per_slice) * float(len(items)))
                            else:
                                for chunk in per_slice.split(sizes, dim=0):
                                    axis_losses.append(torch.mean(chunk))
                    loss = axis_losses[0]
                    for extra in axis_losses[1:]:
                        loss = loss + extra
            else:
                loss = self.perceptual_function(input, target)

            if getattr(self, "channel_wise", False):
                return torch.mean(loss.squeeze(), dim=0)
            return torch.mean(loss)

    _FastFake3DPerceptualLoss.__name__ = base_cls.__name__
    _FastFake3DPerceptualLoss.__qualname__ = base_cls.__qualname__
    _FAST_PERCEPTUAL_SUBCLASSES[base_cls] = _FastFake3DPerceptualLoss
    return _FastFake3DPerceptualLoss


def optimize_perceptual_loss(
    module: nn.Module,
    *,
    channels_last: bool = True,
    batch_equal_axes: bool = True,
) -> int:
    """Accelerate any 2.5D MONAI ``PerceptualLoss`` / ``LPIPS`` inside ``module`` in place.

    Preserves exact ``state_dict`` keys and ``isinstance`` checks; idempotent and CPU-safe.
    Returns the number of perceptual loss modules accelerated (including already-accelerated ones).
    """
    count = 0
    for sub in module.modules():
        if _is_fake_3d_perceptual(sub):
            if not getattr(sub, "_mr_fast_perceptual", False):
                sub.__class__ = _make_fast_perceptual_subclass(type(sub))
            sub._mr_batch_equal_axes = bool(batch_equal_axes)
            fn = getattr(sub, "perceptual_function", None)
            if isinstance(fn, nn.Module) and _is_monai_lpips(fn):
                if not getattr(fn, "_mr_fast_lpips", False):
                    fn.__class__ = _make_fast_lpips_subclass(type(fn))
                on_cuda = any(p.is_cuda for p in fn.parameters()) or any(
                    b.is_cuda for b in fn.buffers()
                )
                if channels_last and on_cuda:
                    _convert_2d_convs_channels_last(fn)
                fn._mr_channels_last = bool(channels_last)
            count += 1
        elif _is_monai_lpips(sub):
            if not getattr(sub, "_mr_fast_lpips", False):
                sub.__class__ = _make_fast_lpips_subclass(type(sub))
            on_cuda = any(p.is_cuda for p in sub.parameters()) or any(
                b.is_cuda for b in sub.buffers()
            )
            if channels_last and on_cuda:
                _convert_2d_convs_channels_last(sub)
            sub._mr_channels_last = bool(channels_last)
    return count


def perceptual_runtime_stats(module: nn.Module) -> dict[str, Any]:
    """Summarize accelerated perceptual modules attached under ``module``."""
    perceptual_n = 0
    lpips_n = 0
    for sub in module.modules():
        if getattr(sub, "_mr_fast_perceptual", False):
            perceptual_n += 1
        if getattr(sub, "_mr_fast_lpips", False):
            lpips_n += 1
    return {"perceptual_modules": perceptual_n, "lpips_modules": lpips_n}
