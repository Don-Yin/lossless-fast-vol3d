"""Exact 27/8 polyphase nearest-2x upsampling + 3x3x3 convolution.

Replaces ``Conv3d(Upsample(x, scale_factor=2, mode="nearest"))`` with a folded
2x2x2 phase-grouped convolution on the pre-upsample grid, an injective strided
phase interleave in forward, and a direct-scatter backward that avoids
``index_add_`` and preserves ``channels_last_3d`` layout.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

_CL = torch.channels_last_3d

_HOOK_ATTRS = (
    "_forward_hooks",
    "_forward_hooks_with_kwargs",
    "_forward_hooks_always_called",
    "_forward_pre_hooks",
    "_forward_pre_hooks_with_kwargs",
    "_backward_hooks",
    "_backward_pre_hooks",
    "_is_full_backward_hook",
)


def _is_compiling() -> bool:
    compiler = getattr(torch, "compiler", None)
    if compiler is not None and hasattr(compiler, "is_compiling"):
        return bool(compiler.is_compiling())
    dynamo = getattr(torch, "_dynamo", None)
    if dynamo is not None and hasattr(dynamo, "is_compiling"):
        return bool(dynamo.is_compiling())
    return False


def _transfer_hooks(source: nn.Module, target: nn.Module) -> None:
    """Keep registered hooks and RemovableHandle dict identities intact across module swaps."""
    for attr in _HOOK_ATTRS:
        if hasattr(source, attr):
            setattr(target, attr, getattr(source, attr))


def _same_conv(conv: object) -> bool:
    return isinstance(conv, nn.Conv3d) and (
        conv.kernel_size,
        conv.padding,
        conv.stride,
        conv.dilation,
        conv.padding_mode,
    ) == ((3, 3, 3), (1, 1, 1), (1, 1, 1), (1, 1, 1), "zeros")


def fold_nearest_weight(w: Tensor) -> Tensor:
    """Fold each 3-tap spatial axis into even and odd 2-tap filters (width fastest).

    For a ``(C_out, C_in_per_group, 3, 3, 3)`` kernel, returns a
    ``(8 * C_out, C_in_per_group, 2, 2, 2)`` kernel whose 8 phase slices reproduce
    ``Conv3d(Upsample(x, scale_factor=2, mode="nearest"), padding=1)`` exactly in
    real arithmetic on the pre-upsample grid with ``padding=1``.
    """
    for axis in (2, 4, 6):
        left, middle, right = w.unbind(axis)
        even = torch.stack((left, middle + right), dim=axis)
        odd = torch.stack((left + middle, right), dim=axis)
        w = torch.stack((even, odd), dim=axis)
    return w.permute(0, 2, 4, 6, 1, 3, 5, 7).flatten(0, 3)


def _interleave_forward(z: Tensor) -> Tensor:
    """Crop the 1-voxel halo and interleave the 8 spatial phases via an injective view."""
    n, cp, dh, hh, wh = z.shape
    d, h, w = dh - 1, hh - 1, wh - 1
    sn, sc, sd, sh, sw = z.stride()
    y = z.as_strided(
        (n, d, 2, h, 2, w, 2, cp // 8),
        (sn, sd, sd + 4 * sc, sh, sh + 2 * sc, sw, sw + sc, 8 * sc),
    )
    return y.reshape(n, 2 * d, 2 * h, 2 * w, cp // 8).permute(0, 4, 1, 2, 3)


class _Interleave(torch.autograd.Function):
    """Crop the halo and interleave phases; the injective view needs no index_add."""

    @staticmethod
    def forward(ctx, z: Tensor) -> Tensor:
        return _interleave_forward(z)

    @staticmethod
    def backward(ctx, dy: Tensor) -> Tensor:
        n, c, d2, h2, w2 = dy.shape
        d, h, w = d2 // 2, h2 // 2, w2 // 2
        dz = dy.new_zeros(n, d + 1, h + 1, w + 1, 8 * c)
        # Dense NDHWC layout; explicit strides keep Torch 2.6/2.7 fullgraph traceable.
        sw = 8 * c
        sh = (w + 1) * sw
        sd = (h + 1) * sh
        sn = (d + 1) * sd
        dst = dz.as_strided(
            (n, c, d, 2, h, 2, w, 2),
            (sn, 8, sd, sd + 4, sh, sh + 2, sw, sw + 1),
        )
        dst.copy_(dy.view_as(dst))
        return dz.permute(0, 4, 1, 2, 3)


class PolyphaseNearestConv3d(nn.Conv3d):
    """Nearest 2x upsample followed by zero-padded 3x3x3 Conv3d on the pre-upsample grid.

    Exact in real arithmetic (27/8 FLOP reduction vs post-upsample 3x3x3 Conv3d);
    folding changes floating-point summation order only. Inherits ``weight`` and
    ``bias`` keys directly from ``nn.Conv3d`` for strict ``state_dict`` parity.

    Call :meth:`fold_for_inference` in ``eval()`` mode to pre-fold and cache the
    2x2x2 phase kernel without altering ``state_dict`` keys. The cache clears
    automatically on ``train(True)``, ``load_state_dict``, or ``.to(...)``.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        groups: int = 1,
        bias: bool = True,
        device=None,
        dtype=None,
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
        self._folded_weight: Tensor | None = None
        self._folded_bias: Tensor | None = None
        self._folded_versions: tuple[int, int | None] | None = None

    @classmethod
    def from_conv(cls, conv: nn.Conv3d) -> "PolyphaseNearestConv3d":
        """Reuse the original Parameters and keys without drawing new random weights."""
        if not _same_conv(conv):
            raise ValueError("expected a zero-padded 3x3x3 Conv3d with unit stride and dilation")
        result = cls(
            conv.in_channels,
            conv.out_channels,
            groups=conv.groups,
            bias=conv.bias is not None,
            device="meta",
            dtype=conv.weight.dtype,
        )
        result.weight, result.bias = conv.weight, conv.bias
        _transfer_hooks(conv, result)
        return result.train(conv.training)

    def clear_folded_cache(self) -> None:
        """Drop any cached pre-folded inference weights."""
        self._folded_weight = None
        self._folded_bias = None
        self._folded_versions = None

    def fold_for_inference(
        self,
        *,
        dtype: torch.dtype | None = None,
    ) -> "PolyphaseNearestConv3d":
        """Pre-fold and cache the 2x2x2 phase kernel for zero-overhead inference.

        Stored as plain Python attributes (not registered buffers) so
        ``state_dict()`` keys remain identical to stock ``nn.Conv3d``.
        """
        if self.weight.is_meta:
            raise ValueError("cannot pre-fold meta-device parameters")
        with torch.no_grad():
            w = fold_nearest_weight(self.weight.detach())
            if dtype is not None:
                w = w.to(dtype=dtype)
            self._folded_weight = w.contiguous(memory_format=_CL)
            if self.bias is None:
                self._folded_bias = None
                bias_ver = None
            else:
                b = self.bias.detach().repeat_interleave(8)
                if dtype is not None:
                    b = b.to(dtype=dtype)
                self._folded_bias = b.contiguous()
                bias_ver = self.bias._version
            self._folded_versions = (self.weight._version, bias_ver)
        return self

    def train(self, mode: bool = True) -> "PolyphaseNearestConv3d":
        if mode:
            self.clear_folded_cache()
        return super().train(mode)

    def _apply(self, fn, recurse: bool = True):
        self.clear_folded_cache()
        return super()._apply(fn, recurse=recurse)

    def _load_from_state_dict(self, *args, **kwargs):
        self.clear_folded_cache()
        return super()._load_from_state_dict(*args, **kwargs)

    def _use_cached_weights(self, x: Tensor) -> tuple[Tensor, Tensor | None] | None:
        fw = self._folded_weight
        if fw is None or self.training or torch.is_grad_enabled():
            return None
        if fw.device != self.weight.device:
            return None
        if not _is_compiling():
            expected_ver = (
                self.weight._version,
                None if self.bias is None else self.bias._version,
            )
            if self._folded_versions != expected_ver:
                return None
        fb = self._folded_bias
        if fw.dtype != x.dtype and not torch.is_autocast_enabled():
            fw = fw.to(dtype=x.dtype)
            fb = None if fb is None else fb.to(dtype=x.dtype)
        return fw, fb

    def forward(self, x: Tensor) -> Tensor:
        unbatched = x.ndim == 4
        if unbatched:
            x = x.unsqueeze(0)
        cached = self._use_cached_weights(x)
        if cached is not None:
            w, b = cached
            y = _interleave_forward(F.conv3d(x, w, b, padding=1, groups=self.groups))
        else:
            w = fold_nearest_weight(self.weight).contiguous(memory_format=_CL)
            b = None if self.bias is None else self.bias.repeat_interleave(8)
            z = F.conv3d(x, w, b, padding=1, groups=self.groups)
            y = _Interleave.apply(z) if torch.is_grad_enabled() else _interleave_forward(z)
        return y.squeeze(0) if unbatched else y
