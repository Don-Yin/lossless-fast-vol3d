"""In-place 3D VAE model conversion, inference folding, and PyTorch 2.1-2.7 runtime guards."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextlib import nullcontext
import os
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .kernels import _check_pair, _ensure_modern_ops, _fused
from .polyphase import _CL, PolyphaseNearestConv3d, _same_conv, _transfer_hooks


def _unwrap(module: nn.Module) -> nn.Module:
    while True:
        if hasattr(module, "module") and isinstance(module.module, nn.Module):
            module = module.module
        elif hasattr(module, "_orig_mod") and isinstance(module._orig_mod, nn.Module):
            module = module._orig_mod
        else:
            return module


def _infer_device(model: nn.Module, device: torch.device | str | None) -> torch.device:
    if device is not None:
        return torch.device(device)
    for tensor in model.parameters():
        return tensor.device
    for tensor in model.buffers():
        return tensor.device
    return torch.device("cpu")


def _extract_tensors(params: Any) -> list[Tensor]:
    tensors: list[Tensor] = []
    for item in params:
        if isinstance(item, Mapping):
            group_params = item.get("params", ())
            if isinstance(group_params, Tensor):
                tensors.append(group_params)
            else:
                tensors.extend(p for p in group_params if isinstance(p, Tensor))
        elif isinstance(item, Tensor):
            tensors.append(item)
    return tensors


def _can_fuse(params: list[Any]) -> bool:
    tensors = _extract_tensors(params)
    return bool(tensors) and all(p.is_cuda and p.is_floating_point() for p in tensors)


def _pair(x: Tensor, norm: nn.GroupNorm, conv: nn.Conv3d, zero: bool) -> Tensor:
    return _fused(x, norm, conv) if zero else conv(_fused(x, norm))


class _ResidualLayers(nn.Sequential):
    def forward(self, x: Tensor) -> Tensor:
        x = _pair(x, self[0], self[2], self.zero)
        return _pair(x, self[3], self[5], self.zero)


def _unwrap_conv(layer: nn.Module) -> nn.Conv3d:
    inner = layer.conv
    return inner if isinstance(inner, nn.Conv3d) else inner.conv


def _fast_shortcut(shortcut: nn.Module | None, x: Tensor) -> Tensor:
    if shortcut is None or isinstance(shortcut, nn.Identity):
        return x
    if x.is_cuda and x.is_contiguous(memory_format=_CL) and not shortcut._forward_hooks and not shortcut._forward_pre_hooks:
        conv: nn.Module | None = shortcut if isinstance(shortcut, nn.Conv3d) else None
        if conv is None and hasattr(shortcut, "conv"):
            inner = shortcut.conv
            if not inner._forward_hooks and not inner._forward_pre_hooks:
                if isinstance(inner, nn.Conv3d):
                    conv = inner
                elif hasattr(inner, "conv") and isinstance(inner.conv, nn.Conv3d):
                    if not inner.conv._forward_hooks and not inner.conv._forward_pre_hooks:
                        conv = inner.conv
        if (
            isinstance(conv, nn.Conv3d)
            and conv.kernel_size == (1, 1, 1)
            and conv.stride == (1, 1, 1)
            and conv.padding == (0, 0, 0)
            and conv.dilation == (1, 1, 1)
            and conv.groups == 1
        ):
            return F.linear(x.permute(0, 2, 3, 4, 1), conv.weight.flatten(1), conv.bias).permute(0, 4, 1, 2, 3)
    return shortcut(x)


class _MonaiResidual(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        h = _pair(x, self.norm1, _unwrap_conv(self.conv1), self.zero)
        skip = _fast_shortcut(getattr(self, "nin_shortcut", None), x)
        return skip + _pair(h, self.norm2, _unwrap_conv(self.conv2), self.zero)


class _FastGroupNorm(nn.GroupNorm):
    """Single-kernel replacement for Python-loop MaisiGroupNorm3D preserving keys, params, and hooks."""

    @classmethod
    def from_group_norm(cls, norm: nn.GroupNorm) -> "_FastGroupNorm":
        out = cls.__new__(cls)
        nn.Module.__init__(out)
        out.num_groups = norm.num_groups
        out.num_channels = norm.num_channels
        out.eps = norm.eps
        out.affine = norm.affine
        out._parameters["weight"] = norm.weight
        out._parameters["bias"] = norm.bias
        _transfer_hooks(norm, out)
        out.training = norm.training
        return out


def _maisi_inner_conv3d(module: nn.Module | None) -> nn.Conv3d | None:
    if (
        module is None
        or getattr(module, "num_splits", 1) > 1
        or getattr(module, "save_mem", False)
        or getattr(module, "print_info", False)
    ):
        return None
    inner = getattr(module, "conv", None)
    conv = getattr(inner, "conv", None)
    return conv if isinstance(conv, nn.Conv3d) else None


def _is_fast_maisi_gn(norm: nn.Module | None) -> bool:
    return (
        isinstance(norm, nn.GroupNorm)
        and not getattr(norm, "save_mem", False)
        and not getattr(norm, "norm_float16", False)
        and not getattr(norm, "print_info", False)
    )


def _is_monai_resblock(child: nn.Module) -> bool:
    if isinstance(child, _MonaiResidual) or getattr(child, "use_checkpoint", False):
        return False
    cls_name = type(child).__name__
    if cls_name in ("AEKLResBlock", "ResBlock"):
        return (
            isinstance(getattr(child, "norm1", None), nn.GroupNorm)
            and isinstance(getattr(child, "norm2", None), nn.GroupNorm)
            and isinstance(getattr(getattr(child, "conv1", None), "conv", None), nn.Conv3d)
            and isinstance(getattr(getattr(child, "conv2", None), "conv", None), nn.Conv3d)
        )
    if cls_name != "MaisiResBlock" or getattr(child, "save_mem", False):
        return False
    norm1, norm2 = getattr(child, "norm1", None), getattr(child, "norm2", None)
    if not (_is_fast_maisi_gn(norm1) and _is_fast_maisi_gn(norm2)):
        return False
    conv1 = _maisi_inner_conv3d(getattr(child, "conv1", None))
    conv2 = _maisi_inner_conv3d(getattr(child, "conv2", None))
    if conv1 is None or conv2 is None:
        return False
    shortcut = getattr(child, "nin_shortcut", None)
    if shortcut is not None and not isinstance(shortcut, nn.Identity):
        if _maisi_inner_conv3d(shortcut) is None:
            return False
    return all(
        norm.affine
        and 1 <= norm.num_channels <= 512
        and norm.num_channels == conv.in_channels
        and _same_conv(conv)
        and conv.bias is not None
        and conv.groups == 1
        for norm, conv in ((norm1, conv1), (norm2, conv2))
    )


def _convert_residual(child: nn.Module, zero: bool) -> nn.Module:
    if isinstance(child, (_ResidualLayers, _MonaiResidual)):
        child.zero = zero
        return child
    if _is_monai_resblock(child):
        replacement: nn.Module = _MonaiResidual()
        pairs = ((child.norm1, _unwrap_conv(child.conv1)), (child.norm2, _unwrap_conv(child.conv2)))
    elif (
        type(child) is nn.Sequential
        and len(child) == 6
        and all(isinstance(layer, kind) for layer, kind in zip(child, (nn.GroupNorm, nn.SiLU, nn.Conv3d) * 2))
    ):
        replacement = _ResidualLayers()
        pairs = ((child[0], child[2]), (child[3], child[5]))
    else:
        return child
    for norm, conv in pairs:
        _check_pair(norm, conv)
    for key, layer in child._modules.items():
        replacement.add_module(key, layer)
    _transfer_hooks(child, replacement)
    replacement.training = child.training
    replacement.zero = zero
    return replacement


def _is_frozen_conv(conv: nn.Conv3d) -> bool:
    return (not conv.weight.requires_grad) and (conv.bias is None or not conv.bias.requires_grad)


def accelerate_3d_vae(
    model: nn.Module,
    *,
    polyphase_upsample: bool = True,
    zero_save_y: bool = True,
    channels_last: bool = True,
) -> nn.Module:
    """Rewrite ResVAE3D, MONAI AutoencoderKL, and AutoencoderKlMaisi blocks in place.

    Convert before DDP wrapping, optimizer construction, or ``torch.compile``.
    Preserves exact ``state_dict`` keys, parameter identities, and registered
    forward/pre-forward/backward hooks (including FiLM conditioning hooks).
    Blocks with ``use_checkpoint=True`` or ``save_mem=True`` are left unchanged;
    standalone ``MaisiGroupNorm3D`` layers with ``save_mem=False`` are replaced
    by single-kernel ``nn.GroupNorm`` wrappers sharing the exact same parameters.
    Frozen ``Upsample(nearest/trilinear) + Conv3d`` layers (e.g. encoder-only
    norm steering or frozen-backbone input steering) use pre-folded polyphase
    convolutions that remain exact and differentiable with respect to inputs.
    """
    if torch.cuda.is_available():
        _ensure_modern_ops()
    converted_resblocks = 0
    converted_upsamplers = 0
    converted_standalone_norms = 0
    for parent in list(model.modules()):
        children = list(parent._modules.items())
        for i, (name, child) in enumerate(children):
            if name == "block" or isinstance(child, _MonaiResidual) or _is_monai_resblock(child):
                updated = _convert_residual(child, zero_save_y)
                if updated is not child:
                    setattr(parent, name, updated)
                    converted_resblocks += 1
                    child = updated
            if not polyphase_upsample:
                continue
            if (
                isinstance(parent, nn.Sequential)
                and isinstance(child, nn.Upsample)
                and child.mode == "nearest"
                and child.scale_factor in (2.0, (2.0, 2.0, 2.0))
                and i + 1 < len(children)
            ):
                key, conv = children[i + 1]
                owner: nn.Module = parent
                if name == "upsample_non_trainable" and key == "postconv":
                    owner, key, conv = conv, "conv", getattr(conv, "conv", None)
                if _same_conv(conv) and not isinstance(conv, PolyphaseNearestConv3d):
                    if _is_frozen_conv(conv):
                        from .inference import PreFoldedPolyphaseNearestConv3d

                        if not isinstance(conv, PreFoldedPolyphaseNearestConv3d):
                            setattr(
                                owner,
                                key,
                                PreFoldedPolyphaseNearestConv3d.from_conv(conv, channels_last=channels_last),
                            )
                            setattr(parent, name, nn.Identity())
                            converted_upsamplers += 1
                    else:
                        setattr(owner, key, PolyphaseNearestConv3d.from_conv(conv))
                        setattr(parent, name, nn.Identity())
                        converted_upsamplers += 1
            elif (
                type(child).__name__ == "MaisiUpsample"
                and not getattr(child, "use_convtranspose", False)
                and not getattr(child, "save_mem", False)
            ):
                inner_conv = _maisi_inner_conv3d(getattr(child, "conv", None))
                if _same_conv(inner_conv) and _is_frozen_conv(inner_conv):
                    from .inference import PolyphaseTrilinearConv3d, _MaisiPolyphaseUpsample

                    if not isinstance(inner_conv, PolyphaseTrilinearConv3d):
                        child.conv.conv.conv = PolyphaseTrilinearConv3d.from_conv(
                            inner_conv, channels_last=channels_last,
                        )
                        replacement = _MaisiPolyphaseUpsample()
                        for k, layer in child._modules.items():
                            replacement.add_module(k, layer)
                        _transfer_hooks(child, replacement)
                        replacement.training = child.training
                        setattr(parent, name, replacement)
                        converted_upsamplers += 1
    # Replace standalone Python-loop MaisiGroupNorm3D outside already-fused residual blocks.
    for parent in list(model.modules()):
        if isinstance(parent, (_ResidualLayers, _MonaiResidual)):
            continue
        for name, child in list(parent._modules.items()):
            if type(child).__name__ == "MaisiGroupNorm3D" and _is_fast_maisi_gn(child):
                setattr(parent, name, _FastGroupNorm.from_group_norm(child))
                converted_standalone_norms += 1
    has_conv3d = False
    if channels_last:
        for layer in model.modules():
            if isinstance(layer, nn.Conv3d):
                has_conv3d = True
                layer.to(memory_format=_CL)
    model._vol3d_stats = {
        "resblocks": converted_resblocks,
        "upsamplers": converted_upsamplers,
        "standalone_norms": converted_standalone_norms,
        "channels_last": bool(channels_last and has_conv3d),
    }
    return model


def prepare_for_inference(
    model: nn.Module,
    *,
    dtype: torch.dtype | None = None,
) -> nn.Module:
    """Switch ``model`` to eval mode and pre-fold all ``PolyphaseNearestConv3d`` layers."""
    model.eval()
    for layer in model.modules():
        if isinstance(layer, PolyphaseNearestConv3d):
            layer.fold_for_inference(dtype=dtype)
    return model


def align_singleton_grad_strides_(model: nn.Module) -> None:
    """Align singleton gradient strides for fused AdamW without copying or changing values.

    cuDNN and Inductor may materialize a contiguous gradient whose singleton
    dimension stride (e.g., stem ``C_in = 1``) differs from the ``channels_last_3d``
    parameter stride. Only updates stride metadata after verifying all
    non-singleton strides match identically.
    """
    for p in model.parameters():
        grad = p.grad
        if grad is None or 1 not in p.shape or grad.stride() == p.stride():
            continue
        if any(d != 1 and a != b for d, a, b in zip(p.shape, p.stride(), grad.stride())):
            raise RuntimeError("non-singleton gradient stride mismatch")
        p.grad = grad.as_strided(p.shape, p.stride())


def configure_cuda_backend(
    *,
    allow_tf32: bool | None = None,
    cudnn_benchmark: bool = True,
    deterministic: bool = False,
    disable_inductor_precision_cache: bool = True,
) -> dict[str, Any]:
    """Configure CUDA cuDNN/TF32 flags and guard PyTorch 2.7 Inductor precision caches.

    On PyTorch 2.7, Inductor's FX/Autograd caches can reuse an FP16 compiled
    graph under BF16 autocast even after ``torch._dynamo.reset()``. Setting
    ``TORCHINDUCTOR_FX_GRAPH_CACHE=0`` and ``TORCHINDUCTOR_AUTOGRAD_CACHE=0``
    prevents cross-precision graph reuse while keeping compiled Triton kernels.
    """
    inductor_disabled = False
    if disable_inductor_precision_cache:
        os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "0")
        os.environ.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "0")
        inductor_disabled = True
    cuda_ready = torch.cuda.is_available()
    if cuda_ready:
        torch.backends.cudnn.benchmark = bool(cudnn_benchmark)
        torch.backends.cudnn.deterministic = bool(deterministic)
        if allow_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
            torch.backends.cudnn.allow_tf32 = bool(allow_tf32)
    return {
        "cuda_available": cuda_ready,
        "cudnn_benchmark": bool(cudnn_benchmark) if cuda_ready else False,
        "deterministic": bool(deterministic) if cuda_ready else False,
        "allow_tf32": allow_tf32 if cuda_ready else None,
        "inductor_cache_disabled": inductor_disabled,
    }


def _has_native_bf16(device: torch.device | None = None) -> bool:
    """Return True only for hardware BF16 (sm_80+), avoiding PyTorch 2.7 V100 emulation."""
    if not torch.cuda.is_available():
        return False
    try:
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            return False
    except TypeError:
        if not torch.cuda.is_bf16_supported():
            return False
    dev = device if (device is not None and device.type == "cuda") else None
    return torch.cuda.get_device_capability(dev)[0] >= 8


def autocast_context(
    device: torch.device | str | None,
    *,
    enabled: bool = True,
    dtype: torch.dtype | None = None,
):
    """Return GradScaler-free CUDA BF16 autocast (or explicit dtype); no-op on CPU/non-BF16."""
    if not enabled or device is None:
        return nullcontext()
    dev = torch.device(device)
    if dev.type != "cuda":
        return nullcontext()
    if dtype is None:
        if not _has_native_bf16(dev):
            return nullcontext()
        dtype = torch.bfloat16
    return torch.amp.autocast("cuda", dtype=dtype, enabled=True)


def make_adamw(
    parameters: Any,
    *,
    lr: float,
    weight_decay: float = 0.0,
    amp: bool = False,
    eps: float | None = None,
    betas: tuple[float, float] = (0.9, 0.999),
    **kwargs: Any,
) -> torch.optim.AdamW:
    """Create AdamW with automatic CUDA fused kernel selection and AMP-safe epsilon."""
    params = list(parameters)
    resolved_eps = (1e-6 if amp else 1e-8) if eps is None else eps
    fused = kwargs.pop("fused", _can_fuse(params))
    return torch.optim.AdamW(
        params,
        lr=lr,
        weight_decay=weight_decay,
        betas=betas,
        eps=resolved_eps,
        fused=fused,
        **kwargs,
    )


def step_optimizer(
    optimizer: torch.optim.Optimizer,
    models: nn.Module | Iterable[nn.Module] | None = None,
    *,
    clip_grad_norm: float | None = None,
    parameters: Iterable[Tensor] | None = None,
    zero_grad: bool = True,
    error_if_nonfinite: bool = False,
) -> None:
    """Align singleton grad strides for fused AdamW, optionally clip, step, and zero_grad."""
    model_list: list[nn.Module] = []
    if isinstance(models, nn.Module):
        model_list = [models]
    elif models is not None:
        model_list = [m for m in models if m is not None]
    for module in model_list:
        align_singleton_grad_strides_(_unwrap(module))
    if clip_grad_norm is not None:
        clip_params = (
            list(parameters)
            if parameters is not None
            else [p for group in optimizer.param_groups for p in group["params"]]
        )
        grad_tensors = [p for p in clip_params if p.grad is not None]
        if grad_tensors:
            use_foreach = all(p.is_cuda and p.is_floating_point() for p in grad_tensors)
            try:
                torch.nn.utils.clip_grad_norm_(
                    grad_tensors,
                    clip_grad_norm,
                    error_if_nonfinite=error_if_nonfinite,
                    foreach=use_foreach,
                )
            except TypeError:
                torch.nn.utils.clip_grad_norm_(
                    grad_tensors, clip_grad_norm, error_if_nonfinite=error_if_nonfinite
                )
    optimizer.step()
    if zero_grad:
        optimizer.zero_grad(set_to_none=True)
