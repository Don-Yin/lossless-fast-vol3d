"""CPU and CUDA unit tests for lossless-fast-vol3d (import lossless_fast_vol3d)."""

from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
import os
import subprocess
import sys

import pytest
import torch
from torch import nn
from torch.nn import functional as F

import lossless_fast_vol3d
from lossless_fast_vol3d import (
    PolyphaseNearestConv3d,
    TritonFusedGroupNormSiLU,
    ZeroSaveGNSiLUConv3d,
    accelerate_3d_vae,
    align_singleton_grad_strides_,
    autocast_context,
    configure_cuda_backend,
    fused_group_norm_silu_infer,
    make_adamw,
    prepare_for_inference,
    step_optimizer,
)
from lossless_fast_vol3d.convert import _has_native_bf16


def _wrapped_conv(channels: int = 6) -> nn.Sequential:
    return nn.Sequential(OrderedDict(conv=nn.Conv3d(channels, channels, 3, padding=1)))


class ResBlock3D(nn.Module):
    def __init__(self, channels: int = 6) -> None:
        super().__init__()
        self.block = nn.Sequential(
            *[
                layer
                for _ in range(2)
                for layer in (
                    nn.GroupNorm(min(32, max(1, channels // 2)), channels),
                    nn.SiLU(),
                    nn.Conv3d(channels, channels, 3, padding=1),
                )
            ]
        )
        self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x) + self.skip(x)


class AEKLResBlock(nn.Module):
    def __init__(self, channels: int = 6, *, use_checkpoint: bool = False) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(3, channels)
        self.norm2 = nn.GroupNorm(3, channels)
        self.conv1 = _wrapped_conv(channels)
        self.conv2 = _wrapped_conv(channels)
        self.nin_shortcut = nn.Identity()
        self.use_checkpoint = use_checkpoint

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        return self.nin_shortcut(x) + self.conv2(F.silu(self.norm2(h)))


def test_lazy_cpu_import_without_triton():
    """Importing lossless_fast_vol3d must not eagerly import triton on CPU-only environments."""
    src_dir = os.path.dirname(os.path.dirname(lossless_fast_vol3d.__file__))
    code = (
        f"import sys; sys.path.insert(0, {src_dir!r}); "
        "import lossless_fast_vol3d; assert 'triton' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize("groups,bias", [(1, True), (2, False)])
@pytest.mark.parametrize("layout", [torch.contiguous_format, torch.channels_last_3d])
def test_polyphase_exact_forward_and_backward(groups, bias, layout):
    conv = nn.Conv3d(4, 6, 3, padding=1, groups=groups, bias=bias, dtype=torch.double)
    with torch.no_grad():
        for p in conv.parameters():
            p.random_(-3, 4)
    phase = PolyphaseNearestConv3d.from_conv(conv)
    assert phase.weight is conv.weight and phase.bias is conv.bias
    x = torch.randint(-3, 4, (2, 4, 1, 3, 5), dtype=torch.double).to(memory_format=layout).requires_grad_()
    expected = conv(F.interpolate(x, scale_factor=2, mode="nearest"))
    actual = phase(x)
    dy = torch.randint_like(expected, -2, 3).to(memory_format=layout)
    inputs = (x, *conv.parameters())
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, dy),
        torch.autograd.grad(expected, inputs, dy),
        rtol=0,
        atol=0,
    )
    # Unbatched 4D input check
    with torch.no_grad():
        x4 = x.detach()[0]
        torch.testing.assert_close(phase(x4), expected.detach()[0], rtol=0, atol=0)


def test_polyphase_prefolded_inference_and_invalidation():
    conv = nn.Conv3d(4, 6, 3, padding=1, bias=True, dtype=torch.double)
    with torch.no_grad():
        for p in conv.parameters():
            p.random_(-3, 4)
    phase = PolyphaseNearestConv3d.from_conv(conv)
    orig_keys = list(phase.state_dict().keys())
    prepare_for_inference(phase)
    assert not phase.training
    assert phase._folded_weight is not None
    # Pre-folded weights must never pollute checkpoint state_dict keys.
    assert list(phase.state_dict().keys()) == orig_keys == ["weight", "bias"]

    x = torch.randint(-3, 4, (1, 4, 2, 3, 4), dtype=torch.double)
    with torch.inference_mode():
        expected = conv(F.interpolate(x, scale_factor=2, mode="nearest"))
        actual = phase(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    # In-place weight edit invalidates version check automatically.
    with torch.no_grad():
        phase.weight.add_(1.0)
        expected_mut = conv(F.interpolate(x, scale_factor=2, mode="nearest"))
        actual_mut = phase(x)
    torch.testing.assert_close(actual_mut, expected_mut, rtol=0, atol=0)

    # train(True), load_state_dict, and .to() clear cached folded weights.
    phase.fold_for_inference()
    assert phase._folded_weight is not None
    phase.train(True)
    assert phase._folded_weight is None

    phase.eval().fold_for_inference()
    phase.load_state_dict(conv.state_dict(), strict=True)
    assert phase._folded_weight is None

    phase.eval().fold_for_inference()
    phase.to(dtype=torch.float32)
    assert phase._folded_weight is None


@pytest.mark.parametrize("monai", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test_convert_roundtrip(monai, enabled):
    up = nn.Upsample(scale_factor=(2.0, 2.0, 2.0), mode="nearest")
    if monai:
        decoder = nn.Sequential(OrderedDict(upsample_non_trainable=up, postconv=_wrapped_conv()))
        residual = AEKLResBlock()
    else:
        decoder = nn.Sequential(up, nn.Conv3d(6, 6, 3, padding=1))
        residual = ResBlock3D()
    stock = nn.Sequential(residual, decoder, nn.GroupNorm(3, 6)).eval()
    model = deepcopy(stock)
    params = dict(model.named_parameters())
    terminal = model[-1]
    assert model is accelerate_3d_vae(model, polyphase_upsample=enabled, zero_save_y=enabled)
    assert model[-1] is terminal
    stack = model[0] if monai else model[0].block
    assert stack.zero is enabled and not stack.training
    assert isinstance(model[1][0], nn.Identity if enabled else nn.Upsample)
    assert sum(isinstance(m, PolyphaseNearestConv3d) for m in model.modules()) == int(enabled)
    assert model._vol3d_stats["resblocks"] == 1
    assert model._vol3d_stats["upsamplers"] == int(enabled)
    assert all(params[k] is p for k, p in model.named_parameters())
    model.load_state_dict(stock.state_dict(), strict=True)
    stock.load_state_dict(model.state_dict(), strict=True)
    with pytest.raises(ValueError, match="CUDA"):
        model(torch.randn(1, 6, 2, 2, 2))


def test_film_hooks_preserved_and_fire(monkeypatch):
    import lossless_fast_vol3d.convert as convert_mod

    class _MiniFiLMWrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList(
                [
                    AEKLResBlock(),
                    nn.Sequential(
                        OrderedDict(
                            upsample_non_trainable=nn.Upsample(scale_factor=(2.0, 2.0, 2.0), mode="nearest"),
                            postconv=_wrapped_conv(),
                        )
                    ),
                    AEKLResBlock(),
                ]
            )
            self.scale = 1.0
            self.shift = 0.0
            self.events: list[str] = []
            self.handles = [
                self.blocks[0].register_forward_pre_hook(self._pre_hook),
                self.blocks[0].register_forward_hook(self._film_hook("enc")),
                self.blocks[2].register_forward_hook(self._film_hook("dec")),
                self.blocks[2].register_full_backward_hook(self._bwd_hook),
            ]

        def _pre_hook(self, _mod, inputs):
            self.events.append("pre")
            return inputs

        def _film_hook(self, tag):
            def _hook(_mod, _inputs, output):
                self.events.append(f"fwd:{tag}")
                return self.scale * output + self.shift

            return _hook

        def _bwd_hook(self, _mod, _grad_in, _grad_out):
            self.events.append("bwd")
            return None

        def forward(self, x):
            for block in self.blocks:
                x = block(x)
            return x

    torch.manual_seed(0)
    ref = _MiniFiLMWrapper()
    fast = deepcopy(ref)
    for h in fast.handles:
        h.remove()
    fast.handles = [
        fast.blocks[0].register_forward_pre_hook(fast._pre_hook),
        fast.blocks[0].register_forward_hook(fast._film_hook("enc")),
        fast.blocks[2].register_forward_hook(fast._film_hook("dec")),
        fast.blocks[2].register_full_backward_hook(fast._bwd_hook),
    ]

    orig0, orig2 = fast.blocks[0], fast.blocks[2]
    accelerate_3d_vae(fast, polyphase_upsample=True, zero_save_y=True, channels_last=False)
    assert fast.blocks[0] is not orig0 and fast.blocks[2] is not orig2
    assert fast.blocks[0]._forward_hooks is orig0._forward_hooks
    assert fast.blocks[0]._forward_pre_hooks is orig0._forward_pre_hooks
    assert fast.blocks[2]._backward_hooks is orig2._backward_hooks
    assert fast.blocks[2]._is_full_backward_hook is True

    def _cpu_ref_fused(x, norm, conv=None):
        y = F.silu(norm(x))
        return conv(y) if conv is not None else y

    monkeypatch.setattr(convert_mod, "_fused", _cpu_ref_fused)

    x_a = torch.randn(1, 6, 4, 4, 4, requires_grad=True)
    x_b = x_a.detach().clone().requires_grad_()
    outputs = {}
    for label, scale, shift in (("cond_a", 1.0, 0.0), ("cond_b", 2.25, -0.5)):
        ref.events.clear()
        fast.events.clear()
        ref.scale, ref.shift = scale, shift
        fast.scale, fast.shift = scale, shift
        ref.zero_grad(set_to_none=True)
        fast.zero_grad(set_to_none=True)
        y_ref = ref(x_a)
        y_fast = fast(x_b)
        y_ref.sum().backward()
        y_fast.sum().backward()
        assert ref.events == ["pre", "fwd:enc", "fwd:dec", "bwd"]
        assert fast.events == ["pre", "fwd:enc", "fwd:dec", "bwd"]
        torch.testing.assert_close(y_fast, y_ref, atol=1e-5, rtol=1e-5)
        for (_, p_ref), (_, p_fast) in zip(ref.named_parameters(), fast.named_parameters()):
            torch.testing.assert_close(p_fast.grad, p_ref.grad, atol=1e-4, rtol=1e-4)
        outputs[label] = y_fast.detach().clone()

    assert (outputs["cond_a"] - outputs["cond_b"]).abs().max().item() > 1e-2
    for h in fast.handles:
        h.remove()
    fast.events.clear()
    with torch.no_grad():
        fast(x_b.detach())
    assert fast.events == []


def test_use_checkpoint_guard():
    block = AEKLResBlock(6, use_checkpoint=False)
    guarded = AEKLResBlock(6, use_checkpoint=True)
    model = nn.Sequential(block, guarded)
    handle = block.register_forward_hook(lambda _m, _i, out: out)
    accelerate_3d_vae(model, polyphase_upsample=False, zero_save_y=False, channels_last=False)
    assert model[0] is not block
    assert model[1] is guarded  # use_checkpoint=True must not be silently bypassed
    assert model[0]._forward_hooks is block._forward_hooks
    handle.remove()
    assert len(model[0]._forward_hooks) == 0


def test_align_singleton_grad_strides():
    stem = nn.Conv3d(1, 4, 3).to(memory_format=torch.channels_last_3d)
    w = stem.weight
    original = torch.randn(w.shape)
    assert original.stride() != w.stride()
    w.grad = original
    align_singleton_grad_strides_(stem)
    assert w.grad.stride() == w.stride() and w.grad.data_ptr() == original.data_ptr()
    assert torch.equal(w.grad, original)
    w.grad = original.transpose(2, 3)
    with pytest.raises(RuntimeError, match="non-singleton"):
        align_singleton_grad_strides_(stem)


def test_configure_cuda_backend_and_inductor_guard(monkeypatch):
    monkeypatch.delenv("TORCHINDUCTOR_FX_GRAPH_CACHE", raising=False)
    monkeypatch.delenv("TORCHINDUCTOR_AUTOGRAD_CACHE", raising=False)
    info = configure_cuda_backend(allow_tf32=False, disable_inductor_precision_cache=True)
    assert info["inductor_cache_disabled"] is True
    assert os.environ["TORCHINDUCTOR_FX_GRAPH_CACHE"] == "0"
    assert os.environ["TORCHINDUCTOR_AUTOGRAD_CACHE"] == "0"
    with autocast_context("cpu", enabled=True):
        assert torch.randn(2, 4).dtype == torch.float32


def test_make_adamw_and_step_optimizer():
    stem = nn.Conv3d(1, 4, 3, padding=1).to(memory_format=torch.channels_last_3d)
    opt_amp = make_adamw(stem.parameters(), lr=1e-3, weight_decay=1e-4, amp=True)
    assert opt_amp.defaults["eps"] == 1e-6
    assert opt_amp.defaults["fused"] is False

    opt_fp32 = make_adamw(stem.parameters(), lr=1e-3, amp=False)
    assert opt_fp32.defaults["eps"] == 1e-8

    stem.weight.grad = torch.randn(stem.weight.shape)
    stem.bias.grad = torch.randn(stem.bias.shape)
    assert stem.weight.grad.stride() != stem.weight.stride()
    before = stem.weight.detach().clone()
    step_optimizer(opt_amp, stem, clip_grad_norm=1.0, zero_grad=True)
    assert stem.weight.grad is None
    assert not torch.equal(stem.weight, before)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and Triton")
@pytest.mark.parametrize("channels", [32, 96, 512])
@pytest.mark.parametrize("zero", [False, True])
def test_cuda_gn_silu_and_zerosave_parity(channels, zero):
    pytest.importorskip("triton")
    torch.backends.cudnn.allow_tf32 = False
    norm = TritonFusedGroupNormSiLU(32, channels).cuda()
    conv = nn.Conv3d(channels, 4, 3, padding=1).cuda().to(memory_format=torch.channels_last_3d)
    run = ZeroSaveGNSiLUConv3d(norm, conv) if zero else nn.Sequential(norm, conv)
    if hasattr(torch.library, "triton_op"):
        run = torch.compile(run, fullgraph=True, dynamic=False, backend="aot_eager")
    x = torch.randn(2, channels, 3, 4, 5, device="cuda").to(memory_format=torch.channels_last_3d).requires_grad_()
    expected = conv(F.silu(F.group_norm(x, 32, norm.weight, norm.bias)))

    saved_inter = []

    def _pack(t):
        if t.shape == x.shape and t.data_ptr() != x.data_ptr():
            saved_inter.append(t.data_ptr())
        return t

    with torch.autograd.graph.saved_tensors_hooks(_pack, lambda t: t):
        actual = run(x)
    if not hasattr(torch.library, "triton_op"):
        assert bool(saved_inter) == (not zero)
    dy = torch.randn_like(expected)
    inputs = (x, *norm.parameters(), *conv.parameters())
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, dy),
        torch.autograd.grad(expected, inputs, dy),
        atol=1e-4,
        rtol=1e-4,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and Triton")
@pytest.mark.parametrize("channels", [32, 96, 512])
@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cuda_streaming_inference_parity(channels, inplace, dtype):
    pytest.importorskip("triton")
    if dtype == torch.bfloat16 and not _has_native_bf16():
        pytest.skip("Native hardware BF16 (sm_80+) unsupported on this GPU")
    torch.manual_seed(7)
    x = torch.randn(2, channels, 5, 6, 7, device="cuda", dtype=dtype).to(memory_format=torch.channels_last_3d)
    w = torch.randn(channels, device="cuda", dtype=torch.float32)
    b = torch.randn(channels, device="cuda", dtype=torch.float32)
    expected = F.silu(F.group_norm(x.float(), 32, w, b)).to(dtype)

    x_in = x.clone()
    out_stream = fused_group_norm_silu_infer(x_in, w, b, 32, inplace=inplace, streaming=True)
    if inplace:
        assert out_stream.data_ptr() == x_in.data_ptr()
    tol = 2e-2 if dtype == torch.bfloat16 else 1e-4
    torch.testing.assert_close(out_stream, expected, atol=tol, rtol=tol)

    if not inplace:
        out_par = fused_group_norm_silu_infer(x, w, b, 32, inplace=False, streaming=False)
        torch.testing.assert_close(out_par, expected, atol=tol, rtol=tol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and Triton")
def test_cuda_full_vae_train_and_prefolded_inference():
    pytest.importorskip("triton")
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(11)
    model = nn.Sequential(
        nn.Conv3d(1, 32, 3, padding=1),
        ResBlock3D(32),
        nn.Conv3d(32, 64, 3, stride=2, padding=1),
        ResBlock3D(64),
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.Conv3d(64, 32, 3, padding=1),
        ResBlock3D(32),
        nn.Conv3d(32, 1, 3, padding=1),
    ).cuda()
    ref = deepcopy(model)
    accelerate_3d_vae(model, polyphase_upsample=True, zero_save_y=True, channels_last=True)

    x = torch.randn(2, 1, 16, 16, 16, device="cuda")
    y_ref = ref(x)
    y_ref.abs().mean().backward()
    y_fast = model(x.to(memory_format=torch.channels_last_3d))
    y_fast.abs().mean().backward()
    torch.testing.assert_close(y_fast.contiguous(), y_ref, atol=1e-4, rtol=1e-4)

    opt = make_adamw(model.parameters(), lr=1e-4)
    assert opt.defaults["fused"] is True
    step_optimizer(opt, model)

    # Pre-folded inference with no_grad/inference_mode
    ref.load_state_dict(model.state_dict(), strict=True)
    ref.eval()
    prepare_for_inference(model)
    with torch.inference_mode():
        torch.testing.assert_close(
            model(x.to(memory_format=torch.channels_last_3d)).contiguous(),
            ref(x),
            atol=1e-4,
            rtol=1e-4,
        )


class MaisiGroupNorm3D(nn.GroupNorm):
    """Minimal replica of MONAI's loop-based MaisiGroupNorm3D for unit testing."""

    def __init__(self, num_groups, num_channels, *, save_mem=False, norm_float16=False, print_info=False):
        super().__init__(num_groups, num_channels)
        self.save_mem = save_mem
        self.norm_float16 = norm_float16
        self.print_info = print_info


class MaisiConvolution(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, pad=1, *, num_splits=1, save_mem=False):
        super().__init__()
        self.conv = nn.Sequential(OrderedDict(conv=nn.Conv3d(in_ch, out_ch, k, padding=pad)))
        self.num_splits = num_splits
        self.save_mem = save_mem
        self.print_info = False

    def forward(self, x):
        return self.conv(x)


class MaisiResBlock(nn.Module):
    def __init__(self, in_ch, out_ch=None, groups=4, *, save_mem=False, num_splits=1, norm_float16=False):
        super().__init__()
        out_ch = in_ch if out_ch is None else out_ch
        self.save_mem = save_mem
        self.norm1 = MaisiGroupNorm3D(groups, in_ch, save_mem=save_mem, norm_float16=norm_float16)
        self.conv1 = MaisiConvolution(in_ch, out_ch, num_splits=num_splits, save_mem=save_mem)
        self.norm2 = MaisiGroupNorm3D(groups, out_ch, save_mem=save_mem, norm_float16=norm_float16)
        self.conv2 = MaisiConvolution(out_ch, out_ch, num_splits=num_splits, save_mem=save_mem)
        self.nin_shortcut = (
            MaisiConvolution(in_ch, out_ch, k=1, pad=0, num_splits=num_splits, save_mem=save_mem)
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return self.nin_shortcut(x) + h


def test_maisi_resblock_and_standalone_gn_conversion_and_guards():
    b_ok = MaisiResBlock(8, 16, groups=4, save_mem=False)
    b_save = MaisiResBlock(8, 8, groups=4, save_mem=True)
    b_split = MaisiResBlock(8, 8, groups=4, num_splits=2)
    b_fp16 = MaisiResBlock(8, 8, groups=4, norm_float16=True)
    gn_ok = MaisiGroupNorm3D(4, 16, save_mem=False)
    gn_save = MaisiGroupNorm3D(4, 16, save_mem=True)
    model = nn.Sequential(b_ok, b_save, b_split, b_fp16, gn_ok, gn_save)
    ref = deepcopy(model)
    params = dict(model.named_parameters())
    hook_hits = []
    h = b_ok.register_forward_hook(lambda _m, _i, out: (hook_hits.append(1), out)[1])

    accelerate_3d_vae(model, polyphase_upsample=False, zero_save_y=True, channels_last=False)
    assert model._vol3d_stats["resblocks"] == 1
    # gn_ok + the 2 save_mem=False norms inside unconverted num_splits=2 b_split are upgraded;
    # b_save, b_fp16, and gn_save norms remain untouched.
    assert model._vol3d_stats["standalone_norms"] == 3
    assert model[0] is not b_ok
    assert model[1] is b_save and model[2] is b_split and model[3] is b_fp16
    assert type(b_save.norm1) is MaisiGroupNorm3D and type(b_fp16.norm1) is MaisiGroupNorm3D
    assert type(b_split.norm1).__name__ == "_FastGroupNorm"
    assert model[4] is not gn_ok and type(model[4]).__name__ == "_FastGroupNorm"
    assert model[5] is gn_save
    assert model[0]._forward_hooks is b_ok._forward_hooks
    assert all(params[k] is p for k, p in model.named_parameters())
    model.load_state_dict(ref.state_dict(), strict=True)
    ref.load_state_dict(model.state_dict(), strict=True)
    h.remove()


def test_eager_backward_single_saved_tensors_unpack_contract():
    """Guard against accessing ctx.saved_tensors twice inside _Eager.backward (breaks use_reentrant=False checkpoint)."""
    import inspect
    from lossless_fast_vol3d.kernels import _Eager

    src = inspect.getsource(_Eager.backward)
    assert "saved_tensors" not in src, f"_Eager.backward must not touch ctx.saved_tensors directly: {src}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and Triton")
def test_non_reentrant_checkpoint_with_accelerated_maisi_block():
    """Verify torch.utils.checkpoint(..., use_reentrant=False) works cleanly with _Eager backward."""
    from torch.utils.checkpoint import checkpoint

    torch.manual_seed(0)
    blk = MaisiResBlock(32, 32, groups=8, save_mem=False).cuda().eval().requires_grad_(False)
    ref = deepcopy(blk)
    accelerate_3d_vae(blk, polyphase_upsample=False, zero_save_y=True, channels_last=True)

    x_ref = torch.randn(1, 32, 8, 8, 8, device="cuda", requires_grad=True)
    x_fast = x_ref.detach().clone().requires_grad_(True)

    y_ref = checkpoint(ref, x_ref, use_reentrant=False, preserve_rng_state=False)
    y_ref.square().mean().backward()

    y_fast = checkpoint(
        blk,
        x_fast.to(memory_format=torch.channels_last_3d),
        use_reentrant=False,
        preserve_rng_state=False,
    )
    y_fast.square().mean().backward()

    torch.testing.assert_close(y_fast.contiguous(), y_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(x_fast.grad, x_ref.grad, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and Triton")
@pytest.mark.parametrize("mode", ["norm_steering", "input_only", "bias_only", "conv_only"])
@pytest.mark.parametrize("compile_mode", [False, True])
def test_cuda_frozen_backbone_backward_skips_replay_and_matches(mode, compile_mode, monkeypatch):
    pytest.importorskip("triton")
    if compile_mode and not hasattr(torch.library, "triton_op"):
        pytest.skip("torch.compile triton_op requires PyTorch 2.6+")
    import lossless_fast_vol3d.kernels as kernels_mod

    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(19)
    norm = TritonFusedGroupNormSiLU(8, 32).cuda()
    conv = nn.Conv3d(32, 32, 3, padding=1).cuda().to(memory_format=torch.channels_last_3d)
    x_base = torch.randn(2, 32, 4, 5, 6, device="cuda").to(memory_format=torch.channels_last_3d)

    # Configure frozen/trainable subsets for each adapter regime.
    norm.requires_grad_(mode == "norm_steering")
    conv.weight.requires_grad_(mode == "conv_only")
    conv.bias.requires_grad_(mode in ("bias_only", "conv_only"))
    x_need = mode in ("norm_steering", "input_only")

    ref_norm, ref_conv = deepcopy(norm), deepcopy(conv)
    x_ref = x_base.detach().clone().requires_grad_(x_need)
    x_fast = x_base.detach().clone().requires_grad_(x_need)

    y_ref = ref_conv(F.silu(F.group_norm(x_ref, 8, ref_norm.weight, ref_norm.bias)))
    dy = torch.randn_like(y_ref)

    run = ZeroSaveGNSiLUConv3d(norm, conv)
    if compile_mode:
        torch._dynamo.reset()
        run = torch.compile(run, fullgraph=True, dynamic=False, backend="aot_eager")

    replay_calls = 0
    target_attr = "_replay" if compile_mode else "_replay_raw"
    orig_replay = getattr(kernels_mod, target_attr)

    def _counting_replay(*args, **kwargs):
        nonlocal replay_calls
        replay_calls += 1
        return orig_replay(*args, **kwargs)

    monkeypatch.setattr(kernels_mod, target_attr, _counting_replay)

    y_fast = run(x_fast)
    if not compile_mode:
        replay_calls = 0  # eager: count backward replays only
    y_ref.backward(dy)
    y_fast.backward(dy)

    if compile_mode:
        # aot_eager: 1 real forward _replay + (1 traced backward _replay iff conv.weight trainable)
        expected_replays = 2 if mode == "conv_only" else 1
    else:
        expected_replays = 1 if mode == "conv_only" else 0
    assert replay_calls == expected_replays, f"mode={mode} compile={compile_mode} replay_calls={replay_calls}"

    torch.testing.assert_close(y_fast, y_ref, atol=1e-4, rtol=1e-4)
    if x_need:
        torch.testing.assert_close(x_fast.grad, x_ref.grad, atol=1e-4, rtol=1e-4)
    else:
        assert x_fast.grad is None
    for (name, p_ref), (_, p_fast) in zip(
        list(ref_norm.named_parameters()) + list(ref_conv.named_parameters()),
        list(norm.named_parameters()) + list(conv.named_parameters()),
    ):
        if p_ref.requires_grad:
            assert p_fast.grad is not None, f"missing grad for {name}"
            torch.testing.assert_close(p_fast.grad, p_ref.grad, atol=1e-4, rtol=1e-4)
        else:
            assert p_fast.grad is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and Triton")
def test_cuda_maisi_resblock_training_parity():
    pytest.importorskip("triton")
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(23)
    ref = nn.Sequential(
        MaisiResBlock(32, 64, groups=8, save_mem=False),
        MaisiResBlock(64, 64, groups=8, save_mem=False),
        MaisiGroupNorm3D(8, 64, save_mem=False),
    ).cuda()
    fast = deepcopy(ref)
    accelerate_3d_vae(fast, polyphase_upsample=False, zero_save_y=True, channels_last=True)
    assert fast._vol3d_stats["resblocks"] == 2
    assert fast._vol3d_stats["standalone_norms"] == 1

    x_ref = torch.randn(2, 32, 6, 6, 6, device="cuda", requires_grad=True)
    x_fast = x_ref.detach().clone().to(memory_format=torch.channels_last_3d).requires_grad_(True)
    y_ref = ref(x_ref)
    y_fast = fast(x_fast)
    dy = torch.randn_like(y_ref)
    y_ref.backward(dy)
    y_fast.backward(dy.to(memory_format=torch.channels_last_3d))

    torch.testing.assert_close(y_fast.contiguous(), y_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(x_fast.grad.contiguous(), x_ref.grad, atol=1e-4, rtol=1e-4)
    for (_, p_ref), (_, p_fast) in zip(ref.named_parameters(), fast.named_parameters()):
        torch.testing.assert_close(p_fast.grad.contiguous(), p_ref.grad, atol=1e-4, rtol=1e-4)


def test_import_does_not_load_triton_or_inductor():
    """Importing lossless_fast_vol3d must not eagerly import triton or torch._inductor."""
    import subprocess
    import sys

    code = (
        "import sys, lossless_fast_vol3d; "
        "assert 'triton' not in sys.modules, 'triton eagerly imported'; "
        "assert 'torch._inductor' not in sys.modules, 'torch._inductor eagerly imported'; "
        "print('LAZY_IMPORT_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "LAZY_IMPORT_OK" in proc.stdout


def test_frozen_polyphase_trilinear_and_nearest_input_grad_exact():
    """Frozen PolyphaseTrilinearConv3d & PreFoldedPolyphaseNearestConv3d differentiate w.r.t. x."""
    from lossless_fast_vol3d.inference import PolyphaseTrilinearConv3d, PreFoldedPolyphaseNearestConv3d

    torch.manual_seed(31)
    # 1. FP64 exact input gradient for PolyphaseTrilinearConv3d (faces + edges + corners)
    conv_tri = nn.Conv3d(3, 4, 3, padding=1, dtype=torch.double).requires_grad_(False)
    poly_tri = PolyphaseTrilinearConv3d.from_conv(conv_tri, channels_last=False)
    x_ref = torch.randn(2, 3, 4, 5, 6, dtype=torch.double, requires_grad=True)
    x_fast = x_ref.detach().clone().requires_grad_(True)
    y_ref = conv_tri(F.interpolate(x_ref, scale_factor=2.0, mode="trilinear", align_corners=False))
    y_fast = poly_tri(x_fast)
    dy = torch.randn_like(y_ref)
    (gx_ref,) = torch.autograd.grad(y_ref, x_ref, dy)
    (gx_fast,) = torch.autograd.grad(y_fast, x_fast, dy)
    torch.testing.assert_close(y_fast, y_ref, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(gx_fast, gx_ref, atol=1e-12, rtol=1e-12)

    # 2. FP64 exact input gradient for PreFoldedPolyphaseNearestConv3d
    conv_near = nn.Conv3d(3, 4, 3, padding=1, dtype=torch.double).requires_grad_(False)
    poly_near = PreFoldedPolyphaseNearestConv3d.from_conv(conv_near, channels_last=False)
    y_ref_n = conv_near(F.interpolate(x_ref, scale_factor=2.0, mode="nearest"))
    y_fast_n = poly_near(x_fast)
    (gxn_ref,) = torch.autograd.grad(y_ref_n, x_ref, dy)
    (gxn_fast,) = torch.autograd.grad(y_fast_n, x_fast, dy)
    torch.testing.assert_close(y_fast_n, y_ref_n, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(gxn_fast, gxn_ref, atol=1e-12, rtol=1e-12)

    # 3. accelerate_3d_vae converts frozen MaisiUpsample and frozen nearest upsamplers cleanly
    class MaisiUpsample(nn.Module):
        def __init__(self, ch):
            super().__init__()
            self.conv = MaisiConvolution(ch, ch)
            self.use_convtranspose = False
            self.save_mem = False

        def forward(self, x):
            return self.conv(F.interpolate(x, scale_factor=2.0, mode="trilinear", align_corners=False))

    m_ref = nn.Sequential(
        MaisiUpsample(4),
        nn.Upsample(scale_factor=2.0, mode="nearest"),
        nn.Conv3d(4, 4, 3, padding=1),
    ).requires_grad_(False)
    m_fast = deepcopy(m_ref)
    accelerate_3d_vae(m_fast, polyphase_upsample=True, zero_save_y=False, channels_last=False)
    assert m_fast._vol3d_stats["upsamplers"] == 2
    assert isinstance(m_fast[0].conv.conv.conv, PolyphaseTrilinearConv3d)
    assert isinstance(m_fast[2], PreFoldedPolyphaseNearestConv3d)
    m_fast.load_state_dict(m_ref.state_dict(), strict=True)
    m_ref.load_state_dict(m_fast.state_dict(), strict=True)

    xr = torch.randn(1, 4, 3, 4, 4, requires_grad=True)
    xf = xr.detach().clone().requires_grad_(True)
    yr, yf = m_ref(xr), m_fast(xf)
    dy2 = torch.randn_like(yr)
    torch.testing.assert_close(yf, yr, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        torch.autograd.grad(yf, xf, dy2)[0],
        torch.autograd.grad(yr, xr, dy2)[0],
        atol=1e-4,
        rtol=1e-4,
    )


def test_frozen_conv_cast_cache_hits_and_invalidates():
    """Frozen autocast weight cache reuses cast tensors and invalidates on mutation/reload."""
    from lossless_fast_vol3d.kernels import _cast_conv_params

    conv = nn.Conv3d(4, 4, 3, padding=1).requires_grad_(False)
    keys_before = set(conv.state_dict().keys())

    # Cache hit for frozen FP32 -> BF16 cast.
    w1, b1 = _cast_conv_params(conv, torch.bfloat16)
    w2, b2 = _cast_conv_params(conv, torch.bfloat16)
    assert w1.data_ptr() == w2.data_ptr() and b1.data_ptr() == b2.data_ptr()
    assert set(conv.state_dict().keys()) == keys_before

    # In-place mutation increments _version and invalidates cache immediately.
    with torch.no_grad():
        conv.weight.add_(1.0)
    w3, _ = _cast_conv_params(conv, torch.bfloat16)
    torch.testing.assert_close(w3, conv.weight.to(torch.bfloat16), atol=0, rtol=0)
    assert not torch.equal(w3, w1)

    # load_state_dict invalidates cache cleanly too.
    sd = {k: torch.zeros_like(v) for k, v in conv.state_dict().items()}
    conv.load_state_dict(sd, strict=True)
    w4, b4 = _cast_conv_params(conv, torch.bfloat16)
    assert w4.abs().max().item() == 0.0 and b4.abs().max().item() == 0.0

    # Trainable conv bypasses cache so autograd tracks gradients cleanly.
    conv.requires_grad_(True)
    w5, b5 = _cast_conv_params(conv, torch.bfloat16)
    assert w5.requires_grad and b5.requires_grad
