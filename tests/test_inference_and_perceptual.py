"""Standalone CPU and CUDA tests for 3D inference & 2.5D perceptual loss in lossless_fast_vol3d."""

from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from lossless_fast_vol3d import (
    CUDAGraphRunner,
    InferenceReport,
    PolyphaseTrilinearConv3d,
    PreFoldedPolyphaseNearestConv3d,
    TritonInferGroupNorm,
    optimize_inference,
    optimize_perceptual_loss,
    perceptual_runtime_stats,
)
from lossless_fast_vol3d.convert import _has_native_bf16
from lossless_fast_vol3d.perceptual import _gather_axis_slices


@pytest.mark.parametrize(
    "shape",
    [(1, 4, 1, 1, 1), (1, 4, 1, 3, 2), (2, 4, 3, 4, 5), (1, 4, 4, 6, 4)],
)
@pytest.mark.parametrize("groups,bias", [(1, True), (2, False)])
@pytest.mark.parametrize("layout", [torch.contiguous_format, torch.channels_last_3d])
def test_polyphase_trilinear_exact_boundaries_fp64_and_fp32(shape, groups, bias, layout):
    torch.manual_seed(0)
    conv = nn.Conv3d(4, 6, 3, padding=1, groups=groups, bias=bias, dtype=torch.double)
    layer = PolyphaseTrilinearConv3d.from_conv(conv, channels_last=(layout == torch.channels_last_3d))
    assert set(layer.state_dict().keys()) == set(conv.state_dict().keys())
    x = torch.randn(shape, dtype=torch.double).to(memory_format=layout)
    with torch.no_grad():
        expected = conv(F.interpolate(x, scale_factor=2, mode="trilinear", align_corners=False))
        actual = layer(x)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(layer(x[0]), expected[0], rtol=1e-12, atol=1e-12)

    conv32 = nn.Conv3d(4, 6, 3, padding=1, groups=groups, bias=bias)
    layer32 = PolyphaseTrilinearConv3d.from_conv(conv32, channels_last=(layout == torch.channels_last_3d))
    x32 = torch.randn(shape).to(memory_format=layout)
    with torch.no_grad():
        exp32 = conv32(F.interpolate(x32, scale_factor=2, mode="trilinear", align_corners=False))
        act32 = layer32(x32)
    torch.testing.assert_close(act32, exp32, rtol=1e-5, atol=1e-5)


def test_optimize_inference_cpu_nearest_trilinear_and_hooks():
    torch.manual_seed(1)
    model = nn.Sequential(
        nn.Conv3d(4, 6, 3, padding=1),
        nn.GroupNorm(3, 6),
        nn.SiLU(),
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.Conv3d(6, 6, 3, padding=1),
        nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False),
        nn.Conv3d(6, 4, 3, padding=1),
    ).eval()
    ref = deepcopy(model)
    fired = []
    handle = model[0].register_forward_hook(lambda _m, _i, out: (fired.append(True), out)[1])

    optimize_inference(model, device="cpu")
    report = model._vol3d_inference_report
    assert isinstance(report, InferenceReport)
    assert report.prefolded_nearest == 1
    assert report.prefolded_trilinear == 1
    assert isinstance(model[4], PreFoldedPolyphaseNearestConv3d)
    assert isinstance(model[6], PolyphaseTrilinearConv3d)
    assert set(model.state_dict().keys()) == set(ref.state_dict().keys())

    x = torch.randn(1, 4, 3, 4, 5)
    with torch.inference_mode():
        torch.testing.assert_close(model(x), ref(x), rtol=1e-5, atol=1e-5)
    assert len(fired) == 1
    handle.remove()


class _MiniScaling(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("shift", torch.tensor([-0.030, -0.088, -0.188])[None, :, None, None])
        self.register_buffer("scale", torch.tensor([0.458, 0.448, 0.450])[None, :, None, None])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.shift) / self.scale


class _MiniFeats(nn.Sequential):
    def __init__(self) -> None:
        super().__init__(
            OrderedDict(
                slice1=nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(inplace=True)),
                slice2=nn.Sequential(nn.Conv2d(8, 12, 3, stride=2, padding=1), nn.ReLU(inplace=True)),
            )
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        outs = []
        for layer in self:
            x = layer(x)
            outs.append(x)
        return tuple(outs)


class LPIPS(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scaling_layer = _MiniScaling()
        self.net = _MiniFeats()
        self.lins = nn.ModuleList(
            [
                nn.Sequential(OrderedDict(model=nn.Sequential(nn.Dropout(), nn.Conv2d(c, 1, 1, bias=False))))
                for c in (8, 12)
            ]
        )
        self.eval()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        fi, ft = self.net(self.scaling_layer(x)), self.net(self.scaling_layer(y))
        res = []
        for layer, s, r in zip(self.lins, fi, ft):
            s = s / (torch.sqrt(torch.sum(s**2, dim=1, keepdim=True)) + 1e-10)
            r = r / (torch.sqrt(torch.sum(r**2, dim=1, keepdim=True)) + 1e-10)
            res.append(layer((s - r) ** 2).mean([2, 3], keepdim=True))
        out = res[0]
        for v in res[1:]:
            out = out + v
        return out


class _Fake3DPerceptual(nn.Module):
    def __init__(self, fake_3d_ratio: float = 0.5) -> None:
        super().__init__()
        self.spatial_dims = 3
        self.is_fake_3d = True
        self.fake_3d_ratio = fake_3d_ratio
        self.channel_wise = False
        self.perceptual_function = LPIPS()

    def _axis(self, x: torch.Tensor, y: torch.Tensor, axis: int) -> torch.Tensor:
        preserved = [2, 3, 4]
        preserved.remove(axis)
        perm = (0, axis, 1, preserved[0], preserved[1])
        xs = x.float().permute(perm).contiguous().view(-1, x.shape[1], x.shape[preserved[0]], x.shape[preserved[1]])
        ys = y.float().permute(perm).contiguous().view(-1, y.shape[1], y.shape[preserved[0]], y.shape[preserved[1]])
        idx = torch.randperm(xs.shape[0])[: int(xs.shape[0] * self.fake_3d_ratio)].to(xs.device)
        return torch.mean(self.perceptual_function(xs.index_select(0, idx), ys.index_select(0, idx)))

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.mean(self._axis(x, y, 2) + self._axis(x, y, 3) + self._axis(x, y, 4))


@pytest.mark.parametrize("shape", [(2, 1, 8, 8, 8), (2, 1, 6, 8, 10)])
def test_perceptual_exact_forward_backward_and_keys(shape):
    torch.manual_seed(42)
    ref = _Fake3DPerceptual(0.5).eval()
    fast = deepcopy(ref)
    keys = list(fast.state_dict().keys())
    assert optimize_perceptual_loss(fast, channels_last=False) == 1
    assert list(fast.state_dict().keys()) == keys
    assert perceptual_runtime_stats(fast) == {"perceptual_modules": 1, "lpips_modules": 1}

    x0 = torch.randn(shape, requires_grad=True)
    x1 = x0.detach().clone().requires_grad_(True)
    tgt = torch.randn(shape)
    torch.manual_seed(99)
    ref(x0, tgt).backward()
    torch.manual_seed(99)
    fast(x1, tgt).backward()
    torch.testing.assert_close(x1.grad, x0.grad, atol=1e-5, rtol=1e-5)

    # Verify direct gather matches permute+view+index_select bitwise
    b = shape[0]
    for axis in (2, 3, 4):
        preserved = [2, 3, 4]
        preserved.remove(axis)
        perm = (0, axis, 1, preserved[0], preserved[1])
        ref_all = tgt.permute(perm).contiguous().view(-1, shape[1], shape[preserved[0]], shape[preserved[1]])
        idx = torch.randperm(b * shape[axis])[:4]
        got = _gather_axis_slices(tgt, idx // shape[axis], idx % shape[axis], axis)
        assert torch.equal(got, ref_all.index_select(0, idx))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and Triton")
def test_cuda_inference_cudagraph_and_triton_perceptual(monkeypatch):
    pytest.importorskip("triton")
    torch.backends.cudnn.allow_tf32 = False
    model = nn.Sequential(
        nn.Conv3d(1, 32, 3, padding=1),
        nn.GroupNorm(8, 32),
        nn.SiLU(),
        nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False),
        nn.Conv3d(32, 16, 3, padding=1),
        nn.GroupNorm(8, 16),
    ).cuda().eval()
    ref = deepcopy(model)
    x = torch.randn(1, 1, 8, 10, 8, device="cuda")
    with torch.inference_mode():
        y_ref = ref(x)

    runner = optimize_inference(
        model,
        device="cuda",
        cuda_graph=True,
        example_input=x.to(memory_format=torch.channels_last_3d),
        allow_tf32=False,
    )
    assert isinstance(runner, CUDAGraphRunner)
    assert any(isinstance(m, TritonInferGroupNorm) for m in model.modules())
    with torch.inference_mode():
        y_opt = runner(x.to(memory_format=torch.channels_last_3d))
    torch.testing.assert_close(y_opt.contiguous(), y_ref, atol=1e-4, rtol=1e-4)

    # Fused Triton LPIPS parity + zero CPU randperm sync on CUDA
    p_ref = _Fake3DPerceptual(0.5).cuda().eval()
    for p in p_ref.parameters():
        p.requires_grad_(False)
    p_fast = deepcopy(p_ref)
    optimize_perceptual_loss(p_fast, channels_last=True)

    orig_rp = torch.randperm

    def _checked_rp(*args, **kwargs):
        dev = kwargs.get("device")
        assert dev is not None and torch.device(dev).type == "cuda"
        return orig_rp(*args, **kwargs)

    monkeypatch.setattr(torch, "randperm", _checked_rp)
    amp_dt = torch.bfloat16 if _has_native_bf16() else torch.float16
    xp = torch.randn(2, 1, 16, 16, 16, device="cuda", requires_grad=True)
    yp = torch.randn(2, 1, 16, 16, 16, device="cuda")
    with torch.amp.autocast("cuda", dtype=amp_dt, enabled=True):
        loss = p_fast(xp, yp)
    loss.backward()
    assert torch.isfinite(loss) and xp.grad is not None and torch.isfinite(xp.grad).all()
