# Architecture and mathematical contracts

`lossless-fast-vol3d` (`import lossless_fast_vol3d`) accelerates 3D volumetric variational autoencoders (ResVAE3D and MONAI `AutoencoderKL` / `ResBlock` architectures) by eliminating three structural bottlenecks in original PyTorch 3D training and inference: layout thrashing between NCDHW and NDHWC, redundant activation storage across `GroupNorm + SiLU + Conv3d`, and post-upsample `3×3×3` decoder convolutions.

## Why original 3D VAEs stall on memory and bandwidth

3D convolutions achieve peak throughput on NVIDIA Tensor Cores in physical `NDHWC` (`torch.channels_last_3d`) layout. In original PyTorch:

1. `nn.GroupNorm` and `nn.SiLU` promote mixed-precision activations to FP32 and materialize contiguous `NCDHW` buffers, inserting hundreds of full-volume layout copies per step when combined with `channels_last_3d` convolutions.
2. Standard autograd saves both the `GroupNorm` input `x` and the post-activation `y = SiLU(GroupNorm(x))` for the following `Conv3d` backward pass. At full spatial resolution (`112³`–`192³`), `GroupNorm` and `SiLU` account for roughly two-thirds of saved activation bytes in eager BF16.
3. Nearest-neighbor `2×` upsampling followed by `3×3×3` `Conv3d` materializes an `8×` larger intermediate feature map, performs `3.375×` redundant multiply-adds on duplicated voxels, and emits `NCDHW` gradients in `F.interpolate(..., mode="nearest")` backward across PyTorch 2.1 and 2.7.

## The three lossless pillars

### 1. Native NDHWC Triton GroupNorm + SiLU (`lossless_fast_vol3d.kernels`)

`TritonFusedGroupNormSiLU` operates directly in physical `NDHWC` layout, keeps output activations in the input dtype (`BF16`, `FP16`, or `FP32`), and runs moment reductions in FP32 using Chan's parallel variance formula (`Chan, Golub & LeVeque, 1979`):

- **Training path**: `_moments` computes per-tile FP32 channel means and centered sum-of-squares `M2`; `_combine` merges tile statistics across spatial tiles and channels within each group using count-weighted between-tile variance (with a bounded host-assisted reduction fallback when `tiles × K > 65,536` for very large volumes such as `192³`); `_activation` applies normalization, FP32 affine parameters, and SiLU in a single pass.
- **Streaming zero-workspace inference kernel (`fused_group_norm_silu_infer`)**: under `torch.no_grad()` / `torch.inference_mode()`, autograd state and `(mean, rstd)` buffers are never saved. For spatial volumes `D·H·W ≤ 65,536` (or whenever `streaming=True` / `inplace=True` is requested), a single-launch Triton kernel runs two passes over spatial tiles using Chan's recurrence in FP32 registers with zero statistics workspace and safe in-place writeback (`inplace=True`). For larger full-resolution grids with `inplace=False`, inference automatically dispatches to the SM-parallel tiled path without autograd overhead.
- **Lazy Triton import & 64-bit indexing**: `triton` is imported only inside the cached CUDA kernel factory (CPU installs require PyTorch alone), and pointer offsets use `tl.int64` so >2 GiB FP32 3D feature maps never overflow 32-bit byte offsets on Triton 2.1.

### 2. Zero-save-y activation replay (`ZeroSaveGNSiLUConv3d`)

For every `GroupNorm → SiLU → Conv3d(3×3×3, padding=1)` pair inside a residual block, `ZeroSaveGNSiLUConv3d` saves `(x, weight, bias, mean, rstd, conv_weight)` across the convolution boundary and drops the intermediate activation `y`.

- **Mathematical contract (`zero_save_adjoint`)**: given exact saved per-group moments `(mean, rstd)` (size `N × G`, negligible memory), replaying `y = SiLU(GN(x; mean, rstd))` from `x` in backward immediately before `aten.convolution_backward` reproduces the exact adjoint of the forward composite without recomputing moments or convolutions.
- **PyTorch 2.1 vs 2.6/2.7 integration**: on PyTorch ≥ 2.6 with CUDA, the package registers `lossless_fast_vol3d::replay`, `lossless_fast_vol3d::gn_silu`, `lossless_fast_vol3d::zero_save`, and `lossless_fast_vol3d::gn_silu_backward` via `torch.library.triton_op` and `torch.library.custom_op` so `torch.compile(fullgraph=True)` traces the entire model while preventing AOTAutograd from hoarding `y` across the convolution boundary. On PyTorch 2.1, an eager `torch.autograd.Function` path executes the identical kernels.

### 3. Exact 27/8 polyphase upsampling convolution (`lossless_fast_vol3d.polyphase`)

`PolyphaseNearestConv3d` replaces `nn.Upsample(scale_factor=2, mode="nearest")` followed by a zero-padded `3×3×3` `nn.Conv3d` (unit stride and dilation) with a folded convolution on the pre-upsample `D × H × W` grid.

- **Mathematical contract (`padded_nearest_3d`)**: along each spatial axis, a 3-tap filter `(w_L, w_M, w_R)` applied to a `2×` nearest-replicated signal splits into two exact 2-tap filters on the coarse grid:
  - even output index `2i`: `(w_L, w_M + w_R)`
  - odd output index `2i + 1`: `(w_L + w_M, w_R)`
  Taking the 3D tensor product yields 8 phase-grouped `2×2×2` filters (`(8·C_out, C_in/g, 2, 2, 2)`) convolved with `padding=1` on the coarse input. Cropping the 1-voxel boundary halo and interleaving the 8 phases via an injective strided view reproduces `Conv3d(Upsample(x, 2, "nearest"))` identically in real arithmetic while reducing multiply-adds by **27/8 (3.375×)**, avoiding the `8×` upsampled buffer, and eliminating `F.interpolate` from the graph.
- **Direct-scatter backward**: `_Interleave.backward` scatters `dy` directly into a dense NDHWC gradient tensor `dz` via an injective `as_strided` view and `.copy_()`, avoiding `index_add_` and avoiding runtime `.stride()` calls so PyTorch 2.6/2.7 `torch.compile(fullgraph=True)` traces the backward pass cleanly.
- **Pre-folded inference mode**: calling `prepare_for_inference(model)` (or `layer.fold_for_inference(dtype=...)`) caches the folded `2×2×2` NDHWC weight tensor as a plain Python attribute rather than a registered buffer, eliminating per-call weight folding during inference while keeping `state_dict()` keys identical to original `nn.Conv3d`. The cache invalidates automatically on `train(True)`, `load_state_dict`, `.to(...)`, or in-place parameter modification.

### 4. Lossless 3D inference engine (`lossless_fast_vol3d.inference`)

`optimize_inference` targets frozen 3D VAE/UNet inference (ResVAE3D, Pinaya, MONAI `AutoencoderKL`, and MONAI `AutoencoderKlMaisi` at `160×224×160`) while keeping strict `state_dict` parity and registered hooks:

- **Pre-folded nearest & exact-boundary trilinear polyphase (`PreFoldedPolyphaseNearestConv3d`, `PolyphaseTrilinearConv3d`)**: pre-folds 8-phase filters once at conversion time (non-persistent buffers with automatic `load_state_dict` refresh). For `Trilinear2x(align_corners=False) + Conv3d(3×3×3, pad=1)` (used by MAISI), interior voxels evaluate in one pre-folded 8-phase `3×3×3` conv on replicate-padded low-res input, while the outer 1-voxel shell is evaluated exactly across all 6 faces, 12 edges, and 8 corners (`< 1e-12` FP64, `< 1e-5` FP32).
- **Forward-only streaming NDHWC Triton `GroupNorm` (`TritonInferGroupNorm`) & `CUDAGraphRunner`**: zero autograd/saved buffers, 64-bit `tl.int64` indexing, `lossless_fast_vol3d::infer_gn` `triton_op` for `torch.compile(fullgraph=True)`, automatic disabling of MAISI per-layer `torch.cuda.empty_cache()` stalls (`save_mem=False`), exact cuBLAS `F.linear` for `1×1×1` NDHWC shortcuts, and fixed-shape CUDA Graph capture/replay.

### 5. Fused Triton 2.5D perceptual loss (`lossless_fast_vol3d.perceptual`)

`optimize_perceptual_loss` accelerates MONAI 2.5D `PerceptualLoss` (`is_fake_3d=True`, compatible with both `lpips` and MONAI-vendored `LPIPS`) in place with zero checkpoint key changes:

- Generates `torch.randperm` directly on the input GPU (eliminating 3 blocking CPU-to-GPU `.to(device)` sync barriers per step).
- Direct-gathers only the selected `fake_3d_ratio` slices (5× less memory traffic than copying/casting 100% of both 3D volumes 3 times) and batches axes with identical 2D slice shapes into one high-occupancy LPIPS pass.
- Runs LPIPS 2D backbones in `channels_last` (`NHWC`) with `torch.no_grad()` on frozen targets and replaces the 7-pass FP32 L2-normalization + `1×1` calibration loop with a single-pass fused `NHWC` Triton forward/backward kernel (`_FusedLPIPSNormDiffFn`), saving zero FP32 feature intermediates while matching FP32 loss to `< 1e-8` and input gradient cosine to `1.00000000`.

## Runtime guards and conversion contracts (`lossless_fast_vol3d.convert`)

| Mechanism | Problem solved | Behavior |
|---|---|---|
| `configure_cuda_backend()` | PyTorch 2.7 Inductor FX/Autograd cache can silently reuse an FP16 compiled graph under BF16 autocast even after `torch._dynamo.reset()` | Sets `TORCHINDUCTOR_FX_GRAPH_CACHE=0` and `TORCHINDUCTOR_AUTOGRAD_CACHE=0` while preserving compiled Triton kernels; safely configures cuDNN/TF32 flags |
| `autocast_context()` | PyTorch 2.7 `torch.cuda.is_bf16_supported()` defaults to `including_emulation=True`, triggering slow software BF16 emulation on Volta (`sm_70`) GPUs | Checks `including_emulation=False` and `sm_80+` before enabling default BF16 autocast |
| `align_singleton_grad_strides_()` / `step_optimizer()` | cuDNN/Inductor can return contiguous gradients on singleton-channel weights (`C_in = 1`) whose singleton stride differs from the `channels_last_3d` parameter stride, breaking fused `AdamW` | Updates stride metadata in place with zero copy after verifying all non-singleton strides match identically |
| `accelerate_3d_vae()` | In-place graph rewrites often break checkpoints, FiLM hooks, gradient checkpointing, or MAISI `MaisiGroupNorm3D` loops | Reuses original `nn.Parameter` objects and `state_dict` keys (`strict=True` bidirectional round-trip); preserves pre-forward/forward/backward hooks and `RemovableHandle` dict identities; converts ResVAE3D, MONAI `AutoencoderKL`, and `AutoencoderKlMaisi` (`MaisiResBlock` + standalone `MaisiGroupNorm3D` when `save_mem=False`); skips `use_checkpoint=True`, `save_mem=True`, and `num_splits > 1`; skips backward `_replay` and 3D `wgrad` automatically whenever `Conv3d` weights are frozen (`not ctx.needs_input_grad[3]`) |

## Full example

Training with `torch.compile`, the MONAI 2.5D perceptual loss, and frozen inference with a CUDA graph. A complete MONAI `AutoencoderKL` integration is in [examples/monai_autoencoder_kl.py](../examples/monai_autoencoder_kl.py).

```python
import torch
from lossless_fast_vol3d import (
    accelerate_3d_vae,
    configure_cuda_backend,
    make_adamw,
    optimize_inference,
    optimize_perceptual_loss,
    step_optimizer,
)

configure_cuda_backend(allow_tf32=False, cudnn_benchmark=True)  # guards PyTorch 2.7 Inductor cache

model = build_your_3d_vae().cuda()
accelerate_3d_vae(model)  # in-place; keeps exact state_dict keys and forward/FiLM hooks
optimize_perceptual_loss(perceptual_loss)  # optional: 2.70x faster MONAI 2.5D PerceptualLoss
optimizer = make_adamw(model.parameters(), lr=1e-4, amp=True)
runner = torch.compile(model, fullgraph=True) if not torch.__version__.startswith("2.1.") else model

x = torch.randn(2, 1, 112, 112, 112, device="cuda").to(memory_format=torch.channels_last_3d)
with torch.amp.autocast("cuda", dtype=torch.bfloat16):
    recon = runner(x)
    loss = (recon - x).abs().mean()
loss.backward()
step_optimizer(optimizer, model)  # aligns singleton stem grad strides for fused AdamW

# Frozen inference (nearest + exact-boundary MAISI trilinear + streaming GroupNorm + optional CUDA graph)
infer_runner = optimize_inference(model, device="cuda", cuda_graph=True, example_input=x)
```

## Numerical equivalence scope

- **Exact in real arithmetic**: `padded_nearest_3d` and `zero_save_adjoint` hold algebraically over the reals (verified to **0 ULP** in FP64 on integer operands in `tests/test_lossless_fast_vol3d.py`).
- **Floating-point behavior**: folding `3×3×3` taps into `2×2×2` phase kernels and fusing `GroupNorm + SiLU` in input dtype change floating-point summation order (same-objective numerics, not bitwise identical in BF16/FP16). Cross-GPU parity and 600-step multi-epoch convergence on real brain MRI are documented in [Validation](001-validation.md).

## Prior art and attribution

Each individual algorithmic idea builds on established systems and signal-processing foundations; `lossless-fast-vol3d` unifies them into one drop-in, checkpoint-exact PyTorch 3D training and inference package:

- **Fused channels-last GroupNorm + SiLU**: NVIDIA Apex (`apex/contrib/group_norm`) introduced CUDA/C++ fused NHWC GroupNorm (+ SiLU) for 2D vision models, and diffusion inference engines (`stable-fast`, `SGLang`, `ComfyUI-KJNodes`) implement forward-only Triton GroupNorm+SiLU kernels for 2D/video VAE inference. `lossless-fast-vol3d` provides a pure-Python/Triton zero-C++-build 3D `NDHWC` training + inference implementation with 64-bit indexing, Chan parallel FP32 variance reductions, zero-save-y backward replay, and PyTorch 2.6/2.7 `triton_op` `torch.compile(fullgraph=True)` support.
- **Polyphase upsampling convolutions**: polyphase filter banks are classical multirate DSP, and sub-pixel convolution (ESPCN, Shi et al., 2016) with ICNR initialization (Aitken et al., 2017) matches nearest-neighbor resize-convolution at initialization step 0 before diverging during unconstrained training. `PolyphaseNearestConv3d` maintains step-invariant algebraic equivalence throughout every training step with zero extra `state_dict` keys, direct-scatter `fullgraph=True` backward, and auto-invalidating pre-folded inference.
- **Activation replay**: selective activation recomputation (Chen et al., 2016; PyTorch SAC) is a general memory-compute trade-off; `ZeroSaveGNSiLUConv3d` exploits saved per-group `(mean, rstd)` moments (`N × G`) to replay only the cheap elementwise `GroupNorm + SiLU` activation without ever recomputing moments or `Conv3d`.
