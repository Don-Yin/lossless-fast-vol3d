<p align="center"><img src="docs/figures/logo/banner.png" alt="" width="100%"></p>

# lossless-fast-vol3d

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25865676.svg)](https://doi.org/10.5281/zenodo.25865676)

Lossless 3D volumetric VAE acceleration for PyTorch and Triton — covering **training**, **frozen inference**, and **2.5D perceptual losses** with zero checkpoint key changes:

- **3D VAE training (`accelerate_3d_vae`)**: native `NDHWC` fused `GroupNorm + SiLU` (64-bit indexing), zero-save-y activation replay across `3×3×3` convolutions (automatically skipping both replay and 3D `wgrad` when `Conv3d` weights are frozen for FiLM / GroupNorm steering / LoRA), exact `27/8` polyphase nearest-upsample convolutions, and full MONAI `AutoencoderKlMaisi` (`MaisiResBlock` + standalone `MaisiGroupNorm3D`) training support (**1.24–1.63×** faster and **-30.7% to -59.0%** VRAM vs compiled BF16 on ResVAE3D/Pinaya/AEKL; **4.36×** full-train / **5.21×** frozen-backbone steering and **-78.8%** VRAM on real MAISI `96³` A40 BF16 at FP32 grad cosine `0.9999999999`).
- **3D VAE inference (`optimize_inference`)**: pre-folded nearest and exact-boundary trilinear (`align_corners=False`, MAISI) polyphase convolutions, forward-only streaming `NDHWC` Triton `GroupNorm(+SiLU)`, and `CUDAGraphRunner` (**1.21–1.38×** faster than compiled BF16 and **-38.6% to -54.7%** VRAM with zero compile warm-up; MAISI `160×224×160` at **5.17 scans/s** on A100, **16.15×** vs FP32).
- **2.5D perceptual loss (`optimize_perceptual_loss`)**: GPU-side `randperm`, 20% direct slice gather, 3-axis batching, and a single-pass fused `NHWC` Triton LPIPS L2-norm + calibration kernel (**2.70×** faster and **-51.7%** VRAM vs stock MONAI `PerceptualLoss` at `B=6, 112³`, FP32 grad cosine `1.00000000`).

![lossless-fast-vol3d step speedup, peak VRAM reduction, 192³ L40 Pareto frontier, and held-out IXI fidelity across A100, L40S, L40, and V100 GPUs](docs/assets/vol3d-benchmark.png)

## Install

Requires Python ≥ 3.10 and PyTorch ≥ 2.1 (Triton is imported lazily on CUDA paths only; CPU installs require PyTorch alone).

```bash
pip install -e .
pytest -q
```

## Quickstart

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

# Frozen inference (Nearest + exact-boundary MAISI Trilinear + streaming GN + optional CUDA Graph)
infer_runner = optimize_inference(model, device="cuda", cuda_graph=True, example_input=x)
```

See [examples/monai_autoencoder_kl.py](examples/monai_autoencoder_kl.py) for a complete MONAI 3D `AutoencoderKL` integration.

## Multi-GPU benchmark summary

Compared against **stock BF16 NCDHW `torch.compile`** on real IXI T1 brain scans (`112³` `B = 2` across ResVAE3D Base/Wide, Pinaya 3D VAE, and MONAI 4× `AutoencoderKL`; plus Base `160³` `B = 1` on L40S/L40).

| GPU | PyTorch / Triton | `lossless-fast-vol3d` Full mode | Speedup vs stock compiled | Peak VRAM saved |
|:---|:---|:---|---:|---:|
| NVIDIA A100-SXM4 40 GB | 2.7.1 / 3.3.1 | Compiled (`fullgraph=True`) | **1.28–1.33×** | **-40.5% to -47.3%** |
| NVIDIA L40S 48 GB | 2.7.1 / 3.3.1 | Eager | **1.28–1.63×** | **-30.7% to -43.4%** |
| NVIDIA L40 48 GB | 2.1.2 / 2.1.0 | Eager | **1.24–1.58×** | **-56.4% to -59.0%** |
| NVIDIA Tesla V100 32 GB | 2.1.2 / 2.1.0 | FP16 native eager (150-step) | **1.23×** vs FP16 compile (**5.79×** vs FP32) | **-40.8%** (**-60.0%** vs FP32) |

## Multi-epoch IXI convergence (600 steps / 100 epochs, L40 48 GB)

Identically initialized `vae3d_res` (`112³`, `B = 2`, 12 train / 4 held-out IXI scans; [source JSON](docs/data/l40_600step_convergence.json)):

| Arm (600 optimizer steps) | Train wall | Median step | Peak VRAM | Val PSNR ↑ | 3D SSIM ↑ | Val L1 ↓ | Edge MAE ↓ |
|:---|---:|---:|---:|---:|---:|---:|---:|
| FP32 NCDHW eager | 372.4 s | 575.7 ms | 7,714.5 MiB | 23.118 dB | 0.7562 | 0.1922 | 0.3082 |
| Stock BF16 NCDHW `torch.compile` | 103.9 s | 114.3 ms | 5,202.5 MiB | 23.173 dB | 0.7575 | 0.1907 | 0.3077 |
| **`lossless-fast-vol3d` Full (BF16)** | **54.5 s** | **74.6 ms** | **1,943.5 MiB** | **23.159 dB** | **0.7588** | **0.1906** | **0.3070** |

| Read more | |
|---|---|
| [Architecture, contracts & prior art](docs/000-context.md) | 27/8 polyphase theorem, zero-save-y adjoint, Chan variance, PyTorch 2.7 guards, and attribution (Apex, SGLang, ESPCN/ICNR) |
| [Validation](docs/001-validation.md) | Full 4-GPU benchmark tables, 192³ VRAM frontier, V100 fidelity, and 600-step checkpoint trajectory |
| [Convergence record](docs/data/l40_600step_convergence.json) | Raw verified JSON from the 600-step (100-epoch) NVIDIA L40 48 GB run and 34/34 CUDA test pass |
| [Third-party licenses](THIRD_PARTY_LICENSES.md) | PyTorch, Triton, MONAI, and IXI Dataset (CC BY-SA 3.0) notices |
| [Citation](CITATION.cff) | Software citation metadata |

Released under the [MIT License](LICENSE).
