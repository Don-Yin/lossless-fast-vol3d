# Multi-GPU benchmarks and 600-step IXI convergence

All measurements below were collected on real T1-weighted brain MRI scans from the public [IXI Dataset](https://brain-development.org/ixi-dataset/) with fused `AdamW` (`lr = 1e-4`), `allow_tf32 = False`, CUDA-event step timing, and peak allocated GPU memory (`MiB`).

## 1. Packaged test suite verification

| Environment | Hardware | PyTorch / Triton | Result |
|---|---|---|---:|
| CPU-only (macOS) | Apple Silicon | PyTorch 2.15.0 (no Triton) | **15 passed**, 19 CUDA skipped |
| CUDA + Triton (Linux) | NVIDIA L40 48 GB | PyTorch 2.1.2+cu121 / Triton 2.1.0 | **34 / 34 passed** (0 skipped) |

Covered contracts: 0-ULP FP64 integer forward/backward parity for `PolyphaseNearestConv3d`, pre-folded inference parity and automatic cache invalidation, strict bidirectional `load_state_dict(strict=True)` round-trip for ResVAE3D and MONAI `AutoencoderKL`, FiLM pre-forward/forward/full-backward hook preservation, `use_checkpoint=True` guard, zero-copy singleton gradient stride alignment, PyTorch 2.7 Inductor precision-cache guard, lazy Triton import on CPU, CUDA zero-save-y autograd verification, and streaming zero-workspace + in-place NDHWC Triton inference in FP32 and BF16.

## 2. Four-GPU steady-state step speed and peak VRAM

Reference baseline for every row: **original BF16 NCDHW `torch.compile`** (`3` warmup steps, `7` measured steps; `Speedup = original median ms / candidate median ms`; `VRAM saved = 1 - candidate peak MiB / original peak MiB`). Cosine metrics compare the first pre-update prediction and first stem weight gradient against identically initialized eager FP32 NCDHW.

### NVIDIA A100-SXM4-40GB — PyTorch 2.7.1+cu126, Triton 3.3.1 (`torch.compile(fullgraph=True)`)

| Workload (IXI T1, `B = 2`) | original compiled (ms / MiB) | `lossless-fast-vol3d` Full compiled (ms / MiB) | Speedup | VRAM saved | Pred / Grad cos |
|:---|---:|---:|---:|---:|---:|
| `vae3d_res` (`112³`) | 89.0 ms / 3,443 MiB | 67.8 ms / 1,816 MiB | **1.31×** | **-47.3%** | 0.99965 / 0.99996 |
| `vae3d_wide` (`112³`) | 198.6 ms / 7,008 MiB | 149.2 ms / 3,772 MiB | **1.33×** | **-46.2%** | 0.99969 / 0.99996 |
| Pinaya 3D VAE (`112³`) | 322.2 ms / 10,834 MiB | 252.2 ms / 6,451 MiB | **1.28×** | **-40.5%** | 0.99996 / 0.99999 |
| MONAI 4× `AutoencoderKL` (`112³`) | 350.0 ms / 11,345 MiB | 271.0 ms / 6,749 MiB | **1.29×** | **-40.5%** | 0.99981 / 0.99995 |

Eager `lossless-fast-vol3d` Full on A100-PCIe-40GB (PyTorch 2.7.1, no compile): `1.06–1.28×` speedup and `-30.7% to -43.4%` VRAM across the same 4 workloads plus `vae3d_res` at `160³` (`B = 1`: `112.9 ms` vs `144.8 ms`, `1.28×`, `-43.4%` VRAM). Per workload: see [Full mode and `zero_save_y=False`](#full-mode-and-zero_save_yfalse).

### NVIDIA L40S 48 GB — PyTorch 2.7.1+cu126, Triton 3.3.1 (eager `lossless-fast-vol3d` Full vs original compiled)

| Workload (IXI T1) | original compiled (ms / MiB) | `lossless-fast-vol3d` Full (ms / MiB) | Speedup | VRAM saved | Pred / Grad cos |
|:---|---:|---:|---:|---:|---:|
| `vae3d_res` (`112³`, `B = 2`) | 94.5 ms / 3,960 MiB | 59.3 ms / 2,327 MiB | **1.59×** | **-41.2%** | 0.99965 / 0.99995 |
| `vae3d_wide` (`112³`, `B = 2`) | 231.6 ms / 7,517 MiB | 142.4 ms / 4,283 MiB | **1.63×** | **-43.0%** | 0.99969 / 0.99996 |
| Pinaya 3D VAE (`112³`, `B = 2`) | 424.1 ms / 11,348 MiB | 331.7 ms / 7,866 MiB | **1.28×** | **-30.7%** | 0.99996 / 0.99999 |
| MONAI 4× `AutoencoderKL` (`112³`, `B = 2`) | 461.2 ms / 11,855 MiB | 358.1 ms / 8,177 MiB | **1.29×** | **-31.0%** | 0.99981 / 0.99994 |
| `vae3d_res` (`160³`, `B = 1`) | 141.0 ms / 5,495 MiB | 88.3 ms / 3,108 MiB | **1.60×** | **-43.4%** | 0.99966 / 0.99995 |

### NVIDIA L40 48 GB — PyTorch 2.1.2+cu121, Triton 2.1.0 (eager `lossless-fast-vol3d` Full vs original compiled)

| Workload (IXI T1) | original compiled (ms / MiB) | `lossless-fast-vol3d` Full (ms / MiB) | Speedup | VRAM saved | Pred / Grad cos |
|:---|---:|---:|---:|---:|---:|
| `vae3d_res` (`112³`, `B = 2`) | 118.4 ms / 5,529 MiB | 75.2 ms / 2,292 MiB | **1.58×** | **-58.5%** | 0.99965 / 0.99995 |
| `vae3d_wide` (`112³`, `B = 2`) | 296.2 ms / 10,774 MiB | 198.5 ms / 4,415 MiB | **1.49×** | **-59.0%** | 0.99969 / 0.99996 |
| Pinaya 3D VAE (`112³`, `B = 2`) | 519.8 ms / 18,850 MiB | 419.8 ms / 8,134 MiB | **1.24×** | **-56.8%** | 0.99996 / 0.99999 |
| MONAI 4× `AutoencoderKL` (`112³`, `B = 2`) | 574.8 ms / 19,788 MiB | 457.4 ms / 8,631 MiB | **1.26×** | **-56.4%** | 0.99981 / 0.99995 |
| `vae3d_res` (`160³`, `B = 1`) | 168.7 ms / 8,350 MiB | 116.1 ms / 3,620 MiB | **1.45×** | **-56.6%** | 0.99966 / 0.99995 |

### Full mode and `zero_save_y=False`

`accelerate_3d_vae(model, zero_save_y=False)` keeps `y` in memory instead of replaying it, which is slightly faster but saves less memory. Each cell is speedup / peak VRAM saved against original BF16 NCDHW `torch.compile` on the same GPU, with `lossless-fast-vol3d` eager.

| Workload (IXI T1) | A100-PCIe, `y` kept | A100-PCIe, Full | L40S, `y` kept | L40S, Full | L40, `y` kept | L40, Full |
|:---|---:|---:|---:|---:|---:|---:|
| `vae3d_res` (`112³`, `B = 2`) | 1.29× / 21.4% | 1.28× / 41.3% | 1.66× / 21.2% | 1.59× / 41.2% | 1.63× / 44.4% | 1.58× / 58.5% |
| `vae3d_wide` (`112³`, `B = 2`) | 1.21× / 23.0% | 1.19× / 43.0% | 1.69× / 23.1% | 1.63× / 43.0% | 1.53× / 45.0% | 1.49× / 59.0% |
| Pinaya 3D VAE (`112³`, `B = 2`) | 1.07× / -3.1% | 1.06× / 30.7% | 1.33× / -3.1% | 1.28× / 30.7% | 1.28× / 36.5% | 1.24× / 56.8% |
| MONAI 4× `AutoencoderKL` (`112³`, `B = 2`) | 1.09× / -2.6% | 1.07× / 31.0% | 1.33× / -2.6% | 1.29× / 31.0% | 1.29× / 36.2% | 1.26× / 56.4% |
| `vae3d_res` (`160³`, `B = 1`) | 1.31× / 22.4% | 1.28× / 43.4% | 1.67× / 22.4% | 1.60× / 43.4% | 1.50× / 42.9% | 1.45× / 56.6% |

### NVIDIA L40 48 GB VRAM frontier at `192³` (`vae3d_wide`, `B = 1`, 1 mm isotropic)

| BF16 arm (PyTorch 2.1.2) | Median step | Peak allocated | Speedup vs original | VRAM saved |
|:---|---:|---:|---:|---:|
| original NCDHW `torch.compile` | 791.5 ms | 26,774 MiB | 1.00× | 0.0% |
| Native NDHWC Triton eager | 600.9 ms | 16,213 MiB | **1.32×** | **-39.4%** |
| Native + full-resolution block checkpoints | 648.0 ms | 13,537 MiB | **1.22×** | **-49.4%** |
| Native + all residual block checkpoints | 672.7 ms | 11,847 MiB | **1.18×** | **-55.8%** |

At `112³` `B = 8` on `vae3d_wide`, FP32 eager, BF16 eager, and original `channels_last_3d` all hit OOM on 48 GB while native NDHWC ran in `24,162 MiB` at **2.04×** the speed of original compiled BF16 (`41,031 MiB`).

### NVIDIA Tesla V100-SXM2-32GB — PyTorch 2.1.2+cu121, Triton 2.1.0 (FP16 150-step IXI fidelity)

On Volta GPUs without native BF16 tensor cores (`vae3d_res`, `112³`, `B = 2`, 12 train / 4 held-out IXI scans, `GradScaler` `init_scale = 1024`):

| Arm (150 steps, V100) | Median step | Peak VRAM | Held-out PSNR | 3D SSIM | L1 | Edge grad MAE |
|:---|---:|---:|---:|---:|---:|---:|
| FP32 NCDHW eager | 771.0 ms | 7,669 MiB | 20.839 dB | 0.6024 | 0.2541 | 0.3766 |
| original FP16 NCDHW eager | 199.5 ms | 6,417 MiB | 20.865 dB | 0.6058 | 0.2529 | 0.3758 |
| original FP16 NCDHW `torch.compile` | 163.2 ms | 5,182 MiB | timing only | timing only | timing only | timing only |
| Native NDHWC Triton FP16 | **133.2 ms** | **3,068 MiB** | **20.875 dB** | **0.6062** | **0.2527** | **0.3757** |

Against original FP16 `torch.compile`, native FP16 is **1.23×** faster with **-40.8%** peak VRAM; against FP32 eager, **5.79×** with **-60.0%**. The same 150-step protocol on an L40 (BF16) gave held-out PSNR 21.00 dB (+0.17 dB) and 3D SSIM 0.616 (+0.014) relative to FP32 eager.

## 3. Multi-epoch real IXI convergence (600 steps / 100 epochs)

To prove end-to-end convergence non-inferiority of the packaged **`lossless-fast-vol3d` Full** path (native NDHWC Triton GroupNorm+SiLU + zero-save-y replay + 27/8 polyphase upsampling), we trained identically initialized `vae3d_res` models (`initial_sha256 = d9ab477d...`, `seed = 42`, `lr = 1e-4`, L1 loss, `CosineAnnealingLR` over 600 steps, fused `AdamW` with `eps = 1e-8`, `allow_tf32 = False`, `cudnn_benchmark = True`) on 12 real IXI T1 brain scans (`112³`, `B = 2`) and evaluated on 4 held-out real IXI subjects (`IXI015`, `IXI231`, `IXI035`, `IXI012`) at steps **150**, **300**, and **600**. Raw verified record: [l40_600step_convergence.json](data/l40_600step_convergence.json).

### Training wall time, step latency, and peak VRAM (NVIDIA L40 48 GB, PyTorch 2.1.2)

| Arm (600 steps / 100 epochs) | Total train wall | Steady step median | Peak allocated VRAM | Speedup (wall / step) | VRAM saved |
|:---|---:|---:|---:|---:|---:|
| (A) FP32 NCDHW eager | 372.4 s | 575.67 ms | 7,714.5 MiB | 1.00× / 1.00× (vs FP32) | 0.0% |
| (B) original BF16 NCDHW `torch.compile` | 103.9 s | 114.27 ms | 5,202.5 MiB | 1.00× / 1.00× (vs original BF16) | 0.0% |
| (C) Packaged `lossless-fast-vol3d` Full (BF16) | **54.5 s** | **74.55 ms** | **1,943.5 MiB** | **1.90× / 1.53×** (6.83× / 7.72× vs FP32) | **-62.6%** (-74.8% vs FP32) |

### Held-out real IXI brain MRI metrics across checkpoints (mean over 4 unseen subjects)

| Step (Epoch) | Arm | PSNR (dB) ↑ | 3D SSIM ↑ | L1 ↓ | Grad MAE ↓ | Top-decile Edge MAE ↓ |
|:---|:---|---:|---:|---:|---:|---:|
| 150 (Ep 25) | (A) FP32 NCDHW eager | 21.833 | 0.6790 | 0.2263 | 0.1227 | 0.3499 |
| 150 (Ep 25) | (B) original BF16 `torch.compile` | 21.826 | 0.6731 | 0.2266 | 0.1226 | 0.3484 |
| 150 (Ep 25) | (C) `lossless-fast-vol3d` Full (BF16) | 21.567 | 0.6778 | 0.2414 | 0.1226 | **0.3480** |
| 300 (Ep 50) | (A) FP32 NCDHW eager | 22.728 | 0.7352 | 0.2034 | 0.1165 | 0.3203 |
| 300 (Ep 50) | (B) original BF16 `torch.compile` | 22.777 | 0.7373 | 0.2009 | 0.1161 | 0.3204 |
| 300 (Ep 50) | (C) `lossless-fast-vol3d` Full (BF16) | 22.495 | 0.7333 | 0.2133 | **0.1157** | 0.3221 |
| **600 (Ep 100)** | **(A) FP32 NCDHW eager** | **23.118** | **0.7562** | **0.1922** | **0.1135** | **0.3082** |
| **600 (Ep 100)** | **(B) original BF16 `torch.compile`** | **23.173** | **0.7575** | **0.1907** | **0.1133** | **0.3077** |
| **600 (Ep 100)** | **(C) `lossless-fast-vol3d` Full (BF16)** | **23.159** (+0.042 vs FP32) | **0.7588** (+0.0026 vs FP32) | **0.1906** (-0.0016 vs FP32) | **0.1131** | **0.3070** (-0.0012 vs FP32) |

Key convergence findings from [l40_600step_convergence.json](data/l40_600step_convergence.json):

- **Strict non-inferiority across all 4 unseen brains**: at epoch 100 (step 600), `lossless-fast-vol3d` Full outperformed FP32 eager on **4 / 4 held-out subjects** in both PSNR (`20.637`, `25.244`, `26.902`, `19.855` dB vs `20.579`, `25.225`, `26.850`, `19.818` dB) and 3D SSIM, achieving the highest mean 3D SSIM (`0.7588`), lowest L1 (`0.1906`), and lowest top-decile edge gradient MAE (`0.3070`) of all three arms.
- **Weight stability**: all 600 steps had finite losses and gradients (`max_parameter_grad_norm = 12.26`); final parameter cosine similarity vs FP32 eager was **0.999767** (weight norm drift `-0.00018%`), tighter than original BF16 `torch.compile` (`0.999735`, drift `-0.00078%`).
- **Pre-folded inference parity**: calling `prepare_for_inference(model)` at step 600 passed `strict=True` `load_state_dict` against original `ResVAE3D` and produced **0.000000** PSNR/SSIM difference vs unfolded evaluation (`23.159493 dB` / `0.758796`).

## 4. Lossless 3D inference (`optimize_inference`, real IXI brain MRI)

Measured across NVIDIA A100-SXM4-40GB (`PyTorch 2.7.1`, `Triton 3.3.1`), NVIDIA A40-48GB, and NVIDIA L40-48GB on `112³ B=2` (`vae3d_res`, Pinaya 3D VAE, MONAI 4× `AutoencoderKL`) and `160×224×160 B=1` MAISI `AutoencoderKlMaisi` (encode + decode):

| Workload (A100-SXM4 40 GB) | original FP32 | original BF16 compile | `optimize_inference` BF16 (CUDA Graph) | Speedup vs compile / FP32 | VRAM saved vs compile | FP32 parity (`max_abs` / PSNR) |
|:---|---:|---:|---:|---:|---:|---:|
| `vae3d_res` (`2×112³`) | 208.8 ms / 1,076 MiB | 22.0 ms / 1,240 MiB | **17.6 ms / 572 MiB** | **1.25×** / 11.9× | **-53.9%** | `2.59e-5` / 128.6 dB |
| Pinaya 3D VAE (`2×112³`) | 1,141.7 ms / 4,190 MiB | 90.2 ms / 3,158 MiB | **74.5 ms / 1,811 MiB** | **1.21×** / 15.3× | **-42.7%** | `1.80e-5` / 127.9 dB |
| MONAI 4× `AutoencoderKL` (`2×112³`) | 1,295.6 ms / 4,219 MiB | 99.7 ms / 3,185 MiB | **81.9 ms / 1,847 MiB** | **1.22×** / 15.8× | **-42.0%** | `1.37e-4` / 125.2 dB |
| MAISI `AutoencoderKlMaisi` (`1×160×224×160`) | 3,126.4 ms / 8,878 MiB | 243.5 ms / 7,115 MiB | **196.5 ms / 3,706 MiB** (`193.6 ms` compiled) | **1.24–1.26×** / 16.2× | **-47.9%** | `1.79e-5` / 127.1 dB |

On L40 48 GB (`112³ B=2`), `optimize_inference` achieves **1.24–1.38×** speedup and **-39.0% to -53.0%** peak VRAM vs original BF16 compile with zero compile warm-up. On A40 48 GB the same workloads plus MAISI reach **1.16–1.30×** and **-38.6% to -53.0%**. Across all three GPUs the range is **1.16–1.38×** and **-38.6% to -54.7%**. The compiled MAISI time of `193.6 ms` on A100 is **5.17 scans/s**, **16.15×** faster than FP32.

## 5. Fused Triton 2.5D perceptual loss (`optimize_perceptual_loss`)

Measured on real MONAI `PerceptualLoss(spatial_dims=3, network_type="squeeze", is_fake_3d=True, fake_3d_ratio=0.2)` at `B=6, 1×112³` (compatible with both `lpips 0.1.4` and MONAI-vendored `LPIPS`):

| GPU & precision | Benchmark | original MONAI | `optimize_perceptual_loss` | Speedup | Peak VRAM saved | FP32 parity |
|:---|:---|---:|---:|---:|---:|---:|
| NVIDIA A40 48 GB (`PyTorch 2.7.1`, BF16) | Isolated perceptual fwd+bwd | 95.27 ms / 3,543 MiB | **35.30 ms / 1,710 MiB** | **2.70×** | **-51.7%** | `7.45e-9` / cos `1.00000000` |
| NVIDIA A40 48 GB (`PyTorch 2.7.1`, BF16) | Coupled 3D Conv + perceptual step | 134.01 ms / 3,959 MiB | **71.95 ms / 2,105 MiB** | **1.86×** (CPU sync **6.54×**) | **-46.8%** | — |
| NVIDIA V100 32 GB (`PyTorch 2.1.2`, FP16) | Isolated perceptual fwd+bwd | 84.36 ms / 3,540 MiB | **31.51 ms / 1,741 MiB** | **2.68×** | **-50.8%** | `1.49e-8` / cos `1.00000000` |

## 6. Real `AutoencoderKlMaisi` training & frozen-backbone backward (`v0.2.0`–`v0.2.2`)

Verified on an NVIDIA A40 48 GB (`PyTorch 2.7.1+cu126`, `triton 3.3.1`, `monai 1.5.2`, `save_mem=False`, `12/12` `MaisiResBlock`s + `2` standalone `MaisiGroupNorm3D`s converted, **69/69 CUDA tests passing** in `v0.2.2`, including `torch.utils.checkpoint(..., use_reentrant=False)` and full `torch.compile` `triton_op` coverage):

| Benchmark (`NVIDIA A40`, BF16) | original MONAI eager | `lossless-fast-vol3d` eager | Speedup | Peak VRAM saved | FP32 parity (`32³` deterministic `encode`/`decode`) |
|:---|---:|---:|---:|---:|:---|
| `AutoencoderKlMaisi` `96³` `B=1` full training | 1,216.16 ms / 13,892.8 MiB | **279.11 ms / 2,950.6 MiB** | **4.36×** | **-78.8%** | recon `2.66e-5`, param grad `1.50e-7`, cos `0.9999999999` |
| `AutoencoderKlMaisi` `96³` `B=1` frozen-backbone GroupNorm steering | 1,091.85 ms / 13,456.9 MiB | **209.40 ms / 2,949.9 MiB** | **5.21×** | **-78.1%** | recon `2.66e-5`, GN grad `2.46e-8`, cos `0.9999999999` |
| `AutoencoderKlMaisi` `96³` `B=1` frozen-backbone input steering (`PolyphaseTrilinear` + persistent-CTA) | 1,118.17 ms / 10,938.1 MiB | **177.42 ms / 2,675.6 MiB** | **6.30×** | **-75.5%** | recon `3.19e-5`, input grad `1.27e-9`, cos `0.9999999999` |
| `AutoencoderKlMaisi` `160×192×160` `B=1` / `B=2` frozen-backbone input steering | OOM on 48 GB A40 | **952.56 ms / 13,327.6 MiB** (`B=1`); **1,906.53 ms / 26,355.6 MiB** (`B=2`) | Fits 48 GB (`B=2`) | **-73%** vs 80 GB A100 | 69/69 CUDA tests; cold import **0.034 s** (0 `triton`/`inductor`) |
| `AutoencoderKlMaisi` `160×192×160` `B=1` frozen-decoder `z*` (5 steps, `use_reentrant=False` ckpt baseline) | 10,590.8 ms / 14.08 GiB (ckpt) | **3,579.9 ms / 9.62 GiB** (no ckpt); 4,821.3 ms / 8.47 GiB (ckpt) | **2.96×** (2.20× ckpt) | **-31.7%** (-39.8% ckpt) | Exact SHA-256 weight lock (`Delta_theta = 0`); no-grad `optimize_inference` **3.48×** (`335.2 ms`) |
| Isolated `ZeroSaveGNSiLUConv3d` (`128ch, 64³`) frozen conv vs full grad | 8.27 ms / 394.1 MiB (full) | **5.38 ms / 341.3 MiB** (frozen) | **1.54×** fwd+bwd | **-13.4%** | 0 backward `_replay` calls (eager & `aot_eager`) |

## 7. Mechanism figure

[mechanism-flow.gif](assets/mechanism-flow.gif) shows one training step of a 457-parameter decoder block (`PolyphaseNearestConv3d` with 1 input and 8 output channels, `GroupNorm`, SiLU, `Conv3d` back to 1 channel) that learns to restore 5 mm voxels from 10 mm voxels of the public MNI152NLin2009cAsym template. The voxel brains are the real activations and gradients of one channel at step 40, cut at the midline. On this volume the folded convolution equals upsampling followed by `Conv3d` bit for bit with integer operands, and to a relative error of `3.4e-16` in FP64.

The loss curves and peak VRAM come from the 600-step IXI run in section 3, not from this small block. The record stores one mean loss per epoch, so each point is placed at the recorded first-step time plus the mean time of the other 599 steps.
