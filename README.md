<p align="center"><img src="docs/figures/logo/banner.png" alt="" width="100%"></p>

# lossless-fast-vol3d

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25865676.svg)](https://doi.org/10.5281/zenodo.25865676)

**3D VAE training 1.23–1.63× faster than `torch.compile` with 31–59% less VRAM**, from the same weights and checkpoint keys. One call converts ResVAE3D, MONAI `AutoencoderKL` and MAISI models.

[![One training step of a 3D decoder block on the MNI152 brain. Forward: the 27-tap kernel w folds into eight 8-tap kernels whose outputs interleave into x, and y = SiLU(GroupNorm(x)) is dropped after use. Backward: y is replayed from the saved x. A recorded 600-step IXI run on an L40 finishes in 55 s instead of 104 s at the same L1 loss of 0.20, with 1.9 GiB instead of 5.1 GiB peak VRAM.](docs/assets/mechanism-flow.gif)](docs/assets/mechanism-flow.png)

## Install and use

Requires Python ≥ 3.10 and PyTorch ≥ 2.1, plus Triton on CUDA.

```bash
pip install -e .
```

```python
import torch
from lossless_fast_vol3d import accelerate_3d_vae, configure_cuda_backend, make_adamw, step_optimizer

configure_cuda_backend()
model = accelerate_3d_vae(build_your_3d_vae().cuda())  # in place; state_dict keys unchanged
optimizer = make_adamw(model.parameters(), lr=1e-4, amp=True)

x = torch.randn(2, 1, 112, 112, 112, device="cuda").to(memory_format=torch.channels_last_3d)
with torch.amp.autocast("cuda", dtype=torch.bfloat16):
    loss = (model(x) - x).abs().mean()
loss.backward()
step_optimizer(optimizer, model)
```

Also included: `optimize_inference` (1.16–1.38× faster) and `optimize_perceptual_loss` (2.70× faster). See the [full example](docs/000-context.md#full-example).

## Benchmark

![Step time and peak VRAM of vol3d as a share of original torch.compile for 15 workloads on A100, L40S, L40 and V100 GPUs](docs/assets/vol3d-benchmark.png)

| GPU (IXI brains) | PyTorch | vol3d mode | vs `torch.compile` | Peak VRAM |
|:---|:---|:---|---:|---:|
| A100 40 GB | 2.7.1 | BF16 compiled (eager: 1.06–1.28×) | **1.28–1.33×** | **−40.5 to −47.3%** |
| L40S 48 GB | 2.7.1 | BF16 eager | **1.28–1.63×** | **−30.7 to −43.4%** |
| L40 48 GB | 2.1.2 | BF16 eager | **1.24–1.58×** | **−56.4 to −59.0%** |
| V100 32 GB | 2.1.2 | FP16 eager | **1.23×** | **−40.8%** |

| Read more | |
|---|---|
| [How it works](docs/000-context.md) | Fold, replay and kernels; what lossless means (exact in real arithmetic, not bitwise in BF16); prior art |
| [Validation](docs/001-validation.md) | Every benchmark row, 192³ memory, 600-step convergence, inference and MAISI results |
| [Convergence record](docs/data/l40_600step_convergence.json) | Raw JSON of the 600-step (100-epoch) L40 run |
| [Third-party licences](THIRD_PARTY_LICENSES.md) | PyTorch, Triton, MONAI, IXI and MNI152 notices |
| [Citation](CITATION.cff) | How to cite this software |

## Citation

```bibtex
@software{yin2027losslessfastvol3d,
  author    = {Yin, Don},
  title     = {{lossless-fast-vol3d}: Native NDHWC Triton GroupNorm+SiLU, zero-save-y replay, and exact 27/8 polyphase 3D VAE acceleration},
  year      = {2027},
  publisher = {Zenodo},
  version   = {0.2.1},
  doi       = {10.5281/zenodo.25865676},
  url       = {https://github.com/Don-Yin/lossless-fast-vol3d}
}
```

Released under the [MIT License](LICENSE).
