# Third-party software and data

This repository distributes only the standalone `lossless-fast-vol3d` (`import lossless_fast_vol3d`) accelerator, tests, examples, and documentation. It does not bundle upstream model checkpoints, raw medical images, or third-party source trees. Its MIT license does not replace any third-party terms.

- [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE), BSD-3-Clause. Required runtime dependency.
- [OpenAI Triton](https://github.com/triton-lang/triton/blob/main/LICENSE), MIT License. Optional CUDA kernel compiler used on GPU paths.
- [MONAI](https://github.com/Project-MONAI/MONAI/blob/dev/LICENSE), Apache-2.0. Optional architecture library exercised by the `AutoencoderKL` integration example and cross-architecture validation.
- [IXI Dataset](https://brain-development.org/ixi-dataset/), Information eXtraction from Images (Imperial College London, Guy's Hospital, Hammersmith Hospital, and the Institute of Psychiatry), licensed under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). Validation metrics reported in `docs/001-validation.md` and `docs/data/` were computed from 16 publicly released T1-weighted IXI brain scans; no raw or derived scan images are redistributed in this repository.

## Architectural references

- Yuxin Wu and Kaiming He (2018). *Group Normalization*. ECCV 2018.
- Tony F. Chan, Gene H. Golub, and Randall J. LeVeque (1979). *Updating Formulae and a Pairwise Algorithm for Computing Sample Variances*. Stanford Technical Report STAN-CS-79-773.
- Walter H. L. Pinaya et al. (2022). *Brain Imaging Generation with Latent Diffusion Models*. Deep Generative Models (MICCAI Workshop), [arXiv:2209.07162](https://arxiv.org/abs/2209.07162).
