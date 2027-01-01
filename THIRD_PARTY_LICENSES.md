# Third-party software and data

This repository distributes only the standalone `lossless-fast-vol3d` (`import lossless_fast_vol3d`) accelerator, tests, examples, and documentation. It does not bundle upstream model checkpoints, raw medical images, or third-party source trees. Its MIT license does not replace any third-party terms.

- [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE), BSD-3-Clause. Required runtime dependency.
- [OpenAI Triton](https://github.com/triton-lang/triton/blob/main/LICENSE), MIT License. Optional CUDA kernel compiler used on GPU paths.
- [MONAI](https://github.com/Project-MONAI/MONAI/blob/dev/LICENSE), Apache-2.0. Optional architecture library exercised by the `AutoencoderKL` integration example and cross-architecture validation.
- [IXI Dataset](https://brain-development.org/ixi-dataset/), Information eXtraction from Images (Imperial College London, Guy's Hospital, Hammersmith Hospital, and the Institute of Psychiatry), licensed under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). Validation metrics reported in `docs/001-validation.md` and `docs/data/` were computed from 16 publicly released T1-weighted IXI brain scans; no raw or derived scan images are redistributed in this repository.
- [MNI152NLin2009cAsym template](https://www.bic.mni.mcgill.ca/ServicesAtlases/ICBM152NLin2009), obtained through [TemplateFlow](https://www.templateflow.org/). `docs/assets/mechanism-flow.gif` and `docs/assets/mechanism-flow.png` show renderings and feature maps computed from this average brain, under the following notice:

  > Copyright (C) 1993–2004 Louis Collins, McConnell Brain Imaging Centre, Montreal Neurological Institute, McGill University. Permission to use, copy, modify, and distribute this software and its documentation for any purpose and without fee is hereby granted, provided that the above copyright notice appear in all copies. The authors and McGill University make no representations about the suitability of this software for any purpose. It is provided “as is” without express or implied warranty. The authors are not responsible for any data loss, equipment damage, property loss, or injury to subjects or patients resulting from the use or misuse of this software package.

## Architectural references

- Yuxin Wu and Kaiming He (2018). *Group Normalization*. ECCV 2018.
- Tony F. Chan, Gene H. Golub, and Randall J. LeVeque (1979). *Updating Formulae and a Pairwise Algorithm for Computing Sample Variances*. Stanford Technical Report STAN-CS-79-773.
- Walter H. L. Pinaya et al. (2022). *Brain Imaging Generation with Latent Diffusion Models*. Deep Generative Models (MICCAI Workshop), [arXiv:2209.07162](https://arxiv.org/abs/2209.07162).
