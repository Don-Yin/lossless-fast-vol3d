"""lossless_fast_vol3d: Lossless 3D VAE training, inference, and 2.5D perceptual acceleration."""

from .convert import (
    accelerate_3d_vae,
    align_singleton_grad_strides_,
    autocast_context,
    configure_cuda_backend,
    make_adamw,
    prepare_for_inference,
    step_optimizer,
)
from .inference import (
    CUDAGraphRunner,
    InferenceReport,
    PolyphaseTrilinearConv3d,
    PreFoldedPolyphaseNearestConv3d,
    TritonInferGroupNorm,
    fold_trilinear_weight,
    optimize_inference,
)
from .kernels import (
    TritonFusedGroupNormSiLU,
    ZeroSaveGNSiLUConv3d,
    fused_group_norm_silu_infer,
    triton_available,
)
from .perceptual import optimize_perceptual_loss, perceptual_runtime_stats
from .polyphase import PolyphaseNearestConv3d, fold_nearest_weight

__version__ = "0.2.2"

__all__ = [
    "__version__",
    "CUDAGraphRunner",
    "InferenceReport",
    "PolyphaseNearestConv3d",
    "PolyphaseTrilinearConv3d",
    "PreFoldedPolyphaseNearestConv3d",
    "TritonFusedGroupNormSiLU",
    "TritonInferGroupNorm",
    "ZeroSaveGNSiLUConv3d",
    "accelerate_3d_vae",
    "align_singleton_grad_strides_",
    "autocast_context",
    "configure_cuda_backend",
    "fold_nearest_weight",
    "fold_trilinear_weight",
    "fused_group_norm_silu_infer",
    "make_adamw",
    "optimize_inference",
    "optimize_perceptual_loss",
    "perceptual_runtime_stats",
    "prepare_for_inference",
    "step_optimizer",
    "triton_available",
]
