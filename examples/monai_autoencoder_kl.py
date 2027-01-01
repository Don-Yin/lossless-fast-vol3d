"""Drop-in acceleration for MONAI 3D AutoencoderKL with torch.compile(fullgraph=True)."""

import torch
from monai.networks.nets import AutoencoderKL

from lossless_fast_vol3d import (
    accelerate_3d_vae,
    configure_cuda_backend,
    make_adamw,
    prepare_for_inference,
    step_optimizer,
)

configure_cuda_backend(allow_tf32=False, cudnn_benchmark=True)

model = AutoencoderKL(
    spatial_dims=3, in_channels=1, out_channels=1,
    channels=(64, 128, 256), latent_channels=4, num_res_blocks=2,
    attention_levels=(False, False, False),
    with_encoder_nonlocal_attn=False, with_decoder_nonlocal_attn=False,
).cuda()

accelerate_3d_vae(model)  # preserves exact state_dict keys and forward hooks
optimizer = make_adamw(model.parameters(), lr=1e-4, amp=True)
compiled = torch.compile(model, fullgraph=True) if not torch.__version__.startswith("2.1.") else model

x = torch.randn(2, 1, 112, 112, 112, device="cuda").to(memory_format=torch.channels_last_3d)
with torch.amp.autocast("cuda", dtype=torch.bfloat16):
    recon, _, _ = compiled(x)
    loss = (recon - x).abs().mean()
loss.backward()
step_optimizer(optimizer, model)

# Pre-folded inference mode (zero extra state_dict keys)
prepare_for_inference(model, dtype=torch.bfloat16)
with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
    recon_eval, _, _ = model(x)
