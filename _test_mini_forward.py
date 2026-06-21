"""Minimal WanModel forward test on small scale."""
import gc, sys, time
import torch
import safetensors

torch.cuda.current_device = lambda: 0
torch.cuda.is_available = lambda: False
sys.path.insert(0, '/workspace/Ovi')

import ovi.modules.attention as attn_mod
import ovi.modules.model as model_mod
model_mod.flash_attention = attn_mod.attention
attn_mod.flash_attention = attn_mod.attention

CKPT_PATH = '/workspace/ovi-mlx/ckpts/Ovi/model.safetensors'

print("Building video tower (meta)...", flush=True)
from ovi.modules.model import WanModel

with torch.device('meta'):
    video_tower = WanModel(
        model_type='t2v',
        in_dim=48, out_dim=48, patch_size=(1, 2, 2),
        dim=3072, num_heads=24, num_layers=30, ffn_dim=14336,
        freq_dim=256, text_len=512, text_dim=4096,
        qk_norm=True, cross_attn_norm=True, eps=1e-6,
    )

print("Loading weights...", flush=True)
vid_state = {}
with safetensors.safe_open(CKPT_PATH, framework="pt", device="cpu") as sf:
    for k in sf.keys():
        if k.startswith('video_model.'):
            vid_state[k[12:]] = sf.get_tensor(k)
print(f"  {len(vid_state)} keys", flush=True)

video_tower.load_state_dict(vid_state, strict=False, assign=True)
del vid_state; gc.collect()

video_tower = video_tower.to(dtype=torch.bfloat16).eval()
for p in video_tower.parameters():
    p.requires_grad_(False)

video_tower.set_rope_params()

# Check device of key params
p0 = next(video_tower.patch_embedding.parameters())
print(f"patch_embed device: {p0.device}, dtype: {p0.dtype}", flush=True)
print(f"freqs device: {video_tower.freqs.device}", flush=True)

# Try a single forward with 1 frame, tiny
print("Running forward with 1 frame 64x64...", flush=True)
video_latent = torch.randn(48, 1, 4, 4, dtype=torch.bfloat16)
text_context = torch.zeros(512, 4096, dtype=torch.bfloat16)
t_tensor = torch.tensor([500.0], dtype=torch.float32)

t0 = time.time()
with torch.no_grad():
    out = video_tower(
        x=[video_latent],
        t=t_tensor,
        context=[text_context],
        seq_len=16,
    )
print(f"Forward done in {time.time()-t0:.1f}s", flush=True)
print(f"Output: {[list(o.shape) for o in out]}", flush=True)