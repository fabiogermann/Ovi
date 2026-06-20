"""Minimal test: audio forward only"""
import gc, sys, time
import numpy as np
import torch
import safetensors
torch.cuda.current_device = lambda: 0
torch.cuda.is_available = lambda: False
sys.path.insert(0, '/workspace/Ovi')
import ovi.modules.attention as attn_mod
import ovi.modules.model as model_mod
model_mod.flash_attention = attn_mod.attention
attn_mod.flash_attention = attn_mod.attention
from ovi.modules.model import WanModel

CKPT_PATH = '/workspace/ovi-mlx/ckpts/Ovi/model.safetensors'
SEED = 0

t0 = time.time()
print("Building audio tower (meta)...", flush=True)
with torch.device('meta'):
    audio_tower = WanModel(
        model_type='t2a', in_dim=20, out_dim=20, patch_size=(1,),
        dim=3072, num_heads=24, num_layers=30, ffn_dim=14336,
        freq_dim=256, text_len=512, qk_norm=True, cross_attn_norm=True, eps=1e-6,
        temporal_rope_scaling_factor=0.19676,
    )

print("Loading audio weights...", flush=True)
aud_state = {}
with safetensors.safe_open(CKPT_PATH, framework="pt", device="cpu") as sf:
    for k in sf.keys():
        if k.startswith('audio_model.'):
            aud_state[k[12:]] = sf.get_tensor(k)
audio_tower.load_state_dict(aud_state, strict=False, assign=True)
del aud_state; gc.collect()

print("Converting to bf16...", flush=True)
audio_tower = audio_tower.to(dtype=torch.bfloat16).eval()
for p in audio_tower.parameters(): p.requires_grad_(False)

print("Setting RoPE params...", flush=True)
audio_tower.set_rope_params()

print(f"Params: {sum(p.numel() for p in audio_tower.parameters()):,}", flush=True)

# Test forward
torch.manual_seed(SEED)
audio_latent = torch.randn(1, 157, 20, dtype=torch.bfloat16)
text_ctx = torch.zeros(1, 512, 4096, dtype=torch.bfloat16)
t_val = torch.tensor([1.0], dtype=torch.float32)

print("Testing audio_tower.forward()...", flush=True)
t1 = time.time()
with torch.no_grad():
    out = audio_tower.forward(
        x=[audio_latent[0]], t=t_val, context=[text_ctx[0]],
        seq_len=157, y=None, first_frame_is_clean=False,
    )
print(f"  Output: {list(out[0].shape)} in {time.time()-t1:.1f}s", flush=True)

print(f"Total: {time.time()-t0:.1f}s", flush=True)