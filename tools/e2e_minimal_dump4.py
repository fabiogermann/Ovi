#!/usr/bin/env python3
"""Minimal e2e reference dump v4: bf16 towers, sequential loading, one at a time."""
import gc, math, os, sys, time
import numpy as np
import torch
import safetensors

torch.cuda.current_device = lambda: 0
torch.cuda.is_available = lambda: False
sys.path.insert(0, '/workspace/Ovi')

SEED = 0
CKPT_PATH = '/workspace/ovi-mlx/ckpts/Ovi/model.safetensors'
OUT_PATH = '/workspace/ovi-mlx/oracle_dumps/e2e_720x720_5s_seed0.npz'

t0 = time.time()
print(f"[e2e_v4] Starting... free mem available: {os.popen('free -h').read().split()[15:18]}", flush=True)

# Build VIDEO tower in bf16 to save memory
print(f"[e2e_v4] Building video tower (bf16)...", flush=True)
from ovi.modules.model import WanModel
video_tower = WanModel(
    model_type='t2v', in_dim=48, out_dim=48, patch_size=(1,2,2),
    dim=3072, num_heads=24, num_layers=30, ffn_dim=14336,
    freq_dim=256, text_len=512, qk_norm=True, cross_attn_norm=True, eps=1e-6,
)
video_tower = video_tower.to(dtype=torch.bfloat16)

print(f"[e2e_v4] Loading video weights (bf16)...", flush=True)
vid_state = {}
with safetensors.safe_open(CKPT_PATH, framework="pt", device="cpu") as sf:
    for k in sf.keys():
        if k.startswith('video_model.'):
            vid_state[k[12:]] = sf.get_tensor(k)
video_tower.load_state_dict(vid_state, strict=False)
video_tower.eval()
del vid_state; gc.collect()
print(f"[e2e_v4] Video tower loaded", flush=True)

# Build AUDIO tower in bf16
print(f"[e2e_v4] Building audio tower (bf16)...", flush=True)
audio_tower = WanModel(
    model_type='t2a', in_dim=20, out_dim=20, patch_size=(1,),
    dim=3072, num_heads=24, num_layers=30, ffn_dim=14336,
    freq_dim=256, text_len=512, qk_norm=True, cross_attn_norm=True, eps=1e-6,
    temporal_rope_scaling_factor=0.19676,
)
audio_tower = audio_tower.to(dtype=torch.bfloat16)

print(f"[e2e_v4] Loading audio weights (bf16)...", flush=True)
aud_state = {}
with safetensors.safe_open(CKPT_PATH, framework="pt", device="cpu") as sf:
    for k in sf.keys():
        if k.startswith('audio_model.'):
            aud_state[k[12:]] = sf.get_tensor(k)
audio_tower.load_state_dict(aud_state, strict=False)
audio_tower.eval()
del aud_state; gc.collect()
print(f"[e2e_v4] Audio tower loaded", flush=True)

# ── Inputs ────────────────────────────────────────────────────────────
torch.manual_seed(SEED)
VID_LEN, VID_H, VID_W = 31, 45, 45

video_latent = torch.randn(1, 48, VID_LEN, VID_H, VID_W, dtype=torch.bfloat16)
audio_latent = torch.randn(1, 157, 20, dtype=torch.bfloat16)
text_context = torch.zeros(1, 512, 3072, dtype=torch.bfloat16)
t_val = torch.tensor([1.0], dtype=torch.float32)
video_grid = torch.tensor([[VID_LEN, VID_H, VID_W]], dtype=torch.long)
audio_grid = torch.tensor([[157]], dtype=torch.long)

print(f"[e2e_v4] Running forward pass...", flush=True)

# ── Forward ───────────────────────────────────────────────────────────
results = {'seed': np.array(SEED, dtype=np.int64)}

with torch.no_grad():
    vid_patch = video_tower.patch_embedding(video_latent)
    aud_patch = audio_tower.patch_embedding(audio_latent)
    t_emb = video_tower.time_embedding(video_tower.time_projection(video_tower.sin_embed(t_val)))
    text_emb = video_tower.text_embedding(text_context)

    vid_hidden = vid_patch
    aud_hidden = aud_patch
    v_seq = vid_patch.shape[1]
    a_seq = aud_patch.shape[1]
    v_mask = torch.zeros(1, 1, v_seq, v_seq, dtype=torch.bfloat16)
    a_mask = torch.zeros(1, 1, a_seq, a_seq, dtype=torch.bfloat16)

    for i in range(30):
        vid_hidden = video_tower.blocks[i](vid_hidden, t_emb, text_emb, v_seq, video_grid, v_mask)
        aud_hidden = audio_tower.blocks[i](aud_hidden, t_emb, text_emb, a_seq, audio_grid, a_mask)

    # Head
    vid_head = video_tower.head(vid_hidden, t_emb[:, :1, :].expand(-1, vid_hidden.shape[1], -1))
    aud_head = audio_tower.head(aud_hidden, t_emb[:, :1, :].expand(-1, aud_hidden.shape[1], -1))

    # Unpatchify
    from ovi.modules.model import unpatchify
    vid_unp = torch.stack(unpatchify([vid_head[0]], video_grid, 48, (1,2,2))).cpu()
    aud_unp = torch.stack(unpatchify([aud_head[0]], audio_grid, 20, (1,))).cpu()

    results['latent/video_final'] = vid_unp.numpy().astype(np.float32)
    results['latent/audio_final'] = aud_unp.numpy().astype(np.float32)
    results['latent/video_final_shape'] = np.array(vid_unp.shape)
    results['latent/audio_final_shape'] = np.array(aud_unp.shape)

results['meta/tier'] = np.array(3)
results['meta/source'] = np.bytes_("e2e_minimal_dump_v4.py / latent trajectory only")
results['meta/note'] = np.bytes_("Single bf16 forward pass, no diffusion steps, no VAE decode")

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
np.savez_compressed(OUT_PATH, **results)
mb = os.path.getsize(OUT_PATH) / 1e6
print(f"[e2e_v4] Saved {len(results)} arrays ({mb:.1f} MB) to {OUT_PATH}", flush=True)
print(f"[e2e_v4] Done in {time.time()-t0:.1f}s", flush=True)