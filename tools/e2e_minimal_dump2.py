#!/usr/bin/env python3
"""Minimal e2e reference dump: loads fusion DiT with safetensors.torch.load_model.
Uses seed=0, 720x720_5s config. Saves latent trajectory to .npz.

Memory-efficient: loads directly into model without intermediate dict.
"""
import gc, math, os, sys, time
import numpy as np
import torch
import safetensors.torch

# Monkey-patch CUDA
torch.cuda.current_device = lambda: 0
torch.cuda.is_available = lambda: False

sys.path.insert(0, '/workspace/Ovi')

# ── Constants ─────────────────────────────────────────────────────────
SEED = 0
CKPT_PATH = '/workspace/ovi-mlx/ckpts/Ovi/model.safetensors'
OUT_PATH = '/workspace/ovi-mlx/oracle_dumps/e2e_720x720_5s_seed0.npz'

print(f"[e2e_min] Starting minimal e2e dump...", flush=True)
t0 = time.time()

# Build on meta device
print(f"[e2e_min] Building towers on meta device...", flush=True)
with torch.device('meta'):
    from ovi.modules.model import WanModel
    video_tower = WanModel(48, 48, (1,2,2), 3072, 24, 30, 14336, 256, 512, True, True, 1e-6)
    audio_tower = WanModel(20, 20, (1,), 3072, 24, 30, 14336, 256, 512, True, True, 1e-6)

print(f"[e2e_min] Meta towers built. Loading weights via load_model...", flush=True)

# Load video tower weights
vid_state = {}
with safetensors.safe_open(CKPT_PATH, framework="pt", device="cpu") as sf:
    for k in sf.keys():
        if k.startswith('video_model.'):
            vid_state[k[len('video_model.'):]] = sf.get_tensor(k)
print(f"[e2e_min] Video state: {len(vid_state)} keys", flush=True)
video_tower.load_state_dict(vid_state, strict=False, assign=True)
del vid_state; gc.collect()
print(f"[e2e_min] Video tower loaded", flush=True)

# Load audio tower weights
aud_state = {}
with safetensors.safe_open(CKPT_PATH, framework="pt", device="cpu") as sf:
    for k in sf.keys():
        if k.startswith('audio_model.'):
            aud_state[k[len('audio_model.'):]] = sf.get_tensor(k)
print(f"[e2e_min] Audio state: {len(aud_state)} keys", flush=True)
audio_tower.load_state_dict(aud_state, strict=False, assign=True)
del aud_state; gc.collect()
print(f"[e2e_min] Audio tower loaded", flush=True)

video_tower.eval()
audio_tower.eval()

# ── Create inputs ─────────────────────────────────────────────────────
torch.manual_seed(SEED)
VID_LEN, VID_H, VID_W = 31, 45, 45
AUD_LEN = 157
TEXT_LEN = 512
DIM = 3072

video_latent = torch.randn(1, 48, VID_LEN, VID_H, VID_W, dtype=torch.bfloat16)
audio_latent = torch.randn(1, AUD_LEN, 20, dtype=torch.bfloat16)
text_context = torch.zeros(1, TEXT_LEN, DIM, dtype=torch.bfloat16)
t_val = torch.tensor([1.0], dtype=torch.float32)
video_grid = torch.tensor([[VID_LEN, VID_H, VID_W]], dtype=torch.long)
audio_grid = torch.tensor([[AUD_LEN]], dtype=torch.long)

print(f"[e2e_min] Inputs ready", flush=True)

# ── Forward pass ──────────────────────────────────────────────────────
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
    results['latent/video_final_shape'] = np.array(vid_unp.shape, dtype=np.int32)
    results['latent/audio_final_shape'] = np.array(aud_unp.shape, dtype=np.int32)

results['meta/tier'] = np.array(3, dtype=np.int32)
results['meta/source'] = np.bytes_("e2e_minimal_dump.py / latent trajectory only")
results['meta/seed'] = np.array(SEED, dtype=np.int64)

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
np.savez_compressed(OUT_PATH, **results)
mb = os.path.getsize(OUT_PATH) / 1e6
print(f"[e2e_min] Saved {len(results)} arrays ({mb:.1f} MB) to {OUT_PATH}", flush=True)
print(f"[e2e_min] Done in {time.time()-t0:.1f}s", flush=True)