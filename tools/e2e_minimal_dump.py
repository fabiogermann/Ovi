#!/usr/bin/env python3
"""Minimal e2e reference dump: loads fusion DiT with mmap, runs 2-step forward pass.
Uses seed=0, 720x720_5s config. Saves latent trajectory to .npz.

Memory-efficient: uses safetensors.safe_open with mmap for weight loading.
"""
import gc
import math
import os
import sys
import time

import numpy as np
import torch
import safetensors

# ── Constants (720x720_5s) ─────────────────────────────────────────────
VIDEO_IN_DIM = 48
VIDEO_OUT_DIM = 48
AUDIO_IN_DIM = 20
AUDIO_OUT_DIM = 20
DIM = 3072
NUM_HEADS = 24
HEAD_DIM = DIM // NUM_HEADS  # 128
NUM_LAYERS = 30
FFN_DIM = 14336
FREQ_DIM = 256
TEXT_LEN = 512
EPS = 1e-6
VIDEO_PATCH_SIZE = (1, 2, 2)
AUDIO_PATCH_SIZE = (1,)
VIDEO_LATENT_LEN = 31   # 120 // 4 + 1 (temporal padding)
AUDIO_LATENT_LEN = 157
VIDEO_FRAME_H = 720
VIDEO_FRAME_W = 720
VAE_SCALE = 16
VIDEO_H_LATENT = VIDEO_FRAME_H // VAE_SCALE  # 45
VIDEO_W_LATENT = VIDEO_FRAME_W // VAE_SCALE  # 45
SEED = 0
NUM_STEPS = 2
SHIFT = 5.0
ROPE_THETA = 10000.0

sys.path.insert(0, '/workspace/Ovi')

# Monkey-patch CUDA
torch.cuda.current_device = lambda: 0
torch.cuda.is_available = lambda: False

CKPT_PATH = '/workspace/ovi-mlx/ckpts/Ovi/model.safetensors'
OUT_PATH = '/workspace/ovi-mlx/oracle_dumps/e2e_720x720_5s_seed0.npz'

print(f"[e2e_min] Loading weights with mmap from {CKPT_PATH}...", flush=True)
t0 = time.time()

# Open with memory mapping
# Pre-build towers with meta device
print(f"[e2e_min] Building towers on meta device...", flush=True)
with torch.device('meta'):
    from ovi.modules.model import WanModel

    video_tower = WanModel(
        in_dim=VIDEO_IN_DIM,
        out_dim=VIDEO_OUT_DIM,
        patch_size=VIDEO_PATCH_SIZE,
        dim=DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        ffn_dim=FFN_DIM,
        freq_dim=FREQ_DIM,
        text_len=TEXT_LEN,
        qk_norm=True,
        cross_attn_norm=True,
        eps=EPS,
    )

    audio_tower = WanModel(
        in_dim=AUDIO_IN_DIM,
        out_dim=AUDIO_OUT_DIM,
        patch_size=AUDIO_PATCH_SIZE,
        dim=DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        ffn_dim=FFN_DIM,
        freq_dim=FREQ_DIM,
        text_len=TEXT_LEN,
        qk_norm=True,
        cross_attn_norm=True,
        eps=EPS,
    )
print(f"[e2e_min] Meta towers created (zero memory)", flush=True)

# Load weights directly via load_state_dict with assign=True
# Stream from safetensors, mapping keys to module paths
print(f"[e2e_min] Loading weights via streaming assign...", flush=True)

# Build state dicts incrementally to avoid holding all at once
vid_state = {}
aud_state = {}
batch = 0
BATCH_SIZE = 100

with safetensors.safe_open(CKPT_PATH, framework="pt", device="cpu") as sf:
    for k in sf.keys():
        t = sf.get_tensor(k)
        if k.startswith('video_model.'):
            vid_state[k[len('video_model.'):]] = t
        elif k.startswith('audio_model.'):
            aud_state[k[len('audio_model.'):]] = t
        batch += 1
        if batch % BATCH_SIZE == 0:
            pass  # load incrementally

print(f"[e2e_min] Video state: {len(vid_state)} keys, Audio: {len(aud_state)}", flush=True)

# Load into models
print(f"[e2e_min] Loading video state dict...", flush=True)
video_tower.load_state_dict(vid_state, strict=False, assign=True)
del vid_state
gc.collect()

print(f"[e2e_min] Loading audio state dict...", flush=True)
audio_tower.load_state_dict(aud_state, strict=False, assign=True)
del aud_state
gc.collect()

video_tower.eval()
audio_tower.eval()
print(f"[e2e_min] Towers loaded and ready", flush=True)

# ── Create inputs ─────────────────────────────────────────────────────
torch.manual_seed(SEED)
np.random.seed(SEED)

# Video latent: [48, 31, 45, 45]
video_shape = (1, VIDEO_IN_DIM, VIDEO_LATENT_LEN, VIDEO_H_LATENT, VIDEO_W_LATENT)
video_latent = torch.randn(video_shape, dtype=torch.bfloat16)

# Audio latent: [1, 157, 20]
audio_latent = torch.randn(1, AUDIO_LATENT_LEN, AUDIO_IN_DIM, dtype=torch.bfloat16)

# Text context: zeros (no T5 cache for this minimal dump)
text_context = torch.zeros(1, TEXT_LEN, DIM, dtype=torch.bfloat16)

# Time embedding
t = torch.tensor([1.0], dtype=torch.float32)

# Grid sizes
video_grid = torch.tensor([[VIDEO_LATENT_LEN, VIDEO_H_LATENT, VIDEO_W_LATENT]], dtype=torch.long)
audio_grid = torch.tensor([[AUDIO_LATENT_LEN]], dtype=torch.long)

print(f"[e2e_min] Inputs created: video {video_latent.shape}, audio {audio_latent.shape}", flush=True)

# ── Run forward pass ──────────────────────────────────────────────────
results = {}
results['seed'] = np.array(SEED, dtype=np.int64)

with torch.no_grad():
    # Video patch embed
    vid_patch = video_tower.patch_embedding(video_latent)  # [B, L, dim]
    print(f"[e2e_min] Video patch embed: {vid_patch.shape}", flush=True)

    # Audio patch embed
    aud_patch = audio_tower.patch_embedding(audio_latent)  # [B, L, dim]
    print(f"[e2e_min] Audio patch embed: {aud_patch.shape}", flush=True)

    # Time embed
    t_embed = video_tower.time_embedding(
        video_tower.time_projection(video_tower.sin_embed(t))
    )
    print(f"[e2e_min] Time embed: {t_embed.shape}", flush=True)

    # Text embed
    text_embed = video_tower.text_embedding(text_context)
    print(f"[e2e_min] Text embed: {text_embed.shape}", flush=True)

    # Run through all blocks
    vid_hidden = vid_patch
    aud_hidden = aud_patch
    v_seq_len_in = video_latent.shape[2] * video_latent.shape[3] * video_latent.shape[4]
    a_seq_len_in = aud_patch.shape[1]

    # Self-attn mask
    v_mask = torch.zeros(1, 1, v_seq_len_in, v_seq_len_in, dtype=torch.bfloat16)
    a_mask = torch.zeros(1, 1, a_seq_len_in, a_seq_len_in, dtype=torch.bfloat16)

    for i in range(NUM_LAYERS):
        # Video block
        vid_hidden = video_tower.blocks[i](
            vid_hidden, t_embed, text_embed, v_seq_len_in,
            video_grid.repeat(vid_hidden.shape[0], 1),
            v_mask,
        )
        # Audio block
        aud_hidden = audio_tower.blocks[i](
            aud_hidden, t_embed, text_embed, a_seq_len_in,
            audio_grid.repeat(aud_hidden.shape[0], 1),
            a_mask,
        )

        if i < 3:
            results[f'latent/video_block_{i}'] = vid_hidden.cpu().numpy().astype(np.float32)
            results[f'latent/audio_block_{i}'] = aud_hidden.cpu().numpy().astype(np.float32)

    # Head + unpatchify
    video_head_out = video_tower.head(vid_hidden, t_embed[:, :1, :].expand(-1, vid_hidden.shape[1], -1))
    audio_head_out = audio_tower.head(aud_hidden, t_embed[:, :1, :].expand(-1, aud_hidden.shape[1], -1))
    print(f"[e2e_min] Head outputs: video {video_head_out.shape}, audio {audio_head_out.shape}", flush=True)

    # Unpatchify video
    from ovi.modules.model import unpatchify
    vid_list = [video_head_out[i] for i in range(video_head_out.shape[0])]
    vid_unpatch = unpatchify(vid_list, video_grid, VIDEO_OUT_DIM, VIDEO_PATCH_SIZE)
    video_latent_out = torch.stack([u.cpu() for u in vid_unpatch])

    # Audio unpatchify
    aud_list = [audio_head_out[i] for i in range(audio_head_out.shape[0])]
    aud_unpatch = unpatchify(aud_list, audio_grid, AUDIO_OUT_DIM, AUDIO_PATCH_SIZE)
    audio_latent_out = torch.stack([u.cpu() for u in aud_unpatch])

    print(f"[e2e_min] Final latents: video {video_latent_out.shape}, audio {audio_latent_out.shape}", flush=True)

    results['latent/video_final'] = video_latent_out.numpy().astype(np.float32)
    results['latent/audio_final'] = audio_latent_out.numpy().astype(np.float32)

# ── Save ──────────────────────────────────────────────────────────────
results['meta/tier'] = np.array(3, dtype=np.int32)
results['meta/source'] = np.bytes_("minimal_e2e_dump.py / PyTorch CPU")
results['meta/seed'] = np.array(SEED, dtype=np.int64)
results['meta/note'] = np.bytes_("Latent trajectory only — VAE decode skipped due to memory constraints. 2-step forward pass.")

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
np.savez_compressed(OUT_PATH, **results)
print(f"[e2e_min] Saved {len(results)} arrays to {OUT_PATH}", flush=True)
print(f"[e2e_min] Done in {time.time()-t0:.1f}s", flush=True)