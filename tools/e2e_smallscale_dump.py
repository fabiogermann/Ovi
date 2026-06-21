#!/usr/bin/env python3
"""Small-scale e2e PT reference dump for Ovi p5-3.

1 frame 64x64 → latent 4x4 = 16 video tokens (vs 16,399 full-res).
2-step Euler sampling, single forward (no CFG).
Proves pipeline runs end-to-end off-Apple.

Output: oracle_dumps/e2e_smallscale_seed0.npz
"""
import gc, os, sys, time
import numpy as np
import torch
import safetensors

# ── Hide CUDA ──
torch.cuda.current_device = lambda: 0
torch.cuda.is_available = lambda: False

sys.path.insert(0, '/workspace/Ovi')

CKPT_PATH = '/workspace/ovi-mlx/ckpts/Ovi/model.safetensors'
OUT_PATH = '/workspace/ovi-mlx/oracle_dumps/e2e_smallscale_seed0.npz'

# ── Small-scale config ──
FRAMES = 1; FRAME_H = 64; FRAME_W = 64
VAE_SPATIAL = 16
VID_H_LAT = FRAME_H // VAE_SPATIAL   # 4
VID_W_LAT = FRAME_W // VAE_SPATIAL   # 4
VID_SEQ = FRAMES * VID_H_LAT * VID_W_LAT  # 16
AUD_LEN = 157
SEED = 0; NUM_STEPS = 2; SHIFT = 5.0

# Model arch
VIDEO_PATCH = (1, 2, 2); AUDIO_PATCH = (1,)
DIM = 3072; NUM_HEADS = 24; NUM_LAYERS = 30; FFN_DIM = 14336
FREQ_DIM = 256; TEXT_LEN = 512

def to_np(t):
    """Convert any torch tensor to float32 numpy, handling bf16."""
    if t.dtype == torch.bfloat16:
        t = t.float()
    return t.detach().cpu().numpy()

t0 = time.time()
print(f"[e2e_small] {FRAMES}frames {FRAME_H}x{FRAME_W} → latent [48,{FRAMES},{VID_H_LAT},{VID_W_LAT}] seq={VID_SEQ}", flush=True)

# ── Step 1: Build towers on meta ──
print("[e2e_small] [1/4] Building towers (meta)...", flush=True)
from ovi.modules.model import WanModel

with torch.device('meta'):
    video_tower = WanModel(
        model_type='t2v',
        in_dim=48, out_dim=48, patch_size=VIDEO_PATCH,
        dim=DIM, num_heads=NUM_HEADS, num_layers=NUM_LAYERS, ffn_dim=FFN_DIM,
        freq_dim=FREQ_DIM, text_len=TEXT_LEN,
        qk_norm=True, cross_attn_norm=True, eps=1e-6,
    )
    audio_tower = WanModel(
        model_type='t2a',
        in_dim=20, out_dim=20, patch_size=AUDIO_PATCH,
        dim=DIM, num_heads=NUM_HEADS, num_layers=NUM_LAYERS, ffn_dim=FFN_DIM,
        freq_dim=FREQ_DIM, text_len=TEXT_LEN,
        qk_norm=True, cross_attn_norm=True, eps=1e-6,
        temporal_rope_scaling_factor=0.19676,
    )

# ── Step 2: Load weights ──
print("[e2e_small] [2/4] Loading weights...", flush=True)
vid_state = {}; aud_state = {}
with safetensors.safe_open(CKPT_PATH, framework="pt", device="cpu") as sf:
    for k in sf.keys():
        t = sf.get_tensor(k)
        if k.startswith('video_model.'):
            vid_state[k[12:]] = t
        elif k.startswith('audio_model.'):
            aud_state[k[12:]] = t

print(f"  Video keys: {len(vid_state)}, Audio keys: {len(aud_state)}", flush=True)
video_tower.load_state_dict(vid_state, strict=False, assign=True)
del vid_state; gc.collect()
audio_tower.load_state_dict(aud_state, strict=False, assign=True)
del aud_state; gc.collect()

video_tower = video_tower.to(dtype=torch.bfloat16).eval()
audio_tower = audio_tower.to(dtype=torch.bfloat16).eval()
for p in list(video_tower.parameters()) + list(audio_tower.parameters()):
    p.requires_grad_(False)

nvid = sum(p.numel() for p in video_tower.parameters())
naud = sum(p.numel() for p in audio_tower.parameters())
print(f"  Loaded: video={nvid*2/1e9:.1f}GB, audio={naud*2/1e9:.1f}GB bf16", flush=True)

video_tower.set_rope_params()
audio_tower.set_rope_params()

# ── Step 3: 2-step Euler sampling ──
print("[e2e_small] [3/4] 2-step Euler sampling...", flush=True)
from diffusers import FlowMatchEulerDiscreteScheduler

scheduler_v = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=SHIFT)
scheduler_v.set_timesteps(num_inference_steps=NUM_STEPS)
scheduler_a = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=SHIFT)
scheduler_a.set_timesteps(num_inference_steps=NUM_STEPS)

torch.manual_seed(SEED); np.random.seed(SEED)

video_latent = torch.randn(1, 48, FRAMES, VID_H_LAT, VID_W_LAT, dtype=torch.bfloat16)
audio_latent = torch.randn(1, AUD_LEN, 20, dtype=torch.bfloat16)
text_context = torch.zeros(1, TEXT_LEN, 4096, dtype=torch.bfloat16)
video_grid = torch.tensor([[FRAMES, VID_H_LAT, VID_W_LAT]], dtype=torch.long)
audio_grid = torch.tensor([[AUD_LEN]], dtype=torch.long)

results = {}
results['config/seed'] = np.int64(SEED)
results['config/frames'] = np.int32(FRAMES)
results['config/frame_h'] = np.int32(FRAME_H)
results['config/frame_w'] = np.int32(FRAME_W)
results['config/vid_seq_len'] = np.int32(VID_SEQ)
results['config/aud_seq_len'] = np.int32(AUD_LEN)
results['config/num_steps'] = np.int32(NUM_STEPS)
results['config/shift'] = np.float32(SHIFT)
results['latent/initial_video'] = to_np(video_latent)
results['latent/initial_audio'] = to_np(audio_latent)

timesteps_v = scheduler_v.timesteps
timesteps_a = scheduler_a.timesteps

with torch.no_grad():
    for step_i, (tv, ta) in enumerate(zip(timesteps_v, timesteps_a)):
        t_val = float(tv)
        print(f"  Step {step_i+1}/{NUM_STEPS}: t={t_val:.4f}", flush=True)

        t_tensor = torch.tensor([t_val], dtype=torch.float32)

        # Patch embed
        vid_patch = video_tower.patch_embedding(video_latent)
        aud_patch = audio_tower.patch_embedding(audio_latent)

        # Time embed
        t_emb = video_tower.time_embedding(
            video_tower.time_projection(video_tower.sin_embed(t_tensor))
        )
        # Text embed
        text_emb = video_tower.text_embedding(text_context)

        v_seq = vid_patch.shape[1]; a_seq = aud_patch.shape[1]
        v_mask = torch.zeros(1, 1, v_seq, v_seq, dtype=torch.bfloat16)
        a_mask = torch.zeros(1, 1, a_seq, a_seq, dtype=torch.bfloat16)

        vid_hidden = vid_patch; aud_hidden = aud_patch
        for blk_i in range(NUM_LAYERS):
            vid_hidden = video_tower.blocks[blk_i](
                vid_hidden, t_emb, text_emb, v_seq,
                video_grid.repeat(vid_hidden.shape[0], 1), v_mask,
            )
            aud_hidden = audio_tower.blocks[blk_i](
                aud_hidden, t_emb, text_emb, a_seq,
                audio_grid.repeat(aud_hidden.shape[0], 1), a_mask,
            )
            if step_i == 0 and blk_i < 3:
                results[f'latent/step0_block{blk_i}_video'] = to_np(vid_hidden)
                results[f'latent/step0_block{blk_i}_audio'] = to_np(aud_hidden)

        # Head
        vid_head = video_tower.head(
            vid_hidden,
            t_emb[:, :1, :].expand(-1, vid_hidden.shape[1], -1),
        )
        aud_head = audio_tower.head(
            aud_hidden,
            t_emb[:, :1, :].expand(-1, aud_hidden.shape[1], -1),
        )

        # Unpatchify
        from ovi.modules.model import unpatchify
        vid_unp = torch.stack(unpatchify([vid_head[0]], video_grid, 48, VIDEO_PATCH))
        aud_unp = torch.stack(unpatchify([aud_head[0]], audio_grid, 20, AUDIO_PATCH))

        results[f'latent/step{step_i}_head_video'] = to_np(vid_head)
        results[f'latent/step{step_i}_unpatch_video'] = to_np(vid_unp)
        results[f'latent/step{step_i}_head_audio'] = to_np(aud_head)
        results[f'latent/step{step_i}_unpatch_audio'] = to_np(aud_unp)
        print(f"    shapes: video {list(vid_unp.shape)}, audio {list(aud_unp.shape)}", flush=True)

        # Scheduler step
        vid_out = scheduler_v.step(
            vid_unp.unsqueeze(0), tv, video_latent, return_dict=True,
        )
        video_latent = vid_out.prev_sample
        aud_out = scheduler_a.step(
            aud_unp.unsqueeze(0), ta, audio_latent, return_dict=True,
        )
        audio_latent = aud_out.prev_sample

    results['latent/final_video'] = to_np(video_latent)
    results['latent/final_audio'] = to_np(audio_latent)
    results['latent/final_video_shape'] = np.array(video_latent.shape, dtype=np.int32)
    results['latent/final_audio_shape'] = np.array(audio_latent.shape, dtype=np.int32)

# ── Step 4: Save ──
print("[e2e_small] [4/4] Saving...", flush=True)
results['meta/tier'] = np.int32(3)
results['meta/source'] = np.bytes_("e2e_smallscale_dump.py / PyTorch CPU bf16")
results['meta/note'] = np.bytes_(
    "Small-scale e2e proof: 1 frame 64x64 (vid_seq=16), 2 Euler steps, "
    "single forward (no CFG). Full 720x720_5s Tier-3 ref is Mac/Metal only."
)
results['meta/model'] = np.bytes_("Ovi 720x720_5s (chetwinlow1/Ovi)")
results['meta/timestamp'] = np.bytes_(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
np.savez_compressed(OUT_PATH, **results)
mb = os.path.getsize(OUT_PATH) / 1e6
elapsed = time.time() - t0
print(f"[e2e_small] Saved {len(results)} arrays ({mb:.1f} MB) to {OUT_PATH}", flush=True)
print(f"[e2e_small] DONE in {elapsed:.1f}s", flush=True)