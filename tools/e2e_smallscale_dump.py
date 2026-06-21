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

torch.cuda.current_device = lambda: 0
torch.cuda.is_available = lambda: False

sys.path.insert(0, '/workspace/Ovi')

# Monkey-patch flash_attention for CPU (required before importing WanModel)
import ovi.modules.attention as attn_mod
import ovi.modules.model as model_mod
model_mod.flash_attention = attn_mod.attention
attn_mod.flash_attention = attn_mod.attention

CKPT_PATH = '/workspace/ovi-mlx/ckpts/Ovi/model.safetensors'
OUT_PATH = '/workspace/ovi-mlx/oracle_dumps/e2e_smallscale_seed0.npz'

FRAMES = 1; FRAME_H = 64; FRAME_W = 64
VAE_SPATIAL = 16
VID_H_LAT = FRAME_H // VAE_SPATIAL   # 4
VID_W_LAT = FRAME_W // VAE_SPATIAL   # 4
VID_SEQ = FRAMES * VID_H_LAT * VID_W_LAT  # 16 (after patch: 1*2*2=4)
AUD_LEN = 157
AUD_SEQ = AUD_LEN  # audio doesn't get spatial patched
SEED = 0; NUM_STEPS = 2; SHIFT = 5.0

def to_np(t):
    if t.dtype == torch.bfloat16:
        t = t.float()
    return t.detach().cpu().numpy()

t0 = time.time()
print(f"[e2e_small] {FRAMES}f {FRAME_H}x{FRAME_W} → latent [48,{FRAMES},{VID_H_LAT},{VID_W_LAT}]", flush=True)

# ── Step 1+2: Build + load ──
print("[e2e_small] [1/3] Building + loading towers...", flush=True)
from ovi.modules.model import WanModel

with torch.device('meta'):
    video_tower = WanModel(
        model_type='t2v',
        in_dim=48, out_dim=48, patch_size=(1, 2, 2),
        dim=3072, num_heads=24, num_layers=30, ffn_dim=14336,
        freq_dim=256, text_len=512, text_dim=4096,
        qk_norm=True, cross_attn_norm=True, eps=1e-6,
    )
    audio_tower = WanModel(
        model_type='t2a',
        in_dim=20, out_dim=20, patch_size=(1,),
        dim=3072, num_heads=24, num_layers=30, ffn_dim=14336,
        freq_dim=256, text_len=512, text_dim=4096,
        qk_norm=True, cross_attn_norm=True, eps=1e-6,
        temporal_rope_scaling_factor=0.19676,
    )

vid_state = {}; aud_state = {}
with safetensors.safe_open(CKPT_PATH, framework="pt", device="cpu") as sf:
    for k in sf.keys():
        t = sf.get_tensor(k)
        if k.startswith('video_model.'):
            vid_state[k[12:]] = t
        elif k.startswith('audio_model.'):
            aud_state[k[12:]] = t

print(f"  Keys: video={len(vid_state)}, audio={len(aud_state)}", flush=True)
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
print(f"  Loaded: vid={nvid*2/1e9:.1f}GB aud={naud*2/1e9:.1f}GB bf16", flush=True)

video_tower.set_rope_params()
audio_tower.set_rope_params()
print(f"  Ready. Free mem: {os.popen('free -h').read().split()[15]}", flush=True)

# ── Step 3: 2-step Euler sampling ──
print("[e2e_small] [2/3] 2-step Euler sampling (single forward)...", flush=True)
from diffusers import FlowMatchEulerDiscreteScheduler

scheduler_v = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=SHIFT)
scheduler_v.set_timesteps(num_inference_steps=NUM_STEPS)
scheduler_a = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=SHIFT)
scheduler_a.set_timesteps(num_inference_steps=NUM_STEPS)

torch.manual_seed(SEED); np.random.seed(SEED)

# Latents — no batch dim (forward takes list of per-sample tensors)
video_latent = torch.randn(48, FRAMES, VID_H_LAT, VID_W_LAT, dtype=torch.bfloat16)
audio_latent = torch.randn(AUD_LEN, 20, dtype=torch.bfloat16)

# Text context — forward expects list of [text_len, text_dim]
text_context = torch.zeros(512, 4096, dtype=torch.bfloat16)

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

t_fwd = time.time()
with torch.no_grad():
    for step_i, (tv, ta) in enumerate(zip(scheduler_v.timesteps, scheduler_a.timesteps)):
        t_val = float(tv)
        print(f"  Step {step_i+1}/{NUM_STEPS}: t={t_val:.1f}", flush=True)

        t_tensor = torch.tensor([t_val], dtype=torch.float32)

        # Single forward through full WanModel.forward()
        vid_out = video_tower(
            x=[video_latent],
            t=t_tensor,
            context=[text_context],
            seq_len=VID_SEQ,
        )
        aud_out = audio_tower(
            x=[audio_latent],
            t=t_tensor,
            context=[text_context],
            seq_len=AUD_SEQ,
        )

        # vid_out, aud_out are lists of [C, F, H, W] / [L, C]
        vid_unp = vid_out[0]   # [48, 1, 4, 4]  (already unpatchified by forward)
        aud_unp = aud_out[0]   # [157, 20]

        print(f"    shapes: vid {list(vid_unp.shape)}, aud {list(aud_unp.shape)}", flush=True)
        results[f'latent/step{step_i}_video'] = to_np(vid_unp)
        results[f'latent/step{step_i}_audio'] = to_np(aud_unp)

        # Scheduler step — needs batch dim
        vid_out_b = scheduler_v.step(
            vid_unp.unsqueeze(0), tv, video_latent.unsqueeze(0), return_dict=True,
        )
        aud_out_b = scheduler_a.step(
            aud_unp.unsqueeze(0), ta, audio_latent.unsqueeze(0), return_dict=True,
        )
        video_latent = vid_out_b.prev_sample[0]   # strip batch
        audio_latent = aud_out_b.prev_sample[0]

    results['latent/final_video'] = to_np(video_latent)
    results['latent/final_audio'] = to_np(audio_latent)
    results['latent/final_video_shape'] = np.array(video_latent.shape, dtype=np.int32)
    results['latent/final_audio_shape'] = np.array(audio_latent.shape, dtype=np.int32)

print(f"  Forward loop done in {time.time()-t_fwd:.1f}s", flush=True)

# ── Step 4: Save ──
print("[e2e_small] [3/3] Saving...", flush=True)
results['meta/tier'] = np.int32(3)
results['meta/source'] = np.bytes_("e2e_smallscale_dump.py / WanModel.forward() PT CPU bf16")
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