#!/usr/bin/env python3
"""Tier-3 small-scale e2e parity candidate runner.

Reproduces tools/e2e_smallscale_dump.py in MLX:
  - 1 frame 64×64, latent (48, 1, 4, 4)
  - 1 Euler step, shift=5.0, video-only (audio_x=None)
  - Zero text context (zeros 512, 4096)
  - Uses oracle's stored latent/initial to avoid RNG mismatch

Output: oracle_dumps/e2e_smallscale_seed0.mlx.npz
Keys: latent/initial, latent/step0_unpatchified, latent/final
"""
import sys, time
import numpy as np

sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent.parent))

import mlx.core as mx
import mlx.nn as nn

import mlx.core as mx
import mlx.nn as nn

from mlx_ovi.dit import WanModel
from mlx_ovi.scheduler import FlowMatchEulerDiscreteScheduler

ORACLE_PATH = "oracle_dumps/e2e_smallscale_seed0.npz"
OUT_PATH    = "oracle_dumps/e2e_smallscale_seed0.mlx.npz"
DIT_PATH    = "ckpts/mlx/dit.mlx.safetensors"

# ─── Load oracle config ───────────────────────────────────────────────────────
oracle = np.load(ORACLE_PATH, allow_pickle=True)
SEED    = int(oracle["config/seed"])
SHIFT   = float(oracle["config/shift"])
NSTEPS  = int(oracle["config/num_steps"])
print(f"Oracle config: seed={SEED}, shift={SHIFT}, num_steps={NSTEPS}")
print(f"Initial latent: {oracle['latent/initial'].shape}, {oracle['latent/initial'].dtype}")

# ─── Build video tower only ───────────────────────────────────────────────────
t0 = time.time()
print("Building model...")
video_tower = WanModel(
    modality="video",
    in_dim=48,
    out_dim=48,
    patch_size=(1, 2, 2),
    dim=3072,
    num_heads=24,
    num_layers=30,
    ffn_dim=14336,
    freq_dim=256,
    text_len=512,
    qk_norm=True,
    cross_attn_norm=True,
    eps=1e-6,
)
video_tower.set_rope_params()

print(f"Loading weights from {DIT_PATH}...")
# Load only the video_model.* keys
weights_all = mx.load(DIT_PATH)
video_weights = {
    k[len("video_model."):]: v
    for k, v in weights_all.items()
    if k.startswith("video_model.")
}
print(f"  Found {len(video_weights)} video_model.* keys")
# Remap checkpoint keys to MLX model's parameter names:
# 1. ffn.N.* → ffn.layers.N.*  (nn.Sequential stores children as .layers list)
# 2. patch_embedding.{weight,bias} → patch_embedding.conv.{weight,bias}
# 3. text_embedding.0.* → text_embedding.fc1.*  /  text_embedding.2.* → fc2.*
# 4. time_embedding.0.* → time_embedding.time_mlp.layers.0.*
#    time_embedding.2.* → time_embedding.time_mlp.layers.2.*
# 5. time_projection.1.* → time_embedding.time_proj.layers.1.*
import re as _re
def _remap_key(k):
    k = _re.sub(r'\.ffn\.(\d+)\.', r'.ffn.layers.\1.', k)
    k = _re.sub(r'^patch_embedding\.(weight|bias)$', r'patch_embedding.conv.\1', k)
    k = _re.sub(r'^text_embedding\.0\.(weight|bias)$', r'text_embedding.fc1.\1', k)
    k = _re.sub(r'^text_embedding\.2\.(weight|bias)$', r'text_embedding.fc2.\1', k)
    k = _re.sub(r'^time_embedding\.0\.(weight|bias)$', r'time_embedding.time_mlp.layers.0.\1', k)
    k = _re.sub(r'^time_embedding\.2\.(weight|bias)$', r'time_embedding.time_mlp.layers.2.\1', k)
    k = _re.sub(r'^time_projection\.1\.(weight|bias)$', r'time_embedding.time_proj.layers.1.\1', k)
    return k
remapped = {_remap_key(k): v for k, v in video_weights.items()}

# Load, skipping fusion-only keys (k_fusion, v_fusion, etc.) via strict=False workaround:
# intersect with model's actual parameter keys
from mlx.utils import tree_flatten as _tf
model_keys = set(k for k, _ in _tf(video_tower.parameters()))
filtered = {k: v for k, v in remapped.items() if k in model_keys}
extra = {k for k in remapped if k not in model_keys}
print(f"  Filtered to {len(filtered)} matching keys (skipping {len(extra)} fusion/extra keys)")
video_tower.load_weights(list(filtered.items()))
mx.eval(video_tower.parameters())
print(f"  weights loaded in {time.time()-t0:.1f}s")

# ─── Prepare inputs ───────────────────────────────────────────────────────────
# Use oracle's exact initial latent to sidestep PT/MLX RNG differences
vl = mx.array(oracle["latent/initial"].astype(np.float32)).astype(mx.bfloat16)
print(f"Video latent shape: {vl.shape}")  # (48, 1, 4, 4)

# Zero text context — matches oracle's tc = zeros(512, 4096, bfloat16)
text_ctx = mx.zeros((512, 4096), dtype=mx.bfloat16)

# seq_len matches oracle: F * H_lat * W_lat = 1 * 4 * 4 = 16
# (This is the pre-patch spatial count, used as max seq len for RoPE)
# After patchify with (1,2,2): actual tokens = 1 * 2 * 2 = 4 ≤ seq_len=16 ✓
vid_seq_len = vl.shape[1] * vl.shape[2] * vl.shape[3]  # = 16, matching oracle's seq_len=16
print(f"vid_seq_len (oracle-matching): {vid_seq_len}")

# ─── Scheduler ───────────────────────────────────────────────────────────────
scheduler = FlowMatchEulerDiscreteScheduler(
    num_train_timesteps=1000,
    shift=1.0,
)
scheduler.set_timesteps(num_inference_steps=NSTEPS, shift=SHIFT)
timesteps = scheduler.timesteps.copy()
print(f"Timesteps: {timesteps}")

# ─── 1-step Euler denoising loop ──────────────────────────────────────────────
print("Running 1-step forward...")
t1 = time.time()

tv = timesteps[0]
t_val = float(tv)
t_array = mx.array([t_val], dtype=mx.float32)

# Single video-only forward (no CFG — matching oracle's single unconditional pass)
# NOTE: The oracle was generated with CPU fallback SDPA which ignores seq_lens masking.
# We disable masking here to match the oracle exactly.
# Production inference should use masking (seq_lens != None).
vid_out = video_tower.forward(
    x=[vl],
    t=t_array,
    context=[text_ctx],
    seq_len=vid_seq_len,
    first_frame_is_clean=False,
    no_seq_mask=True,  # match oracle: CPU fallback SDPA disables padding mask
)
pred_vid = vid_out[0]  # [48, 1, 4, 4]
mx.eval(pred_vid)
print(f"  forward done in {time.time()-t1:.1f}s")
print(f"  pred_vid shape: {pred_vid.shape}")

# Save step0_unpatchified
step0_np = np.array(pred_vid.astype(mx.float32))

# Scheduler step
vl_batch = mx.expand_dims(vl, 0)        # [1, 48, 1, 4, 4]
pred_batch = mx.expand_dims(pred_vid, 0) # [1, 48, 1, 4, 4]
result = scheduler.step(
    pred_batch,
    mx.array(tv, dtype=mx.float32),
    vl_batch,
    return_dict=True,
)
vl_final = result.prev_sample[0]  # [48, 1, 4, 4]
mx.eval(vl_final)
final_np = np.array(vl_final.astype(mx.float32))

# ─── Save candidate ──────────────────────────────────────────────────────────
out = {
    "latent/initial":            np.array(oracle["latent/initial"]),
    "latent/step0_unpatchified": step0_np,
    "latent/final":              final_np,
}
np.savez_compressed(OUT_PATH, **out)
print(f"Saved {OUT_PATH}")

# ─── Quick diff ──────────────────────────────────────────────────────────────
print("\n--- Quick parity check ---")
oracle_final = oracle["latent/final"]  # float32
diff = np.abs(final_np - oracle_final)
print(f"latent/final   max_abs_err={diff.max():.4e}  mean={diff.mean():.4e}")
from numpy.linalg import norm
cos = float(np.dot(final_np.ravel(), oracle_final.ravel()) /
            (norm(final_np.ravel()) * norm(oracle_final.ravel()) + 1e-12))
print(f"               cos_sim={cos:.6f}")
print(f"               shapes mlx={final_np.shape} oracle={oracle_final.shape}")

oracle_step0 = oracle["latent/step0_unpatchified"]
diff0 = np.abs(step0_np - oracle_step0)
print(f"latent/step0   max_abs_err={diff0.max():.4e}  cos_sim=", end="")
cos0 = float(np.dot(step0_np.ravel(), oracle_step0.ravel()) /
             (norm(step0_np.ravel()) * norm(oracle_step0.ravel()) + 1e-12))
print(f"{cos0:.6f}")
print(f"\nTotal wall time: {time.time()-t0:.1f}s")
