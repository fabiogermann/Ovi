#!/usr/bin/env python3
"""End-to-end PT reference dump for 720x720_5s, seed=0 — memory-optimized.

Uses meta-device construction (zero memory allocation) + sequential state dict loading.
WanModel.forward() high-level API. bf16 throughout.
"""
import gc, os, sys, time
import numpy as np
import torch
import safetensors

# Constants (720x720_5s)
VIDEO_IN_DIM, VIDEO_OUT_DIM = 48, 48
AUDIO_IN_DIM, AUDIO_OUT_DIM = 20, 20
DIM, NUM_HEADS = 3072, 24
NUM_LAYERS, FFN_DIM, FREQ_DIM = 30, 14336, 256
TEXT_LEN, EPS = 512, 1e-6
VIDEO_PATCH_SIZE, AUDIO_PATCH_SIZE = (1, 2, 2), (1,)
VIDEO_LATENT_LEN, AUDIO_LATENT_LEN = 31, 157
VIDEO_FRAME_H, VIDEO_FRAME_W = 720, 720
VAE_SCALE = 16
VIDEO_H_LATENT = 45; VIDEO_W_LATENT = 45
SEED = 0

CKPT_DIR = "/workspace/ovi-mlx/ckpts"
CKPT_PATH = f"{CKPT_DIR}/Ovi/model.safetensors"
OUT_PATH = "/workspace/ovi-mlx/oracle_dumps/e2e_720x720_5s_seed0.npz"

sys.path.insert(0, "/workspace/Ovi")
torch.cuda.current_device = lambda: 0
torch.cuda.is_available = lambda: False

# Monkey-patch flash_attention for CPU BEFORE importing WanModel
import ovi.modules.attention as attn_mod
import ovi.modules.model as model_mod
model_mod.flash_attention = attn_mod.attention  # redirect to CPU-compatible attention
attn_mod.flash_attention = attn_mod.attention

t0 = time.time()
print("=== E2E PT reference dump 720x720_5s seed=0 (meta-device) ===", flush=True)

from ovi.modules.model import WanModel

# ── Step 1: Build towers on meta device (zero memory) ───────────────────
print("[1/5] Building towers on meta device...", flush=True)
with torch.device('meta'):
    video_tower = WanModel(
        model_type="t2v", in_dim=VIDEO_IN_DIM, out_dim=VIDEO_OUT_DIM,
        patch_size=VIDEO_PATCH_SIZE, dim=DIM, num_heads=NUM_HEADS, num_layers=NUM_LAYERS,
        ffn_dim=FFN_DIM, freq_dim=FREQ_DIM, text_len=TEXT_LEN,
        qk_norm=True, cross_attn_norm=True, eps=EPS,
    )
    audio_tower = WanModel(
        model_type="t2a", in_dim=AUDIO_IN_DIM, out_dim=AUDIO_OUT_DIM,
        patch_size=AUDIO_PATCH_SIZE, dim=DIM, num_heads=NUM_HEADS, num_layers=NUM_LAYERS,
        ffn_dim=FFN_DIM, freq_dim=FREQ_DIM, text_len=TEXT_LEN,
        qk_norm=True, cross_attn_norm=True, eps=EPS,
        temporal_rope_scaling_factor=0.19676,
    )
print("  Meta towers created (zero memory)", flush=True)

# ── Step 2: Load video weights sequentially ─────────────────────────────
print("[2/5] Loading video weights...", flush=True)
vid_sd = {}
with safetensors.safe_open(CKPT_PATH, framework="pt", device="cpu") as sf:
    for k in sf.keys():
        if k.startswith("video_model."):
            vid_sd[k[12:]] = sf.get_tensor(k)
print(f"  Video state dict: {len(vid_sd)} keys", flush=True)

# Materialize video tower with assign=True (replaces meta tensors)
video_tower.load_state_dict(vid_sd, strict=False, assign=True)
del vid_sd; gc.collect()

# Convert to bf16, freeze, and recompute RoPE freqs (meta device has no data)
video_tower = video_tower.to(dtype=torch.bfloat16).eval()
for p in video_tower.parameters(): p.requires_grad_(False)
video_tower.set_rope_params()  # recompute freqs on real device
nvid = sum(p.numel() for p in video_tower.parameters())
print(f"  Video tower loaded: {nvid:,} params ({nvid*2/1e9:.1f} GB bf16)", flush=True)

# ── Step 3: Load audio weights sequentially ────────────────────────────
print("[3/5] Loading audio weights...", flush=True)
aud_sd = {}
with safetensors.safe_open(CKPT_PATH, framework="pt", device="cpu") as sf:
    for k in sf.keys():
        if k.startswith("audio_model."):
            aud_sd[k[12:]] = sf.get_tensor(k)
print(f"  Audio state dict: {len(aud_sd)} keys", flush=True)

audio_tower.load_state_dict(aud_sd, strict=False, assign=True)
del aud_sd; gc.collect()

audio_tower = audio_tower.to(dtype=torch.bfloat16).eval()
for p in audio_tower.parameters(): p.requires_grad_(False)
audio_tower.set_rope_params()  # recompute freqs on real device
naud = sum(p.numel() for p in audio_tower.parameters())
print(f"  Audio tower loaded: {naud:,} params ({naud*2/1e9:.1f} GB bf16)", flush=True)
print(f"  Total towers: {(nvid+naud)*2/1e9:.1f} GB bf16", flush=True)

# ── Step 4: Forward pass ────────────────────────────────────────────────
print("[4/5] Running forward passes...", flush=True)
torch.manual_seed(SEED)

video_input = torch.randn(1, VIDEO_IN_DIM, VIDEO_LATENT_LEN, VIDEO_H_LATENT, VIDEO_W_LATENT, dtype=torch.bfloat16)
audio_input = torch.randn(1, AUDIO_LATENT_LEN, AUDIO_IN_DIM, dtype=torch.bfloat16)
t_tensor = torch.tensor([1.0], dtype=torch.float32)
# text_embedding expects T5 output dim=4096, not DiT dim=3072
text_ctx = torch.zeros(1, TEXT_LEN, 4096, dtype=torch.bfloat16)

results = {"seed": np.array(SEED, dtype=np.int64)}

t_fwd = time.time()
with torch.no_grad():
    # Audio first (smaller sequence length)
    audio_out = audio_tower.forward(
        x=[audio_input[0]], t=t_tensor, context=[text_ctx[0]],
        seq_len=AUDIO_LATENT_LEN, y=None, first_frame_is_clean=False,
    )
    audio_out_cpu = audio_out[0].cpu()
    print(f"  Audio output: {list(audio_out_cpu.shape)}", flush=True)

    # Video forward
    # Video forward — actual seq after patch (1,2,2) on 31x45x45 ≈ 31*23*23
    video_seq_len = 31 * 23 * 23  # 16,399 — not 31*45*45 = 62,775
    video_out = video_tower.forward(
        x=[video_input[0]], t=t_tensor, context=[text_ctx[0]],
        seq_len=video_seq_len, y=None, first_frame_is_clean=False,
    )
    video_out_cpu = video_out[0].cpu()
    print(f"  Video output: {list(video_out_cpu.shape)}", flush=True)

results["latent/video_final"] = video_out_cpu.numpy().astype(np.float32)
results["latent/audio_final"] = audio_out_cpu.numpy().astype(np.float32)
results["latent/video_final_shape"] = np.array(list(video_out_cpu.shape), dtype=np.int32)
results["latent/audio_final_shape"] = np.array(list(audio_out_cpu.shape), dtype=np.int32)
print(f"  Forward done in {time.time()-t_fwd:.1f}s", flush=True)

# Free towers
del video_tower, audio_tower, video_input, audio_input, text_ctx, video_out, audio_out
gc.collect()

# ── Step 5: Decode through VAEs ──────────────────────────────────────────
print("[5/5] Decoding...", flush=True)

# Video VAE
try:
    from ovi.modules.vae2_2 import Wan2_2_VAE_origin as Wan2_2_VAE
    vae = Wan2_2_VAE(z_dim=48, c_dim=160, dim_mult=(1,2,4,4), temperal_downsample=(False,True,True))
    vae_sd = torch.load(f"{CKPT_DIR}/Wan2.2-TI2V-5B/Wan2.2_VAE.pth", map_location="cpu", weights_only=True)
    vae.load_state_dict(vae_sd, strict=True); vae.eval(); del vae_sd; gc.collect()

    with torch.no_grad():
        decoded = vae.decode(video_out_cpu.unsqueeze(0).to(torch.float32))
    results["e2e/video_frames"] = decoded.cpu().numpy().astype(np.float32)
    results["e2e/video_frames_shape"] = np.array(list(decoded.shape), dtype=np.int32)
    results["e2e/video_has_decoded"] = np.array(True, dtype=bool)
    print(f"  Video decoded: {list(decoded.shape)}", flush=True)
    del vae, decoded; gc.collect()
except Exception as e:
    print(f"  Video VAE failed: {e}", flush=True)
    results["e2e/video_has_decoded"] = np.array(False, dtype=bool)
    results["e2e/video_error"] = np.bytes_(str(e)[:500])

del video_out_cpu; gc.collect()

# Audio VAE + BigVGAN
try:
    sys.path.insert(0, "/workspace/Ovi/ovi/modules/mmaudio")
    from ovi.modules.mmaudio.vae import TANVAEDecoder

    audio_vae = TANVAEDecoder()
    av_sd = torch.load(f"{CKPT_DIR}/MMAudio/ext_weights/v1-16.pth", map_location="cpu", weights_only=True)
    audio_vae.load_state_dict(av_sd, strict=False); audio_vae.eval(); del av_sd; gc.collect()

    aud_lat = audio_out_cpu.unsqueeze(0).to(torch.float32)
    with torch.no_grad():
        mel = audio_vae.decode(aud_lat)
    results["e2e/audio_mel"] = mel.cpu().numpy().astype(np.float32)
    results["e2e/audio_mel_shape"] = np.array(list(mel.shape), dtype=np.int32)
    print(f"  Audio VAE: mel {list(mel.shape)}", flush=True)

    from ovi.modules.mmaudio.bigvgan import BigVGAN
    bigvgan = BigVGAN()
    bv_sd = torch.load(f"{CKPT_DIR}/MMAudio/ext_weights/best_netG.pt", map_location="cpu", weights_only=True)
    bigvgan.load_state_dict(bv_sd, strict=False); bigvgan.eval(); del bv_sd; gc.collect()

    with torch.no_grad():
        wav = bigvgan(mel)
    wav_np = np.squeeze(wav.cpu().numpy().astype(np.float32))
    results["e2e/audio_waveform"] = wav_np
    results["e2e/audio_waveform_shape"] = np.array(list(wav_np.shape), dtype=np.int32)
    results["e2e/audio_has_decoded"] = np.array(True, dtype=bool)
    print(f"  Audio decoded: waveform {list(wav_np.shape)}", flush=True)
    del audio_vae, bigvgan, mel, wav; gc.collect()
except Exception as e:
    import traceback; traceback.print_exc()
    print(f"  Audio decode failed: {e}", flush=True)
    results["e2e/audio_has_decoded"] = np.array(False, dtype=bool)
    results["e2e/audio_error"] = np.bytes_(str(e)[:500])

del audio_out_cpu; gc.collect()

# ── Save ───────────────────────────────────────────────────────────────────
results["meta/tier"] = np.array(3, dtype=np.int32)
results["meta/source"] = np.bytes_("tools/e2e_dump.py / PyTorch CPU bf16 meta-device")
results["meta/seed"] = np.array(SEED, dtype=np.int64)

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
np.savez_compressed(OUT_PATH, **results)
mb = os.path.getsize(OUT_PATH) / 1e6
print(f"Saved {len(results)} arrays ({mb:.1f} MB) to {OUT_PATH}", flush=True)
print(f"Total: {time.time()-t0:.1f}s — DONE", flush=True)