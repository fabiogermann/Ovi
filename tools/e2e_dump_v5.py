#!/usr/bin/env python3
"""E2E PT reference dump v5: block-by-block forward + VAE decode.

Hybrid of e2e_minimal_dump4.py (block-by-block, fast) and e2e_dump.py (decode).
Uses fewer threads to avoid memory pressure on CPU SDPA with 16,399 tokens.
"""
import gc, os, sys, time
import numpy as np
import torch
import safetensors

# Reduce threading to avoid memory pressure on SDPA 16k²
torch.set_num_threads(4)

torch.cuda.current_device = lambda: 0
torch.cuda.is_available = lambda: False
sys.path.insert(0, '/workspace/Ovi')

# Monkey-patch flash_attention for CPU BEFORE importing WanModel
import ovi.modules.attention as attn_mod
import ovi.modules.model as model_mod
model_mod.flash_attention = attn_mod.attention
attn_mod.flash_attention = attn_mod.attention

SEED = 0
CKPT_PATH = '/workspace/ovi-mlx/ckpts/Ovi/model.safetensors'
CKPT_DIR = '/workspace/ovi-mlx/ckpts'
OUT_PATH = '/workspace/ovi-mlx/oracle_dumps/e2e_720x720_5s_seed0.npz'
VIDEO_H, VIDEO_W = 720, 720
VID_LEN = 31
AUD_LEN = 157
V_H_LAT = 45
V_W_LAT = 45

t0 = time.time()
print(f"[e2e_v5] === Starting... free: {os.popen('free -h').read().split()[15]}", flush=True)

# ── Step 1: Build towers in bf16 ───────────────────────────────────────
print("[e2e_v5] [1/5] Building video tower (bf16)...", flush=True)
from ovi.modules.model import WanModel

print("  Building on meta device...", flush=True)
with torch.device('meta'):
    video_tower = WanModel(
        model_type='t2v', in_dim=48, out_dim=48, patch_size=(1,2,2),
        dim=3072, num_heads=24, num_layers=30, ffn_dim=14336,
        freq_dim=256, text_len=512, qk_norm=True, cross_attn_norm=True, eps=1e-6,
    )

print("[e2e_v5] [1/5] Loading video weights (bf16)...", flush=True)
vid_state = {}
with safetensors.safe_open(CKPT_PATH, framework="pt", device="cpu") as sf:
    for k in sf.keys():
        if k.startswith('video_model.'):
            vid_state[k[12:]] = sf.get_tensor(k)
video_tower.load_state_dict(vid_state, strict=False, assign=True)
del vid_state; gc.collect()

video_tower = video_tower.to(dtype=torch.bfloat16).eval()
for p in video_tower.parameters(): p.requires_grad_(False)
video_tower.set_rope_params()
nvid = sum(p.numel() for p in video_tower.parameters())
print(f"  Video: {nvid:,} params ({nvid*2/1e9:.1f} GB bf16)", flush=True)

print("[e2e_v5] [2/5] Building audio tower (meta-device)...", flush=True)
with torch.device('meta'):
    audio_tower = WanModel(
        model_type='t2a', in_dim=20, out_dim=20, patch_size=(1,),
        dim=3072, num_heads=24, num_layers=30, ffn_dim=14336,
        freq_dim=256, text_len=512, qk_norm=True, cross_attn_norm=True, eps=1e-6,
        temporal_rope_scaling_factor=0.19676,
    )

print("[e2e_v5] [2/5] Loading audio weights (bf16)...", flush=True)
aud_state = {}
with safetensors.safe_open(CKPT_PATH, framework="pt", device="cpu") as sf:
    for k in sf.keys():
        if k.startswith('audio_model.'):
            aud_state[k[12:]] = sf.get_tensor(k)
audio_tower.load_state_dict(aud_state, strict=False, assign=True)
del aud_state; gc.collect()

audio_tower = audio_tower.to(dtype=torch.bfloat16).eval()
for p in audio_tower.parameters(): p.requires_grad_(False)
audio_tower.set_rope_params()
naud = sum(p.numel() for p in audio_tower.parameters())
print(f"  Audio: {naud:,} params ({naud*2/1e9:.1f} GB bf16)", flush=True)
print(f"  Total towers: {(nvid+naud)*2/1e9:.1f} GB bf16", flush=True)

# ── Step 3: Forward pass (block-by-block) ──────────────────────────────
print("[e2e_v5] [3/5] Forward pass (block-by-block)...", flush=True)
torch.manual_seed(SEED)

results = {'seed': np.array(SEED, dtype=np.int64)}

video_latent = torch.randn(1, 48, VID_LEN, V_H_LAT, V_W_LAT, dtype=torch.bfloat16)
audio_latent = torch.randn(1, AUD_LEN, 20, dtype=torch.bfloat16)
text_context = torch.zeros(1, 512, 4096, dtype=torch.bfloat16)
t_val = torch.tensor([1.0], dtype=torch.float32)
video_grid = torch.tensor([[VID_LEN, V_H_LAT, V_W_LAT]], dtype=torch.long)
audio_grid = torch.tensor([[AUD_LEN]], dtype=torch.long)

t_fwd = time.time()
with torch.no_grad():
    # Audio forward (fast — only 157 tokens)
    aud_patch = audio_tower.patch_embedding(audio_latent)
    t_emb_a = audio_tower.time_embedding(audio_tower.time_projection(audio_tower.sin_embed(t_val)))
    text_emb_a = audio_tower.text_embedding(text_context)
    aud_hidden = aud_patch
    a_seq = aud_patch.shape[1]
    a_mask = torch.zeros(1, 1, a_seq, a_seq, dtype=torch.bfloat16)

    for i in range(30):
        aud_hidden = audio_tower.blocks[i](aud_hidden, t_emb_a, text_emb_a, a_seq, audio_grid, a_mask)

    aud_head = audio_tower.head(aud_hidden, t_emb_a[:, :1, :].expand(-1, aud_hidden.shape[1], -1))
    from ovi.modules.model import unpatchify
    aud_unp = torch.stack(unpatchify([aud_head[0]], audio_grid, 20, (1,))).cpu()
    print(f"  Audio output: {list(aud_unp.shape)}", flush=True)

    # Video forward (heavy — 16,399 tokens)
    vid_patch = video_tower.patch_embedding(video_latent)
    t_emb_v = video_tower.time_embedding(video_tower.time_projection(video_tower.sin_embed(t_val)))
    text_emb_v = video_tower.text_embedding(text_context)
    vid_hidden = vid_patch
    v_seq = vid_patch.shape[1]
    v_mask = torch.zeros(1, 1, v_seq, v_seq, dtype=torch.bfloat16)

    for i in range(30):
        if i % 5 == 0:
            print(f"  Video block {i}/30...", flush=True)
        vid_hidden = video_tower.blocks[i](vid_hidden, t_emb_v, text_emb_v, v_seq, video_grid, v_mask)

    vid_head = video_tower.head(vid_hidden, t_emb_v[:, :1, :].expand(-1, vid_hidden.shape[1], -1))
    vid_unp = torch.stack(unpatchify([vid_head[0]], video_grid, 48, (1,2,2))).cpu()
    print(f"  Video output: {list(vid_unp.shape)}", flush=True)

results['latent/video_final'] = vid_unp.numpy().astype(np.float32)
results['latent/audio_final'] = aud_unp.numpy().astype(np.float32)
results['latent/video_final_shape'] = np.array(vid_unp.shape)
results['latent/audio_final_shape'] = np.array(aud_unp.shape)
print(f"  Forward done in {time.time()-t_fwd:.1f}s", flush=True)

# Free towers and intermediates
del video_tower, audio_tower, video_latent, audio_latent, text_context
del vid_patch, aud_patch, vid_hidden, aud_hidden, vid_head, aud_head
del t_emb_v, t_emb_a, text_emb_v, text_emb_a
gc.collect()
free_str = os.popen('free -h').read().split()
print(f"  Memory after forward: free={free_str[15]}", flush=True)

# ── Step 4: Video VAE decode ───────────────────────────────────────────
print("[e2e_v5] [4/5] Video VAE decode...", flush=True)
try:
    vid_unp_t = vid_unp.unsqueeze(0).to(torch.float32)  # [1, 48, 31, 45, 45]
    del vid_unp; gc.collect()

    from ovi.modules.vae2_2 import Wan2_2_VAE_origin as Wan2_2_VAE
    vae = Wan2_2_VAE(z_dim=48, c_dim=160, dim_mult=(1,2,4,4), temperal_downsample=(False,True,True))
    vae_sd = torch.load(f"{CKPT_DIR}/Wan2.2-TI2V-5B/Wan2.2_VAE.pth", map_location="cpu", weights_only=True)
    vae.load_state_dict(vae_sd, strict=True); vae.eval(); del vae_sd; gc.collect()

    with torch.no_grad():
        decoded = vae.decode(vid_unp_t)
    results['e2e/video_frames'] = decoded.cpu().numpy().astype(np.float32)
    results['e2e/video_frames_shape'] = np.array(list(decoded.shape), dtype=np.int32)
    results['e2e/video_has_decoded'] = np.array(True, dtype=bool)
    print(f"  Video decoded: {list(decoded.shape)}", flush=True)
    del vae, decoded, vid_unp_t; gc.collect()
except Exception as e:
    import traceback; traceback.print_exc()
    print(f"  Video VAE failed: {e}", flush=True)
    results['e2e/video_has_decoded'] = np.array(False, dtype=bool)
    results['e2e/video_error'] = np.bytes_(str(e)[:500])

# ── Step 5: Audio VAE + BigVGAN decode ────────────────────────────────
print("[e2e_v5] [5/5] Audio decode...", flush=True)
try:
    aud_unp_t = aud_unp.unsqueeze(0).to(torch.float32)  # [1, 157, 20]
    del aud_unp; gc.collect()

    sys.path.insert(0, "/workspace/Ovi/ovi/modules/mmaudio")
    from ovi.modules.mmaudio.vae import TANVAEDecoder
    audio_vae = TANVAEDecoder()
    av_sd = torch.load(f"{CKPT_DIR}/MMAudio/ext_weights/v1-16.pth", map_location="cpu", weights_only=True)
    audio_vae.load_state_dict(av_sd, strict=False); audio_vae.eval(); del av_sd; gc.collect()

    with torch.no_grad():
        mel = audio_vae.decode(aud_unp_t)
    results['e2e/audio_mel'] = mel.cpu().numpy().astype(np.float32)
    results['e2e/audio_mel_shape'] = np.array(list(mel.shape), dtype=np.int32)
    print(f"  Audio VAE: mel {list(mel.shape)}", flush=True)

    from ovi.modules.mmaudio.bigvgan import BigVGAN
    bigvgan = BigVGAN()
    bv_sd = torch.load(f"{CKPT_DIR}/MMAudio/ext_weights/best_netG.pt", map_location="cpu", weights_only=True)
    bigvgan.load_state_dict(bv_sd, strict=False); bigvgan.eval(); del bv_sd; gc.collect()

    with torch.no_grad():
        wav = bigvgan(mel)
    wav_np = np.squeeze(wav.cpu().numpy().astype(np.float32))
    results['e2e/audio_waveform'] = wav_np
    results['e2e/audio_waveform_shape'] = np.array(list(wav_np.shape), dtype=np.int32)
    results['e2e/audio_has_decoded'] = np.array(True, dtype=bool)
    print(f"  Audio decoded: waveform {list(wav_np.shape)}", flush=True)
    del audio_vae, bigvgan, mel, wav, aud_unp_t; gc.collect()
except Exception as e:
    import traceback; traceback.print_exc()
    print(f"  Audio decode failed: {e}", flush=True)
    results['e2e/audio_has_decoded'] = np.array(False, dtype=bool)
    results['e2e/audio_error'] = np.bytes_(str(e)[:500])

# ── Save ───────────────────────────────────────────────────────────────
results['meta/tier'] = np.array(3, dtype=np.int32)
results['meta/source'] = np.bytes_("e2e_dump_v5.py / PyTorch CPU bf16 block-by-block")
results['meta/seed'] = np.array(SEED, dtype=np.int64)

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
np.savez_compressed(OUT_PATH, **results)
mb = os.path.getsize(OUT_PATH) / 1e6
print(f"[e2e_v5] Saved {len(results)} arrays ({mb:.1f} MB) to {OUT_PATH}", flush=True)
print(f"[e2e_v5] Total: {time.time()-t0:.1f}s — DONE", flush=True)