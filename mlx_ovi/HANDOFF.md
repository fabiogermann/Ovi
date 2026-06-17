# HANDOFF — Ovi → MLX port: artifacts the Mac (M1 Pro / 64 GB) needs

This document lists the **exact artifacts** that must reach the validation Mac
(Apple M1 Pro / 64 GB) for the MLX Ovi port, and how each one is transferred.

> **Transfer rule:** **Code + docs travel via git.** Large binary artifacts
> (converted weights, oracle `.npz` dumps, cached embeddings, reference clips)
> are **too large for git** and are transferred **out-of-band via `scp`/`rsync`**
> to the Mac, then referenced by local path. Never commit binaries to the repo.

Reference: `mlx_port_docs/Ovi_MLX_port_plan.md` (brief). Sections cited inline.

---

## 1. Converted MLX weights (`.safetensors`, per subsystem) — out-of-band (scp/rsync)

Produced by `tools/convert_ovi_to_mlx.py` (brief §5.2) from the PT checkpoints
downloaded via `download_weights.py --models 720x720_5s` (brief §5.1). One file
per subsystem, strict key coverage, Conv3d/Conv1d layouts permuted:

| MLX artifact | From PT source (brief §5.1) | Notes |
|---|---|---|
| `dit.mlx.safetensors` | `Ovi/model.safetensors` | Both towers + injected fusion projections (k_fusion/v_fusion/pre_attn_norm_fusion/norm_k_fusion, ÷10) — brief §2.3 |
| `video_vae.mlx.safetensors` | `Wan2.2-TI2V-5B/Wan2.2_VAE.pth` | Verify per-channel mean/scale vs Ovi constants — brief §2.6/§3 |
| `audio_vae.mlx.safetensors` | `MMAudio/ext_weights/v1-16.pth` | TOD VAE decode path — brief §2.7 |
| `bigvgan.mlx.safetensors` | `MMAudio/ext_weights/best_netG.pt` | BigVGAN v2, use_cuda_kernel=False — brief §2.7/§7 |
| `t5.mlx.safetensors` *(later)* | `models_t5_umt5-xxl-enc-bf16.pth` | Only when T5 is ported; Phase 2 uses the PT-precomputed cache instead — brief §6 |

bf16 throughout (no quantization during fidelity validation — brief §10).

## 2. Oracle `.npz` dumps, per gate — out-of-band (scp/rsync)

Produced by `tools/pt_oracle.py` on a PT-CPU box (brief §8); compared on the Mac
by `tools/parity.py`. Each dump stores **seeded inputs alongside outputs** so the
MLX side consumes identical inputs.

| `.npz` dump | Gate (brief §8/§9) | Tier |
|---|---|---|
| `oracle_rope.npz` | Gate 1a — RoPE freq table + rope_apply_3d/1d (fp32 ≤1e-4) | 1 |
| `oracle_self_attn.npz` | Gate 1b — one self-attn block (bf16 cos-sim ≥0.999) | 1 |
| `oracle_tower.npz` | Gate 1c — 30-layer tower latent | 2 |
| `oracle_text_embed.npz` | Phase 2 — text_embedding output | 1/2 |
| `oracle_fusion_block.npz` | Gate 3a — one fusion cross-attn block (bf16) | 1 |
| `oracle_twin_tower.npz` | Gate 3b — full twin-tower video+audio latents | 2 |
| `oracle_video_vae.npz` | Phase 0 — VAE decode (PSNR ≥30 dB on one frame) | 1 |
| `oracle_audio_decode.npz` | Phase 4 — audio latent → waveform (corr ≥0.99) | 1/2 |
| `oracle_e2e_720x720_5s.npz` | Tier 3 — end-to-end clip (frames + audio), fixed seed | 3 |

## 3. Cached umT5 embeddings — out-of-band (scp/rsync)

Phase-2 shortcut (brief §6): umT5-xxl embeddings **precomputed in PyTorch on CPU**
and cached to disk, fed into the MLX DiT text_embedding path so DiT/fusion
validation is unblocked without porting T5.

- `text_embeds_cache/` — one tensor per validation prompt, padded to
  `text_len=512`, `dim=3072` post-`TextEmbed` input space. Include a manifest
  (prompt text ↔ filename ↔ seed) so runs are reproducible.

---

## 4. Docs to author and ship via **git** (code + docs path)

These are text/markdown and belong in the repo (NOT out-of-band):

- **`TOLERANCES.md`** — the pinned numerical tolerances per path/gate
  (fp32 max-abs-err ≤1e-4; bf16 ≤~1e-2 + cos-sim ≥0.999; video PSNR ≥30 dB;
  audio corr ≥0.99). Derived from brief §8; pin with stakeholders.
- **`VALIDATION.md`** (template) — records actual PSNR / cosine-sim / max-abs-err
  / waveform-correlation numbers **per gate** measured on the M1 Pro, plus
  wall-clock per low-res (720²/5s) clip (brief §11.4, §10). Template below.
- **`MAC_RUNBOOK.md`** — step-by-step on the M1 Pro: env setup
  (`pip install mlx numpy einops safetensors`), where to drop the out-of-band
  artifacts from §1–§3, memory staging (precompute+unload T5; DiT bf16 ≈22 GB;
  load VAEs only at decode — brief §10), Metal JIT cold-start warm-up, and how
  to run each parity gate (`tools/parity.py`) in order.

### `VALIDATION.md` template (skeleton to fill on the Mac)

```markdown
# VALIDATION — Ovi MLX on M1 Pro / 64 GB

Config: model_name=720x720_5s, bf16, no quantization. (brief §10)

| Gate | Metric | Tolerance | Measured | Pass? | Notes |
|------|--------|-----------|----------|-------|-------|
| 1a RoPE         | max-abs-err | ≤1e-4 (fp32)        |  |  |  |
| 1b self-attn    | cos-sim     | ≥0.999 (bf16)       |  |  |  |
| 1c tower latent | cos-sim     | ≥0.999 (bf16)       |  |  |  |
| 2 text embed    | max-abs-err | ≤1e-4 / ≤1e-2       |  |  |  |
| 3a fusion block | cos-sim     | ≥0.999 (bf16)       |  |  |  |
| 3b twin tower   | cos-sim     | ≥0.999 (bf16)       |  |  |  |
| VAE decode      | PSNR        | ≥30 dB              |  |  |  |
| audio decode    | corr        | ≥0.99               |  |  |  |
| Tier 3 e2e      | PSNR / corr | ≥30 dB / ≥0.99      |  |  |  |

Wall-clock per 720²/5s clip: ____ (minutes acceptable — brief §10)
```

---

## 5. Quick transfer reference

```bash
# code + docs (this repo, incl. mlx_ovi/ + tools/ + the .md docs above)
git push    # and `git pull` on the Mac

# large binaries — out-of-band, NOT git
rsync -av  mlx_weights/    mac:/path/to/ovi_artifacts/weights/
rsync -av  oracle_npz/     mac:/path/to/ovi_artifacts/oracle/
rsync -av  text_embeds_cache/  mac:/path/to/ovi_artifacts/text_embeds/
```
