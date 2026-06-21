# OVI → MLX — Mac Runbook (M1 Pro / 64 GB)

**Card:** p6-2 | **Audience:** YOU, the human running the validation on Apple Silicon.
**Not** an agent-executed task — this is the single place Mac-side instructions live.

This runbook tells you, step by step, how to: set up the MLX environment, load the
converted weights, run each MLX module, produce MLX `.npz` dumps, and run
`tools/parity.py` against the shipped PyTorch oracle dumps — **per gate, in
dependency order**. It also covers memory staging and the `720x720_5s`
validation config.

> **Why a Mac?** Everything up to here was built and unit-checked **off-Apple**
> (Linux/CPU). Two things were impossible to validate off-Apple and are
> deferred to you here: (1) the **full 720×720_5s Tier-3 end-to-end reference**
> (CPU video attention at 16k tokens runs 5+ hours and never finishes), and
> (2) the **full-prompt Gate-2 text-embedding revalidation** with real DiT
> weights present. Both are called out explicitly below (Gate 2 note, Gate
> Tier-3).

---

## 0. Golden rules (read once, do not skip)

1. **bf16 only during fidelity validation.** Do **not** quantize (no 4/8-bit)
   while chasing parity. Quantization is a *separate, later* experiment.
   (Port plan §10, §1.4; TOLERANCES §2.5.)
2. **Warm the Metal JIT once** before timing or before a gate that you care
   about wall-clock for. The first call at each new resolution pays a few-second
   compile. Run any tiny forward first, discard it, then run the real gate.
3. **PT oracle runs on CPU, in a separate process** from the MLX run so they
   don't contend for the GPU / unified memory. On this box the oracle dumps are
   already shipped — you mostly *consume* them, you don't regenerate them
   (except the two Mac-only references in Gate 2 and Gate Tier-3).
4. **Never relax a tolerance to make a gate pass.** If a gate sits just below
   threshold, `kanban_comment` the metric + suspected cause and `kanban_block`
   for a tolerance review (TOLERANCES §5). Fixing the bug so it passes at the
   original threshold is always fine.
5. **One gate at a time, in dependency order.** A failing gate blocks every
   gate downstream of it. Do not "skip ahead to e2e" — a green Tier-3 with a
   red Gate-3a is meaningless.

---

## 1. Environment setup

Assumes macOS on Apple Silicon (M1 Pro / 64 GB), Python ≥ 3.11 (3.13 matches
the off-Apple env), and the repo checked out at `~/ovi-mlx` (adjust paths
below if different).

```bash
cd ~/ovi-mlx

# ---- MLX runtime venv (the Metal side) ----
python3 -m venv .venv-mlx
source .venv-mlx/bin/activate
pip install --upgrade pip
pip install mlx numpy einops safetensors          # the MLX runtime
# audio/video io + tokenizer for full e2e (Gate Tier-3 / i2v):
pip install soundfile imageio imageio-ffmpeg sentencepiece

# sanity: MLX sees Metal
python -c "import mlx.core as mx; print('mlx', mx.__version__); print(mx.default_device())"
#   -> expect: Device(gpu, 0)   (NOT cpu)
```

Keep a **second** venv for the PyTorch CPU oracle — needed only if you
regenerate an oracle (Gate 2 full-prompt, Gate Tier-3 full-res). Mirror the
off-Apple oracle env (`ORACLE_ENV.md`):

```bash
python3 -m venv .venv-oracle
source .venv-oracle/bin/activate
pip install -r requirements-oracle.txt   # torch (cpu), numpy, einops, safetensors
# Full e2e oracle (Gate Tier-3) additionally needs the Ovi inference deps:
pip install -r requirements.txt          # diffusers/transformers/librosa/etc.
deactivate
```

> Throughout this doc, `PYMLX` = `~/ovi-mlx/.venv-mlx/bin/python` and
> `PYORACLE` = `~/ovi-mlx/.venv-oracle/bin/python`. `tools/parity.py` is
> **pure numpy** — run it with either, it imports no MLX and no torch.

---

## 2. File handoff list (what shipped vs. what you produce)

### 2.1 Shipped oracle dumps (ground truth — already on disk, do NOT regenerate)

| Gate | Oracle `.npz` (PT) | Key tensors to diff | Profile |
|---|---|---|---|
| 0 (VAE) | *(VAE-only; produce on Mac, see Gate 0)* | decoded frame | `vae_only.json` |
| 1a RoPE | `data/oracle_rope_numpy.npz` | `rope/video/rope_apply_3d/output`, `rope/audio/rope_apply_1d/output`, band freq tables | `fp32_component.json` |
| 1b self-attn | `data/oracle_self_attn_only.npz` | `block_0/self_attn/output` (+ q/k/v/attn_out) | `bf16_component.json` |
| 1c tower | `oracle_dumps/tower_self_attn_only.npz` | `block_0..29/self_attn_hidden_state`, `latent/video_final_self_attn` | `bf16_component.json` |
| 2 text | `data/oracle_text_embed.npz` | `text_embed/t5_output` (+ DiT embed — see Gate 2 note) | `fp32_component.json` |
| 3a fusion | `reference_oracle/oracle_fusion_block.npz` (+ `.weights.safetensors`) | `block/video_output`, `block/audio_output` | `bf16_component.json` |
| 3b twin-tower | `reference_oracle/oracle_twin_tower.npz` (+ `.weights.safetensors`) | `tower/block_*/{video,audio}_hidden`, `tower/{video,audio}_latent_final` | `bf16_component.json` |
| 4 audio decode | `data/oracle_audio_decode_v2.npz` | `audio_decode/waveform`, `audio_decode/mel` | `bf16_component.json` + `e2e_audio.json` |
| (head/unpatchify) | `ckpts/head_unpatchify_oracle.npz` | `head/output/unpatchified_0`, `..._1` | `fp32_component.json` |
| (scheduler) | `tests/data/scheduler_oracle.npz` | `euler_prev_sample`, `inference_sigmas`, `timesteps_10` | `fp32_component.json` |
| Tier-3 e2e | `oracle_dumps/e2e_smallscale_seed0.npz` (smoke only) | `latent/final` | — (see Gate Tier-3) |

The fusion dumps ship with **seeded-random weight sidecars** (`*.weights.safetensors`).
You load those exact sidecar weights into a *reduced-config* `FusionModel` (1 layer
for 3a, 2 layers for 3b) — Gates 3a/3b validate the **coupling**, not pretrained
values. Read `reference_oracle/README_p3-3_fusion.md`.

### 2.2 PT source weights (for the converter; in `ckpts/`)

```
ckpts/Ovi/model.safetensors                                  # fusion DiT (both towers + fusion projections)
ckpts/Wan2.2-TI2V-5B/Wan2.2_VAE.pth                          # video VAE
ckpts/Wan2.2-TI2V-5B/models_t5_umt5-xxl-enc-bf16.pth         # umT5-xxl encoder
ckpts/Wan2.2-TI2V-5B/google/umt5-xxl/                        # tokenizer
ckpts/MMAudio/ext_weights/v1-16.pth                          # TOD audio VAE
ckpts/MMAudio/ext_weights/best_netG.pt                       # BigVGAN v2 vocoder
```

If any are missing, fetch with `python download_weights.py --models 720x720_5s`
(see plan §5.1).

### 2.3 MLX weights you produce (Step 3) — what the engine expects in `ckpt_dir`

The engine (`mlx_ovi/engine.py`) loads, from its `ckpt_dir`:

```
dit.mlx.safetensors           # converted fusion DiT (both towers)
video_vae.mlx.safetensors     # converted Wan2.2 video VAE
audio_vae.mlx.safetensors     # converted TOD audio VAE
bigvgan.mlx.safetensors       # converted BigVGAN
text_embeds_cache.npz         # precomputed umT5 embeds  (falls back to data/oracle_text_embed.npz)
```

Put all five in one directory (e.g. `ckpts/mlx/`) and pass it as `--ckpt-dir`.

---

## 3. Convert PT weights → MLX (run once)

`tools/convert_ovi_to_mlx.py` permutes conv layouts (PT `Conv3d (O,I,D,H,W)` →
MLX `(O,D,H,W,I)`; `Conv1d (O,I,K)` → `(O,K,I)`), remaps names, and asserts
strict key coverage against `weights_manifest.json`.

```bash
source .venv-mlx/bin/activate
mkdir -p ckpts/mlx

# DiT / fusion (both towers + injected fusion projections)
python tools/convert_ovi_to_mlx.py --subsystem dit \
    --pt-path  ckpts/Ovi/model.safetensors \
    --out-path ckpts/mlx/dit.mlx.safetensors \
    --manifest weights_manifest.json

# Video VAE
python tools/convert_ovi_to_mlx.py --subsystem video_vae \
    --pt-path  ckpts/Wan2.2-TI2V-5B/Wan2.2_VAE.pth \
    --out-path ckpts/mlx/video_vae.mlx.safetensors

# Audio VAE
python tools/convert_ovi_to_mlx.py --subsystem audio_vae \
    --pt-path  ckpts/MMAudio/ext_weights/v1-16.pth \
    --out-path ckpts/mlx/audio_vae.mlx.safetensors

# BigVGAN  (converted separately if your converter splits it; otherwise it is
# part of audio_vae — check the manifest. The engine loads bigvgan.mlx.safetensors.)
python tools/convert_ovi_to_mlx.py --subsystem audio_vae \
    --pt-path  ckpts/MMAudio/ext_weights/best_netG.pt \
    --out-path ckpts/mlx/bigvgan.mlx.safetensors
```

**Verify each conversion round-trips** (shape + post-permute values vs PT):

```bash
python tools/convert_ovi_to_mlx.py --validate \
    --mlx-path ckpts/mlx/dit.mlx.safetensors \
    --pt-path  ckpts/Ovi/model.safetensors
```

A converter that drops or invents a key, or mis-permutes a conv, fails here —
fix conversion before any gate. (Plan §5.2.)

---

## 4. How `tools/parity.py` works (the gate engine)

Pure-numpy comparator. Loads two `.npz` (oracle vs your MLX dump), computes
per-tensor `max_abs_err`, `cosine_similarity`, `psnr`, `waveform_corr`, checks
against a **threshold profile**, prints a table, and **exit-codes 0 (PASS) /
1 (FAIL)**.

```bash
python tools/parity.py <ORACLE.npz> <CANDIDATE.npz> \
    --thresholds tools/parity_profiles/<profile>.json \
    [--keys KEY1 KEY2 ...]      # restrict to the gate's output tensors
    [--data-range 1.0]          # for PSNR on [-1,1]/[0,1] frames
echo "exit=$?"                  # 0 = gate PASS
```

Sanctioned profiles (TOLERANCES §3 — these are the **only** legal thresholds):

| Profile | max_abs_err | cosine | psnr | waveform_corr | Use |
|---|---|---|---|---|---|
| `fp32_component.json` | ≤1e-4 | ≥0.99999 | ≥80 | ≥0.9999 | fp32 components (RoPE, head, scheduler, text) |
| `bf16_component.json` | ≤1e-2 | **≥0.999** | ≥40 | ≥0.99 | all bf16 paths (self-attn, fusion, tower) — cosine is the primary gate |
| `vae_only.json` | — | — | **≥35** | — | Phase-0 VAE-only round-trip (Wan-VAE-MLX precedent) |
| `e2e_video.json` | — | — | **≥30** | — | Tier-3 decoded frames |
| `e2e_audio.json` | — | — | — | **≥0.99** | Tier-3 / Gate-4 waveform |

> **Always restrict with `--keys`** to the gate's output tensor(s). The oracle
> `.npz` files carry inputs and metadata too; diffing those (or the
> `meta/*` string arrays — parity skips non-numeric automatically) pollutes the
> verdict. The "Key tensors to diff" column in §2.1 tells you what to pass.

---

## 5. Gate-by-gate run order

Run these **top to bottom**. Each block: (a) produce the MLX dump, (b) diff it,
(c) confirm `exit=0`. A red gate blocks everything below it.

The MLX-side dump scripts live alongside the gates. Where a dedicated dump
script does not yet exist, the pattern is identical: build the MLX module with
the same reduced config as the oracle's `meta/*`, feed the oracle's stored
**input** tensors, run forward, `np.savez` the output tensors under the **same
key names** the oracle uses, then diff. (The oracle stores its inputs precisely
so the MLX side is fed identical numbers — never re-seed RNG on the MLX side.)

### Gate 0 — Video VAE round-trip (Tier 1, `vae_only.json` ≥35 dB)

This is the **only** gate whose PT reference you generate on the Mac (the VAE
decode is fast; it was just never the off-Apple priority). Encode→decode one
720² frame both in PT and MLX, diff the decoded frame.

```bash
# PT reference (one frame, CPU)
source .venv-oracle/bin/activate
python tools/pt_oracle.py vae \
    --out-path oracle_dumps/vae_frame.npz \
    --vae-ckpt ckpts/Wan2.2-TI2V-5B/Wan2.2_VAE.pth --seed 42
deactivate

# MLX decode of the SAME latent  -> save decoded frame under matching key
source .venv-mlx/bin/activate
python - <<'PY'
import numpy as np, mlx.core as mx
from mlx_ovi.video_vae import load_video_vae   # adopt RockTalk/Wan2.2-VAE-MLX
o = np.load("oracle_dumps/vae_frame.npz", allow_pickle=True)
vae = load_video_vae("ckpts/mlx/video_vae.mlx.safetensors")
# warm Metal JIT once (discard):
_ = vae.decode(mx.array(o["vae/latent"])); mx.eval(_)
frame = np.array(vae.decode(mx.array(o["vae/latent"])))
np.savez("oracle_dumps/vae_frame.mlx.npz", **{"vae/decoded_frame": frame})
PY

python tools/parity.py oracle_dumps/vae_frame.npz oracle_dumps/vae_frame.mlx.npz \
    --thresholds tools/parity_profiles/vae_only.json \
    --keys vae/decoded_frame --data-range 1.0
echo "exit=$?"
```

> Wan-VAE-MLX published **35.6–38 dB** on M3/M4. If you land **below 35 dB**,
> that's a regression vs the precedent — comment + block, don't quietly pass.
> (TOLERANCES §2.3.) Confirm Ovi's per-channel `mean`/`scale` (48-vec, plan
> §2.6) match the adopted port's constants.

### Gate 1a — RoPE (Tier 1, `fp32_component.json` ≤1e-4)

Shipped oracle: `data/oracle_rope_numpy.npz` (video `rope_apply_3d` grid
`[8,8,8]`, audio `rope_apply_1d` len 512, theta 10000, audio scaling 0.19676).
Build the fp32 sin/cos tables + `rope_apply_3d`/`1d` in MLX, feed the stored
`.../input`, save outputs under the same keys, diff.

```bash
source .venv-mlx/bin/activate
python tools/check_rope_golden.py \
    --oracle data/oracle_rope_numpy.npz \
    --out    data/candidate_rope.npz        # (script already exists; produces MLX dump)

python tools/parity.py data/oracle_rope_numpy.npz data/candidate_rope.npz \
    --thresholds tools/parity_profiles/fp32_component.json \
    --keys rope/video/rope_apply_3d/output rope/audio/rope_apply_1d/output \
           rope/video/band0_freq_table_real rope/video/band1_freq_table_real \
           rope/video/band2_freq_table_real
echo "exit=$?"
```

> RoPE is one of the two **expected failure points** (plan §12). The fp32 path
> must hit ≤1e-4. Assert the 3D dim split sums correctly at runtime (d=128 →
> bands 44/42/42; plan §2.4). The equivalence proof is in
> `mlx_port_docs/p1-2_rope_equivalence_proof.md`.

### Gate 1b — single self-attn block (Tier 1, `bf16_component.json` cos ≥0.999)

Oracle: `data/oracle_self_attn_only.npz` (grid `[4,8,8]`, seq 256). Load the
stored `block_0/self_attn/input`, modulation chunks, freqs; run one
`WanAttentionBlock` self-attn path in MLX; save `block_0/self_attn/output`.

```bash
source .venv-mlx/bin/activate
# warm once, then dump (see §5 pattern; or use the smoke harness):
python - <<'PY'
import numpy as np, mlx.core as mx
from mlx_ovi.dit import WanModel
o = np.load("data/oracle_self_attn_only.npz", allow_pickle=True)
# build 1-block video config, load matching weights from the DiT mlx ckpt,
# feed o["block_0/self_attn/input"] + modulation chunks + freqs, run self-attn.
# save under: data/candidate_self_attn.npz : {"block_0/self_attn/output": out}
PY

python tools/parity.py data/oracle_self_attn_only.npz data/candidate_self_attn.npz \
    --thresholds tools/parity_profiles/bf16_component.json \
    --keys block_0/self_attn/output
echo "exit=$?"
```

### Gate 1c — full 30-layer tower, self-attn only (Tier 2, `bf16_component.json`)

Oracle: `oracle_dumps/tower_self_attn_only.npz` (`meta/num_layers=30`, grid
`[4,16,16]`, seq 1024, cross-attn stubbed). Diff per-block hidden states and
the final latent. **Memory:** this is 30 layers — load the DiT in bf16; see §6.

```bash
source .venv-mlx/bin/activate
# produce data/candidate_tower.npz with keys block_0..29/self_attn_hidden_state
#   and latent/video_final_self_attn  (cross-attn stubbed to match oracle)
python tools/parity.py oracle_dumps/tower_self_attn_only.npz data/candidate_tower.npz \
    --thresholds tools/parity_profiles/bf16_component.json \
    --keys latent/video_final_self_attn \
           block_0/self_attn_hidden_state block_15/self_attn_hidden_state \
           block_29/self_attn_hidden_state
echo "exit=$?"
```

> Diff a few representative blocks + the final latent. If cosine degrades
> monotonically across blocks, a per-layer bug compounds — bisect with more
> `--keys block_N/...`.

### Gate 2 — text embedding (Tier 1/2, `fp32_component.json`)

Oracle: `data/oracle_text_embed.npz` (text_len 512, t5_dim 4096,
**1 prompt**, `has_dit_embedding=False`).

> ⚠️ **MAC-ONLY REVALIDATION (deferred from p2-1).** The off-Apple dump is a
> **single-prompt, T5-only** format reference: it has `text_embed/t5_output`
> but **NOT** the DiT `text_embedding` layer applied (`has_dit_embedding=False`,
> because `model.safetensors` wasn't on disk off-Apple). On the Mac you must:
>
> 1. **Re-run the umT5 precompute for the FULL prompt set** with DiT weights
>    present, applying the real DiT `text_embedding` layer:
>    ```bash
>    source .venv-oracle/bin/activate
>    python tools/pt_oracle.py text_embedding \
>        --out-path data/oracle_text_embed_full.npz \
>        --t5-ckpt ckpts/Wan2.2-TI2V-5B/models_t5_umt5-xxl-enc-bf16.pth \
>        --tokenizer-path ckpts/Wan2.2-TI2V-5B/google/umt5-xxl \
>        --dit-ckpt ckpts/Ovi/model.safetensors \
>        --prompt "<prompt 1>" --prompt "<prompt 2>" ...   # the full set
>    deactivate
>    ```
>    (CPU T5 is ~10 min/prompt — that's why it was deferred; the Mac eats it.)
> 2. Apply the MLX DiT `text_embedding` path to the cached umT5 output and diff
>    against `data/oracle_text_embed_full.npz`:
>    ```bash
>    source .venv-mlx/bin/activate
>    # produce data/candidate_text_embed.npz : {"text_embed/dit_embedding": ...}
>    python tools/parity.py data/oracle_text_embed_full.npz data/candidate_text_embed.npz \
>        --thresholds tools/parity_profiles/fp32_component.json \
>        --keys text_embed/dit_embedding
>    echo "exit=$?"
>    ```
>
> Until this is done, the single-prompt off-Apple dump locks the **feed format
> only** — it is **not** the final validated Gate-2 artifact.

Then write `text_embeds_cache.npz` (the engine consumes it for t2v/i2v) into
your `ckpt_dir` with keys `text_embed/{t5_output,attention_mask,token_ids,prompts}`
(+ `dit_embedding` if precomputed). The engine falls back to
`data/oracle_text_embed.npz` if `text_embeds_cache.npz` is absent.

### Gate 3a — fusion cross-attn block (Tier 1, `bf16_component.json`) — HIGHEST RISK

Oracle: `reference_oracle/oracle_fusion_block.npz` +
`oracle_fusion_block.weights.safetensors` (`meta/num_layers=1`, grid `[3,4,4]`,
audio_len 32, seeded-random weights). Build a **1-layer** `FusionModel` with the
reduced config, `load_weights(<sidecar>)`, feed the stored video/audio inputs +
`e0` + contexts + grids, diff outputs.

```bash
source .venv-mlx/bin/activate
python - <<'PY'
import numpy as np, mlx.core as mx
from mlx_ovi.fusion import FusionModel
o = np.load("reference_oracle/oracle_fusion_block.npz", allow_pickle=True)
nl = int(o["meta/num_layers"]); fhw = o["meta/grid_fhw"]; alen = int(o["meta/audio_len"])
fm = FusionModel(num_layers=nl, grid_fhw=tuple(fhw), audio_len=alen)  # reduced cfg
fm.load_weights("reference_oracle/oracle_fusion_block.weights.safetensors")
# DO NOT re-seed RNG, DO NOT re-apply the /10 (it's baked into the sidecar).
# feed o["block/video_input"], o["block/audio_input"], o["block/vid_e0"], o["block/audio_e0"],
#      contexts, grids, seq_lens, timestep -> run single_fusion_block_forward
# save: reference_oracle/candidate_fusion_block.npz
#       {"block/video_output": vo, "block/audio_output": ao}
PY

python tools/parity.py reference_oracle/oracle_fusion_block.npz \
    reference_oracle/candidate_fusion_block.npz \
    --thresholds tools/parity_profiles/bf16_component.json \
    --keys block/video_output block/audio_output
echo "exit=$?"
```

> Fusion is the other expected failure point (plan §2.3, §12). The
> correctness-critical bits — **4-step ordering** (audio self → video self →
> audio cross-into-video + audio FFN → video cross-into-`og_audio` + video FFN),
> the **`og_audio` capture timing**, the **RoPE-on-fusion-k**, **attn-sum-before-`o`**,
> and the **video-tower-only ÷10 asymmetry** — are enumerated in
> `mlx_port_docs/p3-3_fusion_invariants_checklist.md`. The oracle also stores
> boolean invariants (`invariant/og_audio_changed`, `invariant/video_changed`,
> `invariant/all_finite`) — confirm your MLX run reproduces them.

### Gate 3b — full twin-tower forward (Tier 2, `bf16_component.json`)

Oracle: `reference_oracle/oracle_twin_tower.npz` +
`oracle_twin_tower.weights.safetensors` (`meta/num_layers=2`). Build a 2-layer
`FusionModel`, load the sidecar, run `FusionModel.forward`, diff per-layer
hiddens + final latents.

```bash
source .venv-mlx/bin/activate
# produce reference_oracle/candidate_twin_tower.npz with keys:
#   tower/block_0/video_hidden tower/block_0/audio_hidden
#   tower/block_1/video_hidden tower/block_1/audio_hidden
#   tower/video_latent_final  tower/audio_latent_final
python tools/parity.py reference_oracle/oracle_twin_tower.npz \
    reference_oracle/candidate_twin_tower.npz \
    --thresholds tools/parity_profiles/bf16_component.json \
    --keys tower/video_latent_final tower/audio_latent_final \
           tower/block_0/video_hidden tower/block_0/audio_hidden \
           tower/block_1/video_hidden tower/block_1/audio_hidden
echo "exit=$?"
```

### Gate 4 — audio decode (Tier 2 + e2e_audio)

Oracle: `data/oracle_audio_decode_v2.npz` (latent_len 50, mel_len 100,
waveform_len 25600; `has_real_weights=False` in the shipped dump). Run the MLX
audio decode chain (TOD VAE decode → mel → BigVGAN → 16 kHz waveform) on the
stored `audio_decode/latent_input`; diff mel + waveform.

```bash
source .venv-mlx/bin/activate
# produce data/candidate_audio_decode.npz : {"audio_decode/mel": ..., "audio_decode/waveform": ...}

# bf16 sanity on the mel/intermediate:
python tools/parity.py data/oracle_audio_decode_v2.npz data/candidate_audio_decode.npz \
    --thresholds tools/parity_profiles/bf16_component.json \
    --keys audio_decode/mel
echo "mel exit=$?"

# waveform correlation gate:
python tools/parity.py data/oracle_audio_decode_v2.npz data/candidate_audio_decode.npz \
    --thresholds tools/parity_profiles/e2e_audio.json \
    --keys audio_decode/waveform
echo "wave exit=$?"
```

> The shipped audio oracle used seeded-random weights to validate the **decode
> chain shape/path**. For final fidelity, regenerate with the **real** MMAudio
> weights once on the Mac and re-run:
> ```bash
> source .venv-oracle/bin/activate
> python tools/pt_oracle.py audio_decode \
>     --out-path data/oracle_audio_decode_real.npz \
>     --vae-ckpt ckpts/MMAudio/ext_weights/v1-16.pth \
>     --bigvgan-ckpt ckpts/MMAudio/ext_weights/best_netG.pt \
>     --latent-len 157          # full-length; the off-Apple dump used 50
> deactivate
> ```
> then diff your MLX decode of that same latent at `latent-len 157`.

### Supporting checks (not phase gates, but run them — they catch I/O bugs)

```bash
source .venv-mlx/bin/activate
# Head + unpatchify (fp32):
python tools/parity.py ckpts/head_unpatchify_oracle.npz data/candidate_head.npz \
    --thresholds tools/parity_profiles/fp32_component.json \
    --keys head/output/unpatchified_0 head/output/unpatchified_1
echo "head exit=$?"

# Scheduler (Euler step, fp32) — drives Phase 5:
python tools/parity.py tests/data/scheduler_oracle.npz data/candidate_scheduler.npz \
    --thresholds tools/parity_profiles/fp32_component.json \
    --keys euler_prev_sample inference_sigmas timesteps_10
echo "sched exit=$?"
```

Also run the in-repo pytest suite (it wraps several of the above as smoke checks):

```bash
source .venv-mlx/bin/activate
python -m pytest tests/ -q
```

---

## Gate Tier-3 — full 720×720_5s end-to-end (the Mac-only validation)

> ⚠️ **MAC-ONLY (deferred from p5-3).** The full-resolution PT e2e reference is
> **CPU-prohibitive** off-Apple: one video-tower forward at **16,399 tokens**
> (720×720, 31 frames, dim 3072, 30 layers, O(seq²) attention) ran **5+ hours
> on CPU without completing**. The shipped `oracle_dumps/e2e_smallscale_seed0.npz`
> (1 frame, 64×64, 1 Euler step, video-only) is a **smoke proof that the
> pipeline runs end-to-end** — it is **NOT** the validation reference. Metal
> makes the full forward tractable; CPU does not. You generate the real Tier-3
> reference here.

### Step A — generate the full-res PT reference (fixed seed)

```bash
source .venv-oracle/bin/activate
python tools/pt_oracle.py e2e \
    --out-path oracle_dumps/e2e_720x720_5s_seed42.npz \
    --ckpt-path ckpts/Ovi/model.safetensors \
    --seed 42
deactivate
```

This produces the latent trajectory + decoded frames + waveform for a single
720×720_5s clip. (Expect this to take a while even on Metal — it's the full
twin-tower CFG sampling. Heartbeat-equivalent: it's a one-shot, just let it run.)

### Step B — generate the MLX clip with the SAME seed and config

**Validation config** (plan §10, §2.1): `model_name=720x720_5s`, **bf16, no
quantization**, same seed (42), `shift=5.0`. For a *parity* run use a small step
count (the oracle's step count — typically 2–4 for parity, vs ~20–30 for "looks
right"). Warm the Metal JIT once before the timed run.

```bash
source .venv-mlx/bin/activate
# warm JIT (discard) then real run:
python -m mlx_ovi.engine \
    --ckpt-dir ckpts/mlx \
    --prompt "<the exact prompt used in the PT reference>" \
    --steps <same as oracle> --seed 42 --shift 5.0 \
    --output-video oracle_dumps/e2e_720x720_5s_seed42.mlx.video.npz \
    --output-audio oracle_dumps/e2e_720x720_5s_seed42.mlx.audio.npz
```

> The engine saves video under key `video` and audio under key `audio`. The PT
> oracle stores its decoded frame/waveform under its own keys — **match the
> key names** (rename in a tiny numpy step if needed) so `parity.py` diffs the
> right tensors. Inspect both `.npz` key lists before diffing.

### Step C — run the Tier-3 gates

```bash
# Video: PSNR >= 30 dB on decoded frames (data_range matches your frame range)
python tools/parity.py oracle_dumps/e2e_720x720_5s_seed42.npz \
    oracle_dumps/e2e_720x720_5s_seed42.mlx.video.npz \
    --thresholds tools/parity_profiles/e2e_video.json \
    --keys decoded_frame --data-range 1.0
echo "video exit=$?"

# Audio: waveform_corr >= 0.99
python tools/parity.py oracle_dumps/e2e_720x720_5s_seed42.npz \
    oracle_dumps/e2e_720x720_5s_seed42.mlx.audio.npz \
    --thresholds tools/parity_profiles/e2e_audio.json \
    --keys decoded_waveform
echo "audio exit=$?"
```

### Step D — i2v (after t2v passes)

i2v additionally needs the video VAE **encoder** + first-frame latent injection
+ `first_frame_is_clean` timestep zeroing (plan §2.5, §9 Phase 5). Use
`engine.generate_i2v(first_frame, prompt, ...)`; same seed/config; diff against
a PT i2v reference generated the same way (`tools/pt_oracle.py e2e` with the
i2v path). Confirm the first-frame tokens have a zeroed timestep — a desync here
"still looks like a video" (plan §2.3) so trust the parity number, not your eyes.

---

## 6. Memory staging on M1 Pro / 64 GB (peak < 64 GB)

Unified memory is shared GPU+CPU. The DiT twin towers in bf16 are ~22 GB
resident; the goal is to never have T5 + DiT + both VAEs resident at once
(plan §10).

Staging order for a full e2e run:

1. **T5 / text embeds: precompute then unload.** Do Gate 2 (text) first, write
   `text_embeds_cache.npz`, and **never load T5 during sampling** — the engine
   reads the cache (~0 GB T5 resident). For the Mac-only full-prompt revalidation,
   run T5 in the **oracle venv (CPU)** in a separate process.
2. **DiT towers (~22 GB bf16): load for sampling, that's the big tenant.** Run
   the whole CFG sampling loop with only the DiT resident.
3. **VAEs (video + audio) + BigVGAN: load only at decode**, after sampling
   finishes and (ideally) after the DiT latent is in hand. Decode video, then
   audio.
4. **PT oracle is a separate CPU process** — start it in `.venv-oracle` and
   don't run it concurrently with a heavy MLX run if memory is tight.

Practical tips:
- bf16 throughout (no fp32 master copies, no quant).
- `mx.eval()` / drop references between stages so MLX can free buffers; the lazy
  graph won't release memory until evaluated and dereferenced.
- For Gate 1c (30-layer tower) the tower alone fits comfortably; the squeeze is
  only at full e2e when towers + VAEs would otherwise overlap — keep them
  sequential (step 2 then step 3).
- **Bandwidth (~200 GB/s) limits speed, not correctness.** Expect **minutes per
  low-res clip**. That is fine — speed is a non-goal here. **Do NOT use
  960²/10s** for validation; stick to `720x720_5s`.

---

## 7. Recording results — `VALIDATION.md`

After each gate, append a row to `VALIDATION.md` (deliverable per plan §11.4):

| Gate | Profile | Metric(s) achieved | Threshold | Pass? | Wall-clock | Notes |
|---|---|---|---|---|---|---|
| 0 VAE | vae_only | PSNR=… | ≥35 | | | |
| 1a RoPE | fp32 | max_abs_err=… | ≤1e-4 | | | |
| 1b self-attn | bf16 | cos=… | ≥0.999 | | | |
| 1c tower | bf16 | cos=… (final) | ≥0.999 | | | |
| 2 text | fp32 | max_abs_err=… | ≤1e-4 | | | full-prompt revalidation |
| 3a fusion | bf16 | cos=… (vid/aud) | ≥0.999 | | | HIGHEST RISK |
| 3b twin | bf16 | cos=… (latents) | ≥0.999 | | | |
| 4 audio | bf16+e2e_audio | mel cos / wave_corr | ≥0.999 / ≥0.99 | | | real weights |
| T3 video | e2e_video | PSNR=… | ≥30 | | | full 720×720_5s |
| T3 audio | e2e_audio | wave_corr=… | ≥0.99 | | | |

Record the **wall-clock per low-res clip** (plan §6, §11.4) — minutes is
expected and acceptable.

---

## 8. If a gate fails

1. **Re-read the relevant plan section** for that module (don't guess layouts):
   RoPE → §2.4 + `p1-2_rope_equivalence_proof.md`; fusion → §2.3 +
   `p3-3_fusion_invariants_checklist.md`; VAE → §2.6.
2. **Bisect** with more `--keys` (per-block) to localize where cosine first
   drops below 0.999 or max_abs_err first exceeds the floor.
3. **Common culprits** (TOLERANCES §2.2): transposed dim, missing residual,
   off-by-one RoPE indexing, a missed `÷10` on fusion weights (cosine stays
   high but max_abs_err blows up — that's why the bf16 gate is an AND of both),
   wrong conv permute from the converter.
4. **Fix the bug, re-run at the original threshold.** Do **not** edit
   `TOLERANCES.md` or the JSON profiles to pass. If a gate is genuinely
   borderline (e.g. consistent cos 0.997), follow the change-control path:
   `kanban_comment` the metric + cause, `kanban_block` with
   `reason="tolerance review: <component> below 0.999"`, wait for sign-off
   (TOLERANCES §5).

---

## 9. Quick reference — full gate sequence (copy/paste skeleton)

```bash
cd ~/ovi-mlx && source .venv-mlx/bin/activate
P=tools/parity_profiles

# 0. convert weights (once)
python tools/convert_ovi_to_mlx.py --subsystem dit       --pt-path ckpts/Ovi/model.safetensors            --out-path ckpts/mlx/dit.mlx.safetensors --manifest weights_manifest.json
python tools/convert_ovi_to_mlx.py --subsystem video_vae --pt-path ckpts/Wan2.2-TI2V-5B/Wan2.2_VAE.pth     --out-path ckpts/mlx/video_vae.mlx.safetensors
python tools/convert_ovi_to_mlx.py --subsystem audio_vae --pt-path ckpts/MMAudio/ext_weights/v1-16.pth     --out-path ckpts/mlx/audio_vae.mlx.safetensors
python tools/convert_ovi_to_mlx.py --subsystem audio_vae --pt-path ckpts/MMAudio/ext_weights/best_netG.pt  --out-path ckpts/mlx/bigvgan.mlx.safetensors

# gates (produce each *.mlx/candidate .npz first per §5, then:)
python tools/parity.py oracle_dumps/vae_frame.npz          oracle_dumps/vae_frame.mlx.npz          -t $P/vae_only.json       -k vae/decoded_frame --data-range 1.0
python tools/parity.py data/oracle_rope_numpy.npz          data/candidate_rope.npz                 -t $P/fp32_component.json -k rope/video/rope_apply_3d/output rope/audio/rope_apply_1d/output
python tools/parity.py data/oracle_self_attn_only.npz      data/candidate_self_attn.npz            -t $P/bf16_component.json -k block_0/self_attn/output
python tools/parity.py oracle_dumps/tower_self_attn_only.npz data/candidate_tower.npz              -t $P/bf16_component.json -k latent/video_final_self_attn
python tools/parity.py data/oracle_text_embed_full.npz     data/candidate_text_embed.npz           -t $P/fp32_component.json -k text_embed/dit_embedding
python tools/parity.py reference_oracle/oracle_fusion_block.npz reference_oracle/candidate_fusion_block.npz -t $P/bf16_component.json -k block/video_output block/audio_output
python tools/parity.py reference_oracle/oracle_twin_tower.npz   reference_oracle/candidate_twin_tower.npz   -t $P/bf16_component.json -k tower/video_latent_final tower/audio_latent_final
python tools/parity.py data/oracle_audio_decode_real.npz   data/candidate_audio_decode.npz         -t $P/e2e_audio.json      -k audio_decode/waveform
python tools/parity.py oracle_dumps/e2e_720x720_5s_seed42.npz oracle_dumps/e2e_720x720_5s_seed42.mlx.video.npz -t $P/e2e_video.json -k decoded_frame --data-range 1.0
python tools/parity.py oracle_dumps/e2e_720x720_5s_seed42.npz oracle_dumps/e2e_720x720_5s_seed42.mlx.audio.npz -t $P/e2e_audio.json -k decoded_waveform
```

Each line must print `exit=0` (or `OVI Parity Check — PASS`). Record every
number in `VALIDATION.md`.

---

**Reference:** `mlx_port_docs/Ovi_MLX_port_plan.md` §10 (M1 Pro execution),
§8/§9 (parity tiers + phase gates); `TOLERANCES.md` (binding thresholds +
profiles); `reference_oracle/README_p3-3_fusion.md` (fusion sidecar usage);
`mlx_port_docs/p3-3_fusion_invariants_checklist.md` (fusion correctness checklist).
