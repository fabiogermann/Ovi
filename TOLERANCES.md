# OVI MLX Port — Numerical Tolerances (Ratified, Phase 0)

**Status:** RATIFIED — Phase 0 gate p0-5
**Card:** p0-5 (`t_157216d3`)
**Parent:** p0-4 (`t_00bd3570`) — parity.py deployed (62/62 tests pass)
**Date locked:** 2026-06-17
**Reviewer:** claude-4-7 (PM, kanban-worker)
**Reference:** `mlx_port_docs/Ovi_MLX_port_plan.md` §8

These thresholds are **binding** for every parity gate in the OVI MLX port
(Phases 1–6). A tier/component that fails its row blocks its phase. The
`tools/parity.py` JSON profiles below are the canonical artifacts; CI and
worker tasks must load one of them per check — no ad-hoc thresholds.

---

## 1. Ratified thresholds

| Tier / Path                            | Metric             | Threshold        | Direction | Notes |
|----------------------------------------|--------------------|------------------|-----------|-------|
| **Tier 1 — fp32 component**            | `max_abs_err`      | **≤ 1e-4**       | lower=better | RoPE freq table, `rope_apply_3d/1d`, modulation, normalizations evaluated in fp32. |
| **Tier 1 — fp32 component**            | `cosine_similarity`| ≥ 0.99999        | higher=better | Defensive secondary check; fp32 paths should be effectively bit-stable. |
| **Tier 2 — bf16 component / tower**    | `max_abs_err`      | **≤ 1e-2**       | lower=better | bf16 accumulates ~3–4 decimal digits; 1e-2 is the realistic absolute floor. |
| **Tier 2 — bf16 component / tower**    | `cosine_similarity`| **≥ 0.999**      | higher=better | Primary bf16 gate. Direction-preserving check survives bf16 magnitude drift. |
| **Tier 3 — end-to-end video frame**    | `psnr` (dB)        | **≥ 30 dB**      | higher=better | vs PT reference, same seed, after full pipeline (DiT → VAE decode). |
| **Tier 3 — end-to-end audio waveform** | `waveform_corr`    | **≥ 0.99**       | higher=better | Pearson corr vs PT reference; no audible desync. |

All four metrics are computed by `tools/parity.py` (signatures: `max_abs_err`,
`cosine_similarity`, `psnr`, `waveform_corr`) and exit-coded against the
threshold JSON loaded via `--thresholds` / `--thresholds-json`.

---

## 2. Rationale

### 2.1 fp32 path: `max_abs_err ≤ 1e-4`
fp32 has ~7 decimal digits of mantissa precision. Once both sides use IEEE
fp32 with deterministic reduction order, residual drift is from
*non-associative summation order* (matmul / attention reductions) and the
occasional transcendental (sin/cos in RoPE, exp in softmax) implementation
detail between PT CPU oracle and MLX Metal kernels. Empirically that gives
~1e-5 to 1e-6 for layer-norm / linear, climbing to ~1e-4 after one full
attention block. 1e-4 is a tight but achievable bar for **single-component**
fp32 paths (RoPE table, rope_apply, modulation, normalizations). Anything
worse means a real implementation bug, not numerics.

### 2.2 bf16 path: `max_abs_err ≤ 1e-2` AND `cosine_similarity ≥ 0.999`
bf16 keeps only **~3 decimal digits** of mantissa (8-bit mantissa, 8-bit
exponent — same range as fp32, tenth the precision). Two independent bf16
matmul kernels (PT CPU oracle vs MLX Metal) will diverge by ~1e-3 per dot
product just from rounding-during-accumulation differences; chained through
30 layers that's well into ~1e-2 even when both implementations are
algorithmically identical. So:

- `max_abs_err ≤ 1e-2` is a **sanity check** — if it explodes past 1e-2 in
  one component (let alone after stacking), something structural is wrong
  (wrong layout, broken RoPE phase, mis-divided fusion weights, etc.).
- `cosine_similarity ≥ 0.999` is the **primary gate** because it is
  scale-invariant and survives bf16's magnitude jitter while still failing
  catastrophically when a tensor is *pointed in the wrong direction* — which
  is exactly what an actual bug looks like (transposed dim, missing residual,
  off-by-one in RoPE indexing). 0.999 corresponds to a relative
  L2 error of ~4.5% — comfortably above bf16 noise floor (~0.5–1%) and
  comfortably below any real correctness bug. This matches the §8 proposal.

The two-metric AND-gate is intentional: cosine alone tolerates a constant
scale drift (e.g. a missed `÷10` on fusion weights — the *exact* kind of
bug the port plan flags as highest risk in §2.3); max_abs_err alone is too
brittle under bf16 noise. Together they fail closed on both classes.

### 2.3 End-to-end video: `PSNR ≥ 30 dB` (vs Wan-VAE-MLX 35–38 dB precedent)
The §8 proposal cites the `RockTalk/Wan2.2-VAE-MLX` precedent: **35.6–38 dB
PSNR validated on M3 Ultra / M4** for the same Wan 2.2 VAE we're using.
That number is the *VAE alone* on stronger silicon, with native MLX kernels
already tuned. Our end-to-end stack adds:

- 30 layers of bf16 DiT (twin fusion towers, ~10–11B params)
- UniPC scheduler over 20–50 sample steps with CFG (positive + negative)
- SLG layer-skip and timestep `shift`
- Audio decode through TOD VAE + BigVGAN v2

Each stage compounds bf16 drift. Targeting the *VAE-alone* 35–38 dB after
all that stacking is unrealistic on M1 Pro; **30 dB is the right gate** —
it's the standard "visually indistinguishable" floor in video reconstruction
(PSNR ≥ 30 dB ≈ no perceptible artifacts at viewing distance for most
content), and it sits a comfortable 5–8 dB below the validated VAE-only
ceiling, leaving headroom for the DiT + scheduler stack while still being
tight enough that any real structural bug fails it.

**If a Phase-0 single-frame VAE-only decode (Gate Phase 0) lands below
35 dB**, that is a regression vs Wan-VAE-MLX's published number and should
escalate to a comment + block, not a quiet pass. The 30 dB bar applies to
the *full pipeline* Tier-3 check; the *VAE-only* sanity check should match
the precedent more closely.

### 2.4 End-to-end audio: `waveform_corr ≥ 0.99`
Audio is a 1-D waveform — Pearson correlation is the right "shape match"
metric (phase-aligned, scale-invariant). 0.99 corresponds to an R² of
~0.98, well above the threshold for "no audible desync" (which empirically
is ~0.95). 0.99 leaves a margin for the BigVGAN port + TOD VAE decode bf16
drift while still failing closed on any real desync (a one-sample shift
across a 5-second clip drops correlation visibly).

### 2.5 What we are NOT gating on
- **Bit-exactness:** explicitly out of scope (see §1.5 of port plan).
- **`max_abs_err` on bf16 end-to-end:** dominated by numeric noise; would
  fail spuriously. The bf16 max_abs_err gate is for *single components*
  only.
- **PSNR on intermediate latents:** PSNR is a signal-domain metric;
  apply it to **decoded video frames only**, not to DiT latents (which
  have no natural data range). Use `cosine_similarity` for latents.

---

## 3. Threshold JSON profiles (canonical, ship with tools/parity.py)

These three JSON blocks are the *only* sanctioned threshold configurations.
Each parity invocation **must** pass one of them via `--thresholds` or
`--thresholds-json`. Per-metric semantics: max_abs_err is upper bound
(`<=`); cosine_similarity, psnr, waveform_corr are lower bounds (`>=`).

### 3.1 `tools/parity_profiles/fp32_component.json`
```json
{
  "max_abs_err": 1e-4,
  "cosine_similarity": 0.99999,
  "psnr": 80.0,
  "waveform_corr": 0.9999
}
```
Use for: fp32 components — RoPE freq table, `rope_apply_3d`, `rope_apply_1d`,
modulation splits, isolated RMSNorm/LayerNorm in fp32.

### 3.2 `tools/parity_profiles/bf16_component.json`
```json
{
  "max_abs_err": 1e-2,
  "cosine_similarity": 0.999,
  "psnr": 40.0,
  "waveform_corr": 0.99
}
```
Use for: all bf16 paths — one self-attn block, one fusion cross-attn,
single fusion block forward, full tower hidden states. Primary gate is
cosine_similarity ≥ 0.999.

### 3.3 `tools/parity_profiles/e2e_video.json`
```json
{
  "psnr": 30.0
}
```
Pass with `--keys decoded_frame` (or the relevant frame key) so the gate
applies only to the video output, not to any latents that may share the
.npz. Use `--data-range 1.0` if frames are normalized to [0,1] / [-1,1];
`--data-range 255.0` for uint8.

### 3.4 `tools/parity_profiles/e2e_audio.json`
```json
{
  "waveform_corr": 0.99
}
```
Pass with `--keys decoded_waveform` (or equivalent audio key).

### 3.5 `tools/parity_profiles/vae_only.json` (Phase 0 VAE round-trip — Wan-VAE-MLX precedent)
```json
{
  "psnr": 35.0
}
```
Use only for the Phase 0 single-frame VAE decode gate (Wan2.2-VAE-MLX
round-trip on Ovi's `Wan2.2_VAE.pth`). Tighter than the e2e bar because
this isolates the VAE — no DiT stack noise to swallow.

---

## 4. Per-phase gate map

| Phase | Gate     | Tier | Profile                    | Reference                                  |
|-------|----------|------|----------------------------|--------------------------------------------|
| 0     | VAE      | 1    | `vae_only.json`            | §8 + Wan-VAE-MLX 35.6–38 dB precedent      |
| 1a    | RoPE     | 1    | `fp32_component.json`      | port-plan §9 Phase 1a                      |
| 1b    | Self-attn| 1    | `bf16_component.json`      | port-plan §9 Phase 1b                      |
| 1c    | Tower    | 2    | `bf16_component.json`      | port-plan §9 Phase 1c                      |
| 2     | Text     | 1    | `fp32_component.json`      | port-plan §9 Phase 2                       |
| 3a    | Fusion   | 1    | `bf16_component.json`      | port-plan §9 Phase 3a — HIGHEST RISK       |
| 3b    | Twin-twr | 2    | `bf16_component.json`      | port-plan §9 Phase 3b                      |
| 4     | Audio    | 2    | `bf16_component.json` + `e2e_audio.json` | port-plan §9 Phase 4         |
| 5     | E2E      | 3    | `e2e_video.json` + `e2e_audio.json`      | port-plan §9 Phase 5         |
| 6     | Hardening| 3    | same as Phase 5            | port-plan §9 Phase 6                       |

---

## 5. Change control

These tolerances are **locked at Phase 0**. A worker hitting one of them
hard (e.g. a fusion block consistently cos-sim 0.997 — close but failing)
must NOT relax the threshold unilaterally. Instead:

1. `kanban_comment` the failing metric + suspected root cause.
2. `kanban_block` with `reason="tolerance review: <component> consistently
   below cos-sim 0.999 — propose relax to 0.997 or fix"`.
3. Wait for human sign-off before either changing this file or the JSON
   profiles.

Bug-fix wins (a worker finds and fixes the bug, then the gate passes at the
original threshold) do **not** require this file to change.

---

## 6. Sign-off

- [x] Thresholds match port-plan §8 proposal.
- [x] Wan-VAE-MLX 35.6–38 dB precedent acknowledged and used for the VAE-only
      Phase 0 gate (35 dB).
- [x] bf16 noise floor analysis recorded (§2.2 above).
- [x] Cosine_similarity is primary bf16 gate; max_abs_err is bf16 sanity check.
- [x] PSNR ≥ 30 dB applied to decoded frames only, not latents.
- [x] Audio gate ≥ 0.99 waveform_corr.
- [x] JSON profiles enumerated; per-phase gate map fixed.
- [x] Change-control procedure documented.

**Ratified.** Downstream phases may proceed; load the appropriate JSON profile
via `tools/parity.py --thresholds` for every gate.
