# OVI MLX Port — Validation Record (M1 Pro / 64 GB)

**Status:** TEMPLATE — fill in on the Mac after running each gate via opencode.
**Target machine:** Apple M1 Pro / 64 GB, Metal backend.
**Model:** `720x720_5s`, bf16, no quantization during validation.
**Reference tolerances:** `TOLERANCES.md` §1 (ratified Phase 0 / card p0-5).
**Reference plan:** `mlx_port_docs/Ovi_MLX_port_plan.md` §8, §9, §11.
**Reference workflow:** `mlx_port_docs/MAC_CONTINUATION_PLAN.md` §3 (the loop you repeat).
**Per-gate command runbook:** `MAC_RUNBOOK.md` (produced by board card p6-2).

> **How to fill this in.** For each gate row:
> 1. Run the MLX module on Metal (see `MAC_RUNBOOK.md` for the exact command).
> 2. Diff the MLX-side `.npz` against the shipped golden `.npz` with `tools/parity.py --thresholds tools/parity_profiles/<profile>.json`.
> 3. Paste the numbers parity.py emits into the **Measured** column.
> 4. Set **Verdict** to PASS or FAIL based on the threshold direction (max_abs_err is upper bound; cosine_similarity / psnr / waveform_corr are lower bounds).
> 5. Record wall-clock from `time` (or parity.py's reported elapsed) in **Wall-clock**.
> 6. If FAIL, jot a one-line note in the row, then write a paragraph in §6 "Failure log" describing which tensor, how far off, and your hypothesis.
>
> Do **not** relax thresholds in this document. Tolerance changes require the change-control path in `TOLERANCES.md` §5.

---

## 1. Environment

Fill once at the start of validation. Re-fill only if you upgrade MLX or change devices.

| Field | Value |
|---|---|
| Mac model / chip | _________________ (e.g. `MacBook Pro 14-inch, M1 Pro 10-core / 16-core GPU`) |
| RAM | _________ GB |
| macOS version | _________________ |
| Python version | `python3 --version` → _________________ |
| MLX version | `python3 -c "import mlx; print(mlx.__version__)"` → _________________ |
| numpy version | _________________ |
| `mx.metal.is_available()` | _________________ (must be `True`) |
| `mx.default_device()` | _________________ (must be `Device(gpu, 0)`) |
| Date of validation run | _________________ |
| Operator | _________________ |
| Repo commit SHA | `git rev-parse HEAD` → _________________ |
| Converted weights commit / hash | _________________ (from p0-6 manifest) |

---

## 2. Per-gate results

Profile column references `tools/parity_profiles/<file>.json`. Every parity.py invocation **must** load one of these — no ad-hoc thresholds (`TOLERANCES.md` §3).

### Gate 0 — Video VAE single-frame decode (Phase 0)

- **Tier:** 1
- **Module under test:** adopted `RockTalk/Wan2.2-VAE-MLX` loading Ovi's `Wan2.2_VAE.pth`
- **Input:** one 720×720 frame, fixed seed (see oracle spec)
- **Golden ref:** `<path to golden VAE dump>` (shipped from board)
- **MLX dump:** `mlx_gate0_vae.npz` (produced on Mac)
- **Profile:** `tools/parity_profiles/vae_only.json`
- **Threshold:** `psnr ≥ 35 dB` (Wan-VAE-MLX precedent — tighter than e2e because VAE isolated)

| Metric | Threshold | Measured | Verdict |
|---|---|---|---|
| `psnr` (dB)         | ≥ 35.0 | __________ | PASS / FAIL |
| `max_abs_err`       | (informational) | __________ | — |
| `cosine_similarity` | (informational) | __________ | — |

- **Wall-clock (decode 1 frame):** ___________ s
- **Notes / mismatches:** __________________________________________________

> If this lands < 35 dB, escalate (`kanban_comment` + `kanban_block`) — that's a regression vs published precedent, not a numeric noise issue.

---

### Gate 1a — RoPE frequency table + `rope_apply_3d` / `rope_apply_1d`

- **Tier:** 1 (fp32)
- **Module under test:** `mlx_ovi/rope.py`
- **Golden ref:** `data/rope_golden_pt.npz` (and `data/oracle_rope_numpy.npz` for the numpy intermediate)
- **MLX dump:** `mlx_gate1a_rope.npz`
- **Profile:** `tools/parity_profiles/fp32_component.json`
- **Threshold:** `max_abs_err ≤ 1e-4` (primary) AND `cosine_similarity ≥ 0.99999` (secondary)

| Metric | Threshold | Measured | Verdict |
|---|---|---|---|
| `max_abs_err`       | ≤ 1e-4    | __________ | PASS / FAIL |
| `cosine_similarity` | ≥ 0.99999 | __________ | PASS / FAIL |

- **Wall-clock:** ___________ s
- **Dim-split assertion** (must report at runtime; d=128 → bands `128-4·(128//6) = 44`, `2·21 = 42`, `2·21 = 42`, sum=128): _____ / _____ / _____ (sum = _____)
- **Notes / mismatches:** __________________________________________________

> If FAIL: bug is almost always the dim-split or a sin/cos sign/order mismatch (`MAC_CONTINUATION_PLAN.md` §3). The board ships an equivalence proof (p1-2) — re-read before debugging.

---

### Gate 1b — One `WanAttentionBlock` (self-attn + FFN + modulation)

- **Tier:** 1 (bf16 component)
- **Module under test:** single block, self-attn only (cross-attn stubbed)
- **Golden ref:** `data/oracle_self_attn_only.npz` (or board-shipped variant)
- **MLX dump:** `mlx_gate1b_block.npz`
- **Profile:** `tools/parity_profiles/bf16_component.json`
- **Threshold:** `cosine_similarity ≥ 0.999` (primary) AND `max_abs_err ≤ 1e-2` (sanity)

| Metric | Threshold | Measured | Verdict |
|---|---|---|---|
| `cosine_similarity` | ≥ 0.999 | __________ | PASS / FAIL |
| `max_abs_err`       | ≤ 1e-2  | __________ | PASS / FAIL |

- **Wall-clock:** ___________ s
- **Notes / mismatches:** __________________________________________________

---

### Gate 1c — Full 30-layer video tower (self-attn only, cross-attn stubbed)

- **Tier:** 2 (bf16 tower)
- **Module under test:** `mlx_ovi/dit.py` `WanModel` (video tower), 30 layers
- **Golden ref:** `oracle_dumps/tower_self_attn_only.npz`
- **MLX dump:** `mlx_gate1c_tower.npz`
- **Profile:** `tools/parity_profiles/bf16_component.json`
- **Threshold:** `cosine_similarity ≥ 0.999` (primary) AND `max_abs_err ≤ 1e-2` (sanity)

| Metric | Threshold | Measured | Verdict |
|---|---|---|---|
| `cosine_similarity` | ≥ 0.999 | __________ | PASS / FAIL |
| `max_abs_err`       | ≤ 1e-2  | __________ | PASS / FAIL |

- **Wall-clock (one forward, 30 layers):** ___________ s
- **Peak resident memory (DiT load + forward):** ___________ GB (expect ≈ 22 GB for one bf16 tower)
- **Notes / mismatches:** __________________________________________________

---

### Gate 2 — Text conditioning (cached umT5 embeddings → DiT `text_embedding`)

- **Tier:** 1 (component; fp32 expected)
- **Module under test:** `text_embedding` Linear→GELU(tanh)→Linear path on cached umT5 embeds
- **Golden ref:** `data/oracle_text_embed.npz` (off-Apple, single-prompt — see plan §246–252)
- **MLX dump:** `mlx_gate2_text.npz`
- **Profile:** `tools/parity_profiles/fp32_component.json`
- **Threshold:** `max_abs_err ≤ 1e-4` AND `cosine_similarity ≥ 0.99999`

| Metric | Threshold | Measured | Verdict |
|---|---|---|---|
| `max_abs_err`       | ≤ 1e-4    | __________ | PASS / FAIL |
| `cosine_similarity` | ≥ 0.99999 | __________ | PASS / FAIL |

- **Wall-clock:** ___________ s
- **⚠️ Mac-only revalidation required** (plan §248–252): re-run umT5 precompute for the FULL prompt set with DiT weights present, and re-validate Gate 2 end-to-end against the real DiT `text_embedding` layer. The off-Apple single-prompt dump is the format reference, not the final validated artifact.
  - Full prompt set re-encoded on Mac? YES / NO
  - DiT `text_embedding` layer applied (not skipped)? YES / NO
  - All prompts PASS at fp32 tolerance? YES / NO
- **Notes / mismatches:** __________________________________________________

---

### Gate 3a — Fusion cross-attention block (HIGHEST RISK, plan §2.3)

- **Tier:** 1 (bf16 component)
- **Module under test:** `mlx_ovi/fusion.py` `single_fusion_cross_attention_forward` (text + fusion-k attentions summed before `o`)
- **Golden ref:** `<board-shipped fusion oracle dump>`
- **MLX dump:** `mlx_gate3a_fusion.npz`
- **Profile:** `tools/parity_profiles/bf16_component.json`
- **Threshold:** `cosine_similarity ≥ 0.999` (primary) AND `max_abs_err ≤ 1e-2` (sanity)
- **Invariants checklist** (from `mlx_port_docs/p3-3_fusion_invariants_checklist.md`; verify before debugging numerics):
  - [ ] `og_audio` captured BEFORE audio cross-attn
  - [ ] RoPE applied to fusion-k (not only to q)
  - [ ] Text-attn output + fusion-attn output summed BEFORE the `o` projection
  - [ ] Injected fusion weights (`k_fusion`, `v_fusion`, `pre_attn_norm_fusion`, `norm_k_fusion`) come from Ovi's fusion checkpoint with ÷10 already baked in
  - [ ] Block order matches `single_fusion_block_forward` (fusion.py L161–240): audio self-attn → video self-attn → audio cross-attends video → video cross-attends `og_audio`

| Metric | Threshold | Measured | Verdict |
|---|---|---|---|
| `cosine_similarity` | ≥ 0.999 | __________ | PASS / FAIL |
| `max_abs_err`       | ≤ 1e-2  | __________ | PASS / FAIL |

- **Wall-clock:** ___________ s
- **Notes / mismatches:** __________________________________________________

> If FAIL despite all invariants checked, suspect a transposed dim or a missed residual — `MAC_CONTINUATION_PLAN.md` §3 calls this out specifically. Do NOT relax the threshold; produce an MLX-side trace of the intermediate tensors and open a comment on the relevant author card.

---

### Gate 3b — Full twin-tower fusion forward (few steps, cached text, random latents)

- **Tier:** 2 (bf16 tower)
- **Module under test:** both video + audio towers wired together with fusion coupling
- **Golden ref:** `<board-shipped twin-tower oracle dump>`
- **MLX dump:** `mlx_gate3b_twintower.npz`
- **Profile:** `tools/parity_profiles/bf16_component.json`
- **Threshold:** `cosine_similarity ≥ 0.999` on **both** video and audio latents, AND `max_abs_err ≤ 1e-2` (sanity) on both

| Tensor | Metric | Threshold | Measured | Verdict |
|---|---|---|---|---|
| video latent | `cosine_similarity` | ≥ 0.999 | __________ | PASS / FAIL |
| video latent | `max_abs_err`       | ≤ 1e-2  | __________ | PASS / FAIL |
| audio latent | `cosine_similarity` | ≥ 0.999 | __________ | PASS / FAIL |
| audio latent | `max_abs_err`       | ≤ 1e-2  | __________ | PASS / FAIL |

- **Wall-clock (one full twin-tower forward, few steps):** ___________ s
- **Peak resident memory (both towers + cached text):** ___________ GB
- **Notes / mismatches:** __________________________________________________

---

### Gate 4 — Audio decode (latent → waveform via TOD VAE + BigVGAN v2)

- **Tier:** 2 (bf16 component) + Tier 3 (e2e audio)
- **Module under test:** `mlx_ovi/audio_vae.py` + `mlx_ovi/bigvgan.py` decode chain (`use_cuda_kernel=False` path, Snake/SnakeBeta on MLX Conv1d)
- **Golden ref:** `data/oracle_audio_decode.npz` (and/or `_v2.npz`)
- **MLX dump:** `mlx_gate4_audio.npz`
- **Profile:** `tools/parity_profiles/bf16_component.json` (for latent intermediate) **and** `tools/parity_profiles/e2e_audio.json` (for final waveform)
- **Threshold:**
  - Latent intermediate: `cosine_similarity ≥ 0.999` AND `max_abs_err ≤ 1e-2`
  - Final waveform: `waveform_corr ≥ 0.99`

| Tensor | Metric | Threshold | Measured | Verdict |
|---|---|---|---|---|
| audio latent (post TOD VAE) | `cosine_similarity` | ≥ 0.999 | __________ | PASS / FAIL |
| audio latent (post TOD VAE) | `max_abs_err`       | ≤ 1e-2  | __________ | PASS / FAIL |
| decoded waveform            | `waveform_corr`     | ≥ 0.99  | __________ | PASS / FAIL |

- **Wall-clock (full audio decode, 5 s clip):** ___________ s
- **Notes / mismatches:** __________________________________________________

> Validate the latent first per plan §7 — that isolates BigVGAN/TOD VAE bugs from upstream DiT bugs.

---

### Gate Tier-3 — End-to-end 720×720 / 5 s clip (t2v), same seed as PT reference

- **Tier:** 3 (end-to-end)
- **Module under test:** full pipeline — UniPC scheduler + CFG + SLG layer-skip + timestep shift, twin towers, video VAE decode, audio decode
- **Golden ref:** full 720×720 / 5 s PT reference dump (latent trajectory + decoded frames + waveform), fixed seed.
  - **⚠️ This reference must be generated on the Mac** (plan §256–267). The off-Apple small-scale dump (`oracle_dumps/e2e_smallscale_seed0.npz`) is NOT this reference — it's the pipeline-runs sanity check at minimal frames / dims / `sample_steps=2`. Full 720×720 / 5 s on CPU did not finish in usable time (>5 h aborted). On Metal it should be tractable.
  - PT reference generated on Mac? YES / NO
  - PT reference path: ___________________________________________
  - Seed: ___________________
- **MLX dump:** `mlx_tier3_t2v.npz`
- **Profile:** `tools/parity_profiles/e2e_video.json` (PSNR on decoded frames) + `tools/parity_profiles/e2e_audio.json` (waveform_corr)
- **Threshold:**
  - Video: `psnr ≥ 30 dB` on `decoded_frame` (use `--keys decoded_frame --data-range 1.0` if frames are in [-1,1] / [0,1]; `--data-range 255.0` for uint8)
  - Audio: `waveform_corr ≥ 0.99` on `decoded_waveform`

| Tensor | Metric | Threshold | Measured | Verdict |
|---|---|---|---|---|
| decoded video frames | `psnr` (dB)     | ≥ 30.0 | __________ | PASS / FAIL |
| decoded waveform     | `waveform_corr` | ≥ 0.99 | __________ | PASS / FAIL |

- **Sample steps used:** ________ (default 50; 20–30 acceptable for "looks right"; 2–4 for parity-only)
- **CFG:** positive + negative (full) / single forward (parity-only) — circle one
- **Configured resolution:** ________ × ________
- **Configured clip length:** ________ s
- **Wall-clock (full clip, end-to-end):** ___________ s
- **Wall-clock per sample step:** ___________ s
- **Peak resident memory (T5 unloaded, both DiT towers + VAEs at decode):** ___________ GB (must stay < 64 GB)
- **Metal JIT cold-start observed (first call at this resolution):** ___________ s (warm once before timing)
- **i2v variant** (optional, plan §209): if you also ran i2v, repeat the table below for that path.

#### Tier-3 — i2v (optional)

- **First-frame source:** ___________________
- **`first_frame_is_clean` timestep-zeroing verified:** YES / NO

| Tensor | Metric | Threshold | Measured | Verdict |
|---|---|---|---|---|
| decoded video frames | `psnr` (dB)     | ≥ 30.0 | __________ | PASS / FAIL |
| decoded waveform     | `waveform_corr` | ≥ 0.99 | __________ | PASS / FAIL |

- **Wall-clock (i2v, full clip):** ___________ s
- **Notes / mismatches:** __________________________________________________

---

## 3. Summary table (fill last)

| Gate | Module | Profile | Primary metric | Threshold | Measured | Wall-clock | Verdict |
|---|---|---|---|---|---|---|---|
| 0     | VAE decode 1 frame | `vae_only.json`       | `psnr` (dB)         | ≥ 35.0  | _____ | _____ s | PASS / FAIL |
| 1a    | RoPE               | `fp32_component.json` | `max_abs_err`       | ≤ 1e-4  | _____ | _____ s | PASS / FAIL |
| 1b    | One block          | `bf16_component.json` | `cosine_similarity` | ≥ 0.999 | _____ | _____ s | PASS / FAIL |
| 1c    | Video tower 30L    | `bf16_component.json` | `cosine_similarity` | ≥ 0.999 | _____ | _____ s | PASS / FAIL |
| 2     | Text embed         | `fp32_component.json` | `max_abs_err`       | ≤ 1e-4  | _____ | _____ s | PASS / FAIL |
| 3a    | Fusion x-attn      | `bf16_component.json` | `cosine_similarity` | ≥ 0.999 | _____ | _____ s | PASS / FAIL |
| 3b    | Twin tower         | `bf16_component.json` | `cosine_similarity` | ≥ 0.999 | _____ | _____ s | PASS / FAIL |
| 4     | Audio decode       | `bf16_component.json` + `e2e_audio.json` | `waveform_corr` | ≥ 0.99 | _____ | _____ s | PASS / FAIL |
| T3 t2v| End-to-end clip    | `e2e_video.json` + `e2e_audio.json` | `psnr` (dB) | ≥ 30.0 | _____ | _____ s | PASS / FAIL |
| T3 i2v| End-to-end clip (optional) | same as T3 t2v | `psnr` (dB) | ≥ 30.0 | _____ | _____ s | PASS / FAIL |

**Overall:** PASS / FAIL (every required gate above must be PASS)

---

## 4. Wall-clock summary (M1 Pro)

Per `MAC_CONTINUATION_PLAN.md` §4: speed is a non-goal — minutes per low-res clip is acceptable. Record the numbers for the record.

| Stage | Wall-clock |
|---|---|
| Single DiT block forward (Gate 1b)       | _____ s |
| 30-layer video tower forward (Gate 1c)   | _____ s |
| Full twin-tower forward, few steps (Gate 3b) | _____ s |
| Audio decode, 5 s clip (Gate 4)          | _____ s |
| VAE decode, 1 frame (Gate 0)             | _____ s |
| **Full t2v 720×720 / 5 s clip (Tier-3)** | _____ s (= _____ min) |
| Per sample step (Tier-3)                 | _____ s |
| **Full i2v 720×720 / 5 s clip (optional)** | _____ s (= _____ min) |

Memory peak across the entire run: ___________ GB (must be < 64 GB).

---

## 5. Optional: 8-bit DiT quantization experiment (plan §212, p6-3)

**Run separately from validation.** Do not substitute quant results for the bf16 gates above.

| Metric | bf16 (above) | 8-bit | Δ |
|---|---|---|---|
| Tier-3 video PSNR (dB) | _____ | _____ | _____ |
| Tier-3 audio `waveform_corr` | _____ | _____ | _____ |
| Wall-clock per clip | _____ s | _____ s | _____ s |
| Peak memory | _____ GB | _____ GB | _____ GB |

- Quantization config: ___________________________________________
- Verdict on quantization: SHIP / DEFER / FAIL — _______________________

---

## 6. Failure log

For every FAIL in §2, write a paragraph here. Include: which tensor, the measured numbers, the gap from threshold, your hypothesis, and what you did next (re-ran with different seed / opened a board comment / blocked / fixed locally).

> Mac-side failures route back to the board as signal (`MAC_CONTINUATION_PLAN.md` §5): open a comment / new card describing the mismatch so the relevant author card or adjudication card (claude-4.8) can fix the off-Apple code or correct the oracle. **Do not relax thresholds** (`TOLERANCES.md` §5).

### Gate ___ — _______________________

- **Tensor / key:** ___________________
- **Measured:** ___________________ (threshold: ___________________)
- **Gap:** ___________________
- **Hypothesis:** ___________________________________________________
- **Action taken:** ___________________________________________________
- **Board card opened / blocked:** ___________________ (task id)

*(repeat as needed)*

---

## 7. Sign-off

- [ ] Every required gate (0, 1a, 1b, 1c, 2, 3a, 3b, 4, Tier-3 t2v) recorded with measured numbers + verdict.
- [ ] Environment §1 filled in.
- [ ] Wall-clock §4 filled in.
- [ ] Any FAIL has a §6 paragraph and a routed board comment / new card.
- [ ] Mac-only revalidations explicitly closed: Gate 2 full prompt set (plan §248–252) + Tier-3 full-res PT reference generated on Metal (plan §256–267).
- [ ] A correct low-res t2v clip generated natively in MLX on the M1 Pro (`MAC_CONTINUATION_PLAN.md` §6).
- [ ] (Optional) i2v clip + 8-bit quant experiment recorded.

**Validated by:** ___________________
**Date:** ___________________
**Final verdict:** PASS / FAIL
