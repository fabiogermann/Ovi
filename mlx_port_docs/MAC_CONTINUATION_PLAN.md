# Mac Continuation Plan — Running the Ovi MLX Port on M1 Pro via opencode

**Audience:** You, on the Apple M1 Pro / 64 GB machine.
**Tool:** opencode, against your clone of the modified Ovi repo.
**Purpose:** This is the **on-device half** of the project. The Kanban board (`ovi-mlx-port`) only does off-Apple work (authoring MLX code + generating PyTorch golden references). This document is how you take those artifacts and actually run + validate MLX on Metal.

> The authoritative, gate-by-gate command runbook is produced by board card **p6-2 → `MAC_RUNBOOK.md`**. This file is the orientation + workflow plan you can use *before* p6-2 lands, and the framing for how Mac work interleaves with board progress.

---

## 0. Mental model

- **The board agents (Linux/CUDA) produce:** MLX module code, the converter, `pt_oracle.py`, `parity.py`, and a set of **golden `.npz` reference dumps** + proofs/checklists.
- **You (Mac) produce:** MLX-side `.npz` dumps by *running* those modules on Metal, then diff them against the golden dumps using `parity.py`. You confirm each gate pass/fail and fill in `VALIDATION.md`.
- **Nothing on the board can confirm a gate** — only the Mac can, because only the Mac runs MLX on Metal. The board guarantees the *reference* is correct; you confirm the *MLX output matches it*.

## 1. One-time Mac setup

```bash
# Python env
python3 -m venv .venv-mlx && source .venv-mlx/bin/activate
pip install --upgrade pip
pip install mlx numpy einops safetensors soundfile

# Sanity: MLX sees Metal
python3 -c "import mlx.core as mx; print(mx.default_device()); print(mx.metal.is_available())"
```

- Keep MLX ≥ 0.29 (the brief verified primitives against 0.29/0.31).
- You do **not** need PyTorch on the Mac for validation — the PT oracle dumps are generated off-Apple and shipped to you as `.npz`.

## 2. The handoff — files the board ships to the Mac

Per `HANDOFF.md` (board card p0-1) the Mac needs, in dependency order:

| Artifact | Produced by card | Used for |
|---|---|---|
| `mlx_ovi/` package (all modules) | p0-1 + all author cards | the code you run |
| `tools/parity.py` | p0-4 | diffing your dumps vs golden |
| Converted MLX weights (`.safetensors` per subsystem) | p0-6 (+ may finish `mx.save` on Mac) | loading models in MLX |
| Golden oracle dumps (`.npz`) | p0-3, p1-2, p1-4, p2-1, p3-3, p4-2, p5-3 | gate reference targets |
| Cached umT5 embeddings | p2-1 | feeding the DiT text path |
| `TOLERANCES.md` | p0-5 | the pass/fail thresholds |
| `MAC_RUNBOOK.md` | p6-2 | exact per-gate commands |
| `VALIDATION.md` template | p6-1 | where you record results |

**Transfer mechanism:** `.npz` dumps and converted weights are large/binary — move them out-of-band (scp / rsync / shared drive), not via git. The code + docs come via git.

> Note on the converter (p0-6): the final `mx.save()` step may be deferred to the Mac (the card documents which). If so, your first Mac step per subsystem is to run the numpy→safetensors finalization locally.

## 3. Gate-by-gate workflow (the loop you repeat)

For each gate, the pattern is identical:

```bash
# 1. Run the MLX module on Metal to produce an MLX-side dump
opencode run "load mlx_ovi/<module>, feed the fixed seeded input from
  the oracle spec, and dump intermediates to mlx_<gate>.npz"

# 2. Diff against the shipped golden reference
python3 tools/parity.py --ref golden_<gate>.npz --got mlx_<gate>.npz \
  --tolerances TOLERANCES.md

# 3. Record PASS/FAIL + the numbers in VALIDATION.md
```

### Gate order (follow the critical path)

| Gate | Module | Pass criterion | Notes |
|---|---|---|---|
| **0** | video VAE decode (adopted RockTalk port) | PSNR ≥ 30 dB on 1 frame | de-risk first; confirms converter + VAE |
| **1a** | `rope.py` | fp32 ≤ 1e-4 | **do this before anything DiT** — RoPE errors compound |
| **1b** | one `WanAttentionBlock` | bf16 cos ≥ 0.999 | single block, self-attn only |
| **1c** | 30-layer video tower | latent match | cross-attn stubbed |
| **2** | text_embedding path | match oracle | feed cached umT5 embeds |
| **3a** | fusion cross-attn block | bf16 within tol | **highest-risk** — check invariants checklist from p3-3 |
| **3b** | full twin-tower forward | both latents within tol | few steps, cached text, random latents |
| **4** | audio decode → waveform | correlation ≥ 0.99 | validate latent first, then vocoder |
| **Tier-3** | full e2e 720²/5s clip | PSNR ≥ 30 dB + audio sync | same seed as p5-3's PT reference |

### The two gates that will fight you

1. **Gate 1a (RoPE).** The board ships a symbolic equivalence proof (p1-2) + golden frequency tables. If your MLX RoPE fails 1e-4, the bug is almost always the **dim split** (d=128 → bands 44/42/42) or a sin/cos sign/order mismatch. Assert the split sums at runtime.
2. **Gates 3a/3b (fusion).** The board ships an explicit **invariants checklist** (p3-3): `og_audio` captured *before* audio cross-attn, RoPE applied to fusion-k, text + fusion attention summed *before* the output projection, ÷10 fusion weights already baked in. A mismatch here produces output that "looks like a video" but has desynced audio — so trust the numeric gate, not your eyes.

## 4. M1 Pro / 64 GB execution discipline

- **Memory staging (peak < 64 GB):** precompute & unload T5 (≈0 GB resident during sampling); DiT towers bf16 ≈ 22 GB; load video/audio VAEs only at decode time.
- **bf16 only during fidelity validation.** Do NOT quantize during parity gates — p6-3's 8-bit path is a *separate* experiment, validated independently against bf16.
- **Validation config:** `model_name=720x720_5s`, smallest resolution snapped to /32, `sample_steps` 2–4 for parity / ~20–30 for "looks right", single forward (skip neg CFG) for early tower checks.
- **Metal JIT cold-start:** first call at each new resolution pays a few-second compile. Warm once before timing.
- **Speed is a non-goal.** Expect minutes per low-res clip. That is acceptable; correctness is the milestone.

## 5. How Mac work interleaves with the board

You don't wait for the whole board to finish. The handoff is incremental:

1. **After Phase 0 cards done** (p0-1…p0-7): run **Gate 0** (VAE) — confirms converter + adopted VAE on Metal.
2. **After p1-1/p1-2/p1-3*** done: run **Gates 1a/1b/1c**.
3. **After p2-1 done:** run **Gate 2**.
4. **After p3-* done:** run **Gates 3a/3b** (the crux).
5. **After p4-* done:** run **Gate 4**.
6. **After p5-3 + p6-2 done:** run **Tier-3** end-to-end, fill `VALIDATION.md`, report wall-clock.

If a gate **fails on the Mac**, that's signal back to the board: open a comment / new card describing the mismatch (which tensor, what metric, how far off) so the relevant author card (deepseek-v4-pro) or adjudication card (claude-4.8) can fix the off-Apple code or correct the oracle.

## 6. Definition of done

- All gates 0→Tier-3 PASS at 720²/5s, bf16, recorded in `VALIDATION.md` with PSNR/cos-sim/correlation numbers + per-clip wall-clock.
- A correct low-res t2v clip (and i2v) generated natively in MLX on the M1 Pro.
- (Optional) 8-bit quantization error measured separately and documented.

---

*Generated alongside the board ingest. The exact copy-paste commands per gate live in `MAC_RUNBOOK.md` once board card p6-2 completes.*
