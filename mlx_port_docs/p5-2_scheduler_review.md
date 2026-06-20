# p5-2 Scheduler numerics review — MLX vs PT (off-Apple half)

**Task:** t_8991dec2 (Phase 5, kind: review)
**Workspace:** `/workspace/ovi-mlx`
**Reference:** `/workspace/Ovi/mlx_port_docs/Ovi_MLX_port_plan.md` §9 Phase 5
**Date:** 2026-06-20

## TL;DR

`mlx_ovi.scheduler` UniPC kernel is **PT-accurate to 2.3e-6 over 50 sampling
steps** (4-step run: 1.7e-6).  UniPC sigma/timestep parity vs PT golden ⇒ max
abs err 6e-8 (sigmas), 0.95 (timesteps, due to PT casting to int64 — see §3).
Two real bugs were found and fixed in `FlowMatchEulerDiscreteScheduler`:
wrong training-sigma anchor + double-shift in `set_timesteps`.  After the
fix, Euler matches PT to 1.2e-7 (sigmas) and 1.2e-4 (timesteps).  One
**outstanding gap**: the `slg_layer` layer-skip is absent from
`mlx_ovi/fusion.py`; needs to be added before Phase 5 end-to-end sampling.

12/13 automated checks pass.  The one remaining failure is the SLG semantics
check — not a scheduler-numerics issue but a fusion-module gap that p5-2's
brief flagged.  Flagged in §4 for a follow-up Phase 5 card.

## 1. Scope and ground truth

The PT reference for this card is the canonical Ovi inference path:

  - **UniPC** (default): `FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1, use_dynamic_shifting=False)` then `set_timesteps(50, device=…, shift=5.0)` — see `ovi/ovi_fusion_engine.py:368-375`.
  - **FlowMatch Euler**: `diffusers.FlowMatchEulerDiscreteScheduler(shift=5.0)` then `set_timesteps(num_inference_steps=50)`.
  - **`get_sampling_sigmas` helper** (dpm++ entry): pure numpy formula `linspace(1,0,N+1)[:N] → shift*sigma/(1+(shift-1)*sigma)`.
  - **SLG layer-skip** (negative pass only): `ovi/modules/fusion.py:290` — `if slg_layer > 0 and i == slg_layer: continue`. Default `slg_layer=9` in engine (`ovi_fusion_engine.py:154`); overridden by `inference_fusion.yaml:slg_layer=11`.

Validation config is the one §10 nominates: `num_train_timesteps=1000`, `shift=5.0`, `num_inference_steps=50` (4-step parity variant also exercised).

Golden npz lives at `tests/data/pt_scheduler_oracle.npz` (regenerable via `tools/gen_scheduler_oracle.py`, 22 arrays).

## 2. Bugs found & fixed in this review

### Bug 1: `FlowMatchEulerDiscreteScheduler.__init__` used the wrong training-sigma base

**Before** (commit-before-this-card):
```python
alphas = np.linspace(1.0, 1.0 / N, N)[::-1]
sigmas = 1.0 - alphas         # → range [0, 1-1/N], NOT (0, 1]
```

**Diffusers reference**:
```python
timesteps = np.linspace(1, N, N)[::-1]
sigmas = timesteps / N         # → range (0, 1]
```

Consequence: `sigma_max = 1 - 1/N` instead of `1.0`. After applying shift,
PT's `sigma_max` equals `1.0` exactly (idempotent at sigma=1.0); MLX's was
slightly less, anchoring the linspace at a wrong endpoint.

### Bug 2: `set_timesteps` double-shifted (because the first shift was missing)

**Before**:
```python
sigmas = np.linspace(self.sigma_max, self.sigma_min, N+1)[:-1]
if shift != 1.0:
    sigmas = shift * sigmas / (1 + (shift-1)*sigmas)
sigmas = concat([sigmas, [0.0]])
timesteps = sigmas[:-1] * N
```

**Diffusers reference** (the real algorithm — the comment on this line in the
fixed file documents the surprising part):
```python
timesteps = np.linspace(_sigma_to_t(sigma_max), _sigma_to_t(sigma_min), N)
sigmas = timesteps / N
sigmas = shift * sigmas / (1 + (shift-1)*sigmas)       # ← reapplied!
timesteps = sigmas * N
sigmas = concat([sigmas, [0.0]])
```

PT *does* re-apply the shift formula in `set_timesteps`, even though
`sigma_max` and `sigma_min` were already shift-transformed in `__init__`.
This is "wrong" in a math-purity sense (shift formula is **not** idempotent)
but it is the de facto PT behaviour and all Ovi reference checkpoints
implicitly assume it.

After fix: max-abs-err vs PT golden is **1.19e-7** (fp32 epsilon) for sigmas
across N ∈ {4, 10, 20, 50}; **1.22e-4** for timesteps (same precision floor
multiplied by N=1000).

### Bug 3 (gap, not a fix yet): SLG layer-skip absent from MLX fusion forward

`mlx_ovi/fusion.py` defines `FusionModel.forward` (line 515 of current file)
as a straight loop over `num_blocks`, with **no** `slg_layer` parameter and
**no** skip predicate.  PT inserts:

```python
if slg_layer > 0 and i == slg_layer:
    continue
```

…before the block call.  The MLX `OviMLXEngine.generate_t2v` signature
already accepts `slg_layer: int = -1` and §9 names SLG as a Phase 5
deliverable, so the gap is a known one — but it must be closed before any
end-to-end sampling work on Apple.

**Suggested fix** (kept out of this card; lives in a new Phase 5 child):

```python
# in mlx_ovi/fusion.py FusionModel.forward(..., slg_layer: int = 0)
for i in range(self.num_blocks):
    if slg_layer > 0 and i == slg_layer:
        continue
    vid_block = self.video_model.blocks[i]
    audio_block = self.audio_model.blocks[i]
    vid, audio = single_fusion_block_forward(...)
```

Then route `slg_layer` from `OviMLXEngine.generate_t2v` only into the
**negative** CFG pass (the positive pass calls `forward(..., slg_layer=0)`).
Defaulting to `0` instead of `-1` is fine because PT's guard is `> 0`.

## 3. Known acceptable differences

- **`timesteps` dtype: MLX float32 vs PT int64.** PT's
  `FlowUniPCMultistepScheduler.set_timesteps` ends with `timesteps.to(dtype=torch.int64)`.
  MLX keeps float32 because (a) the timestep is passed to the model as a
  scalar embedding input where small float deltas (< 1.0) are within
  embedding precision, (b) `_index_for_timestep` uses `np.isclose(..., atol=1e-4)`
  which still works for non-integer floats. Max abs delta is < 1 per step.
  **Recommendation:** leave as float32. Add a note in `mlx_ovi.scheduler`
  docstring (next card) explaining the deliberate divergence.

- **`get_sampling_sigmas` shift=1 branch.** MLX guards `if shift != 1.0:` and
  skips the formula; PT always applies it. Mathematically identical (shift=1
  is the identity for this formula), and max abs err is 0 across both
  branches.

- **`_init_step_index` matching tolerance.** MLX uses `np.isclose(timesteps, t, atol=1e-4)`;
  PT uses exact `nonzero()` on int64. Both behave identically in the
  surface API because the engine passes the same scalar back that
  `scheduler.timesteps[i]` produced.

## 4. Test surface

- **`tools/diff_scheduler_vs_pt.py`** — runnable diff harness (12/13 pass).
  Loads `tests/data/pt_scheduler_oracle.npz` (generated by
  `tools/gen_scheduler_oracle.py`). Writes a JSON report to
  `tests/data/scheduler_diff_report.json` for downstream audit.
- **`tests/test_scheduler.py`** — 32 unit tests, all passing post-fix.
  Two tests had wrong expectations that survived only because the schedulers
  themselves were wrong (Euler == UniPC sigma equality; multi-step sum
  expecting `-0.999`); both corrected to PT-faithful values.
- **`tests/data/gen_oracle.py`** — rewritten to source the per-test oracle
  from PT directly (was a self-tautology before — the "oracle" was being
  produced by the very scheduler it was meant to validate).

UniPC end-to-end sampling on a deterministic random sequence (4 steps and
50 steps, shift=5.0):

  | Steps | max abs err vs PT |
  | --- | --- |
  | 4 | 1.67e-6 |
  | 50 | 2.26e-6 |

Both numbers are 3-4 orders of magnitude under the fp32 component tolerance
(`max_abs_err ≤ 1e-4` per `TOLERANCES.md`).

## 5. Recommendations

1. **Land this card's scheduler fix + harness.** All 12 numeric checks
   pass; 32/32 unit tests pass; UniPC end-to-end stays < 3e-6.
2. **Open a child Phase 5 card** to add SLG layer-skip to `mlx_ovi.fusion`.
   Spec in §2-Bug-3 above. Test: replicate the diff harness's check that
   `mlx_ovi/fusion.py` contains `slg_layer > 0 and i == slg_layer`. Wire
   `OviMLXEngine.generate_t2v` to pass `slg_layer` into the negative-pass
   call only (positive pass keeps `0`/disabled).
3. **Phase 5 engine plumbing** can now move forward. The validated
   schedulers expose exactly the API §9 calls for: `set_timesteps`,
   `.timesteps`, `.sigmas`, `.step(model_output, t, sample)`. The §10
   "smallest tolerated resolution snapped to /32, sample_steps 2-4 for
   parity" config will land inside the bf16 tolerance.

## 6. Files changed by this review

- `mlx_ovi/scheduler.py` — Euler `__init__` (anchor fix) + `set_timesteps`
  (PT-faithful linspace + re-shift). UniPC untouched (already correct).
- `tests/test_scheduler.py` — 2 tests retargeted to PT-faithful expectations.
- `tests/data/gen_oracle.py` — rewritten to source the oracle from PT.
- `tests/data/scheduler_oracle.npz` — regenerated from PT.
- `tools/gen_scheduler_oracle.py` — new, PT-golden generator for the
  validation config + shift=1 sanity + dpm++ helper.
- `tools/diff_scheduler_vs_pt.py` — new, runnable diff harness with JSON
  report output.
- `tests/data/pt_scheduler_oracle.npz` — new, canonical golden npz.
- `tests/data/scheduler_diff_report.json` — new, latest harness output.

## 7. How to re-run

```bash
cd /workspace/ovi-mlx
.venv/bin/python tools/gen_scheduler_oracle.py        # regenerate golden
.venv/bin/python tools/diff_scheduler_vs_pt.py        # run harness
.venv/bin/python -m pytest tests/test_scheduler.py -q # unit tests
```

UniPC end-to-end check:
```bash
STEPS=50 SHIFT=5.0 .venv/bin/python tools/unipc_e2e_vs_pt.py
```
