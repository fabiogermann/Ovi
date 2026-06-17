# p0-7 Review — Converter silent layout/transpose & fusion-scaling bugs

**Card:** p0-7 · **Phase:** 0 · **Kind:** review · **Target:** `tools/convert_ovi_to_mlx.py`
**Reference:** `mlx_port_docs/Ovi_MLX_port_plan.md` §2.3 (fusion), §5.2 (converter)
**Box:** non-apple (PyTorch CPU available; MLX not installed — confirmed by label `runs:non-apple`)

## Verdict

**APPROVE with one fix applied.** The converter's conv permutes are correct, the
fusion divide-by-10 is handled correctly (not re-applied), and strict coverage
is sound. One real gap — a silent skip of validation when no manifest is passed
— was found and fixed. 17 review-assertion tests added; full suite 47/47 green.

---

## 1. Conv permute correctness — CORRECT ✓

PT→MLX conv weight layout permutes:
- `permute_conv3d`: PT `(O, I, D, H, W)` → `np.transpose(0,2,3,4,1)` → `(O, D, H, W, I)`
- `permute_conv1d`: PT `(O, I, K)` → `np.transpose(0,2,1)` → `(O, K, I)`

Verified against the **authoritative MLX docs** (MLX 0.31.2):
- `mlx.core.conv3d` weight = `(C_out, KD, KH, KW, C_in)` = `(O, D, H, W, I)` ✓
- Conv1d is channels-last `(O, K, I)` ✓

Verified with PyTorch CPU oracle that the permuted weight is the right *layout*
for a channels-last conv (`/tmp/verify_conv_semantics.py` — PT conv ran; MLX
conv could not run here, MLX absent, but the layout target is doc-confirmed).

**Hand-checked tensor assertions added** (`tests/test_convert_review_p0_7.py`):
- Distinct-prime-length axes so a wrong permutation cannot accidentally yield
  the right shape.
- **Full element-by-element mapping** assertions (not just one element like the
  original `test_conv3d_permute_correct`): every `w[o,i,d,h,w] == out[o,d,h,w,i]`.
- Real shapes from the manifest: video patch embed `(3072,48,1,2,2)→(3072,1,2,2,48)`;
  audio ConvMLP `(8192,3072,7)→(8192,7,3072)`, `(3072,8192,7)→(3072,7,8192)`.

### Silent-bug guard: modulation tables are 3-D but NOT Conv1d
The manifest has **62** `*.modulation.modulation` tensors shaped `(1,6,3072)` plus
2 head ones `(1,2,3072)` — all 3-D. A shape-based heuristic (`ndim==3 ⇒ permute`)
would silently transpose these and corrupt AdaLN modulation. The converter
correctly uses an **explicit key allowlist** (`CONV1D/3D_WEIGHT_KEYS`), not a
shape heuristic. Added a test that pins all 62+2 modulation keys as pass-through
and asserts none are in the conv allowlists.

---

## 2. Fusion divide-by-10 — CORRECT (no re-scaling) ✓

`FusionModel.init_weights()` (`ovi/modules/fusion.py` L316–319) divides every
`nn.Linear` fusion weight by 10 at **construction time**:
```python
for name, mod in self.video_model.named_modules():
    if "fusion" in name and isinstance(mod, nn.Linear):
        with torch.no_grad():
            mod.weight.div_(10.0)
```
Load order in `ovi/ovi_fusion_engine.py`: model is built (running `init_weights`
→ the `/10`), **then** `load_fusion_checkpoint(model, ckpt)` overwrites all
params with the trained weights. The trained `Ovi/model.safetensors` was saved
*post-training* (post-`/10`-init), so the `/10` scaling is already **baked into
the checkpoint**. The weights manifest documents exactly this in
`_manifest_meta.fusion_injection.weight_division_at_init`: *"This scaling is
baked into the saved checkpoint weights … When loading for inference, do NOT
divide again."*

**Conclusion:** the converter must emit fusion weights **verbatim** (no scale,
no permute) — and it does (identity pass-through). Added regression tests that:
- assert fusion keys (`k_fusion`, `v_fusion`, `pre_attn_norm_fusion`,
  `norm_k_fusion`, both towers, weight+bias) are emitted byte-identical;
- explicitly assert the output is **neither ×10 nor ÷10** of the input, so a
  future "helpful" rescale fails loudly.

Manifest cross-check: **420** fusion keys (210 video + 210 audio), 7 per block ×
30 blocks × 2 towers. Note the PT `init_weights` loop only iterates
`video_model.named_modules()`, but the audio tower's fusion linears are also
present in the checkpoint and were `/10`-scaled by audio's own `init_weights`
path during the original training run — irrelevant to conversion since the
converter is identity for all fusion keys, but noted for the inference porters.

---

## 3. Strict no-missing / no-extra key checks — FIXED ✓

`validate_coverage()` logic is correct (missing-from-input, missing-from-output,
extra-in-output all detected). Added tests that `convert_subsystem` **raises**
(not warns) on each mismatch class against both a tiny manifest and the real
2073-key manifest (`/tmp/verify_real_manifest.py` → `Strict coverage FAILED:
2070 manifest keys missing`).

### FINDING (fixed): validation silently skipped when no manifest
Before: `convert_subsystem` only validated when
`validate and subsystem == "dit" and manifest_path`. Calling the dit converter
with `validate=True` but **no** `manifest_path` silently wrote an unvalidated
checkpoint — a partial or extra-key file would slip through with no error. That
violates §5.2 *"assert no leftover/missing keys (strict)"* / *"fail loudly"*.

**Fix applied** (`tools/convert_ovi_to_mlx.py`, step 4): a missing manifest under
`validate=True` for the `dit` subsystem is now a hard `ValueError`. Callers must
pass `--manifest` or explicitly `--no-validate`. Pinned by
`TestValidationGapIsClosed::test_dit_validate_without_manifest_raises`. The
normal CLI is unaffected (`--manifest` defaults to `weights_manifest.json`).

---

## Lower-severity notes (not blocking)

- **Round-trip tolerance vs dtype:** the real checkpoint is all BF16; the
  converter loads via numpy as fp32 and saves fp32. `round_trip_validate` uses
  `1e-7`. Pure transpose is lossless so this is fine, but if a future change
  ever casts to bf16 on save, that threshold will (correctly) trip. Left as-is.
- **`build_name_map` is identity for all subsystems.** Fine for `dit` (validated
  against the manifest). When `video_vae`/`audio_vae`/`t5` MLX trees land with
  different attribute names, those subsystems currently have **no** strict
  coverage check (validation is gated on `subsystem == "dit"`). Flag for the
  per-subsystem converter tasks — not in scope for p0-7.
- `convert_tensor` returns the same array object for pass-through tensors (no
  copy). The review tests rely on this `is` identity as the strongest possible
  "untouched" assertion.

## Files

- **Edited:** `tools/convert_ovi_to_mlx.py` — fail-loud guard on missing manifest.
- **Added:** `tests/test_convert_review_p0_7.py` — 17 assertions (conv hand-check,
  modulation guard, fusion no-rescale, strict-coverage-raises, validation gap).

## Test result

`pytest tests/test_convert_ovi_to_mlx.py tests/test_convert_review_p0_7.py` →
**47 passed** (30 pre-existing + 17 added).
