# p1-1 RoPE numerical review (GPT-5.5)

Verdict: APPROVED for Gate 1a.

Measured maximum absolute error against the available PyTorch/oracle-equivalent references:

- Oracle `.npz` cross-check (`tests/test_rope_crosscheck.py` direct script): overall PASS; worst `rope_apply_*` max-abs-err = `4.76837158203125e-07`; worst frequency-table max-abs-err ≈ `2.980213342773652e-08`.
- Direct line-equivalent PyTorch complex implementation (CPU torch 2.6.0, pre-bf16 fp32 comparison, variable grids): video apply max-abs-err = `2.384185791015625e-07`; audio apply max-abs-err = `2.384185791015625e-07`; bf16-rounded outputs match exactly (`0.0` max-abs-err).

Both are comfortably below the Gate 1a target of `1e-4`.

## Files reviewed

- `mlx_ovi/rope.py`
- `ovi/modules/model.py` lines 37-45 (`rope_params`), 48-70 (`rope_apply_1d`), 72-100 (`rope_apply_3d`), 669-686 (`set_rope_params`)
- `tests/test_rope_crosscheck.py`
- `tests/test_rope_crosscheck_inline.py`
- `tests/test_rope_smoke.py`
- `mlx_port_docs/Ovi_MLX_port_plan.md` section 2.4

## Equivalence argument

The PyTorch reference constructs complex multipliers as:

```python
pos = torch.arange(max_seq_len)
freqs = 1.0 / torch.pow(theta, torch.arange(0, dim, 2).to(torch.float64).div(dim))
freqs = freqs_scaling * freqs
angles = torch.outer(pos, freqs)
freqs = torch.polar(torch.ones_like(angles), angles)
```

`torch.polar(1, theta)` is `cos(theta) + i sin(theta)`. For each interleaved input pair produced by:

```python
torch.view_as_complex(x.to(torch.float64).reshape(seq_len, n, -1, 2))
```

the real tensor stores a complex value `z = a + i b`, where `a` is the even/interleaved component and `b` is the following component. Multiplication by the PyTorch multiplier is:

```text
(a + i b) * (cos(theta) + i sin(theta))
  = (a*cos(theta) - b*sin(theta)) + i(a*sin(theta) + b*cos(theta))
```

`mlx_ovi/rope.py` implements exactly this formula in `rope_apply_3d` lines 243-250 and `rope_apply_1d` lines 302-311, then reassembles via the same interleaved `[real, imag]` ordering. The sign is therefore the same positive complex rotation direction as PyTorch; it is not the inverse rotation, and it is not a half-split RoPE convention.

## Dim split and ordering

For `d = dim // num_heads = 128`, the PyTorch reference in `WanModel.set_rope_params` builds video frequencies as:

```python
cat([
    rope_params(1024, d - 4*(d//6)),
    rope_params(1024, 2*(d//6)),
    rope_params(1024, 2*(d//6)),
], dim=1)
```

With `d//6 = 21`, the real band dimensions are exactly `[44, 42, 42]`, i.e. complex band dimensions `[22, 21, 21]`, and they sum to 128 real dimensions / 64 complex dimensions. `build_video_freqs()` implements this in `mlx_ovi/rope.py` lines 105-128 and `_check_band_split()` asserts it at import time on lines 336-349.

The 3D application split matches PyTorch `rope_apply_3d` line 77:

```python
[c - 2*(c//3), c//3, c//3] = [22, 21, 21]
```

The per-token expansion order also matches PyTorch lines 87-92:

1. F-varying band: `freqs[0][:f].view(f,1,1,-1).expand(f,h,w,-1)`
2. H-varying band: `freqs[1][:h].view(1,h,1,-1).expand(f,h,w,-1)`
3. W-varying band: `freqs[2][:w].view(1,1,w,-1).expand(f,h,w,-1)`
4. concatenate on the last dimension and reshape in row-major `(f,h,w)` order

The NumPy implementation uses `repeat`/`tile` in the same flattened order:

- F band: `np.repeat(cos0[:f], h*w, axis=0)`
- H band: `np.tile(np.repeat(cos1[:h], w, axis=0), (f, 1))`
- W band: `np.tile(cos2[:w], (f*h, 1))`

This reproduces the same token order as PyTorch's `reshape(seq_len, 1, -1)` for C-contiguous tensors.

For audio, `build_audio_freqs()` uses only the first `d - 4*(d//6) = 44` real dimensions / 22 complex dimensions and passes `freqs_scaling=0.19676`, matching `model.py` line 679 and the port plan section 2.4. `rope_apply_1d()` rotates only those first 22 complex dimensions and passes through the remaining 42 complex dimensions unchanged, matching PyTorch lines 60-62.

## Precision discipline

The angle/frequency table builder in `mlx_ovi/rope.py` uses `np.float64` for `pos`, `i_vals`, frequency exponentiation, scaling, and the outer product, then casts only the final cos/sin tables to `np.float32`. This matches the intended fp32 real-valued port while avoiding bf16 or fp32 loss during angle construction. The apply functions return `np.float32`; padding/passthrough sections remain unchanged. There is no accidental bf16 in `rope.py`.

The PyTorch reference itself returns bf16 from `rope_apply_1d/3d`, but Gate 1a is explicitly an fp32 parity gate for the MLX-side real arithmetic. I compared the implementation to a line-equivalent PyTorch complex implementation before bf16 rounding, and also checked that bf16-rounded outputs agree exactly in the sampled variable-grid case.

## Numerical evidence

### Requested command

Command run:

```bash
/workspace/ovi-mlx/.venv/bin/python -m pytest tests/test_rope_crosscheck.py tests/test_rope_smoke.py -v
```

Observed result: pytest imported/executed the script-style files during collection, but collected `0` pytest test functions and exited with code `5`. No assertion/import failure occurred; the nonzero exit is because the files are script-style checks rather than pytest-style `test_*` functions.

I therefore also ran the checks directly.

### Direct script checks

Command:

```bash
/workspace/ovi-mlx/.venv/bin/python tests/test_rope_crosscheck.py
```

Result summary:

```text
Overall: PASS
rope/audio/freq_table_imag: OK (max_abs_err=2.98e-08)
rope/audio/freq_table_real: OK (max_abs_err=2.98e-08)
rope/audio/rope_apply_1d/output: OK (max_abs_err=4.77e-07)
rope/video/freq_table_imag: OK (max_abs_err=2.98e-08)
rope/video/freq_table_real: OK (max_abs_err=2.98e-08)
rope/video/rope_apply_3d/output: OK (max_abs_err=4.77e-07)
PASS — all tensors within tolerances
```

Command:

```bash
/workspace/ovi-mlx/.venv/bin/python tests/test_rope_crosscheck_inline.py
```

Result summary:

```text
cross_check result: {'passed': True, 'results': {'rope/video/rope_apply_3d/output': {'max_abs_err': 4.76837158203125e-07, 'passed': True}, 'rope/audio/rope_apply_1d/output': {'max_abs_err': 4.76837158203125e-07, 'passed': True}, 'rope/video/freq_table_real': {'max_abs_err': 2.980010460618132e-08, 'passed': True}, 'rope/video/freq_table_imag': {'max_abs_err': 2.980213342773652e-08, 'passed': True}, 'rope/audio/freq_table_real': {'max_abs_err': 2.980201208035993e-08, 'passed': True}, 'rope/audio/freq_table_imag': {'max_abs_err': 2.9801618839364608e-08, 'passed': True}}}
cross_check PASSED
```

Command:

```bash
PYTHONPATH=/workspace/ovi-mlx /workspace/ovi-mlx/.venv/bin/python tests/test_rope_smoke.py
```

Result summary:

```text
Import OK — band split assertion passed
Video freqs: cos=(1024, 64), sin=(1024, 64)
Audio freqs: cos=(1024, 22), sin=(1024, 22)
Shape checks passed
3D RoPE: OK
1D RoPE: OK (passthrough verified)
Dispatcher: OK
All sanity checks passed!
```

### Direct PyTorch complex cross-check

I also wrote and ran an inline script that reimplemented the exact `model.py` formulas using CPU PyTorch complex tensors, but returned pre-bf16 fp32 for a stricter comparison. It used variable grids (`[[2,3,5], [1,4,4]]` for video and `[[37], [19]]` for audio) to check more than the fixed 8x8x8 / 512 oracle sample.

Result summary:

```text
band_dims_real [44, 42, 42] complex [22, 21, 21]
video_freq_real_max_abs 2.980010460618132e-08
video_freq_imag_max_abs 2.980213342773652e-08
audio_freq_real_max_abs 2.980201208035993e-08
audio_freq_imag_max_abs 2.9801618839364608e-08
video_apply_prebf16_max_abs 2.384185791015625e-07
video_apply_bf16_roundtrip_max_abs 0.0
audio_apply_prebf16_max_abs 2.384185791015625e-07
audio_apply_bf16_roundtrip_max_abs 0.0
padding_passthrough_video_max_abs 0.0
padding_passthrough_audio_s0_max_abs 0.0
padding_passthrough_audio_s1_max_abs 0.0
```

## Findings

No RoPE implementation bugs found.

One non-blocking test-harness issue: the requested pytest invocation exits code 5 because the files are script-style checks with top-level assertions and no collected pytest test functions. The checks themselves pass when run directly, and pytest collection did not expose an assertion failure. If this should become CI-gated, wrap the script bodies in actual pytest `test_*` functions and ensure `tests/test_rope_smoke.py` can import `mlx_ovi` consistently when executed directly (for direct execution I used `PYTHONPATH=/workspace/ovi-mlx`).

## Final verdict

APPROVED: `mlx_ovi/rope.py` is mathematically equivalent to the PyTorch complex RoPE reference for the reviewed paths, uses the correct video/audio dim splits and ordering, preserves fp32 angle/table discipline, and meets Gate 1a with measured fp32 max-abs-err `4.76837158203125e-07` against the available oracle output and `2.384185791015625e-07` against a direct variable-grid PyTorch complex cross-check.
