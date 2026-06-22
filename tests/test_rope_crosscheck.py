"""Cross-check rope.py numpy implementation against PT oracle .npz."""

import sys
import pathlib
import numpy as np

_PROJECT_ROOT = pathlib.Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(_PROJECT_ROOT))

from mlx_ovi.rope import (
    rope_params, build_video_freqs, build_audio_freqs,
    rope_apply_3d, rope_apply_1d,
)
from tools.parity import compare_npz, compare_arrays, DEFAULT_THRESHOLDS

seed = 0
rng = np.random.RandomState(seed)

# Re-run the exact same computation as pt_oracle.py _dump_rope_numpy
B, n, d = 1, 24, 128
f, h, w = 8, 8, 8
grid_3d = np.array([[f, h, w]], dtype=np.int64)
l = 512
grid_1d = np.array([[l]], dtype=np.int64)

x_3d = rng.randn(B, f*h*w + 8, n, d).astype(np.float32)
x_1d = rng.randn(B, l + 8, n, d).astype(np.float32)

video_cos, video_sin = build_video_freqs()
audio_cos, audio_sin = build_audio_freqs()

x_3d_out = rope_apply_3d(x_3d, grid_3d, (video_cos, video_sin))
x_1d_out = rope_apply_1d(x_1d, grid_1d, (audio_cos, audio_sin))

# Build freq tables for individual bands (matching oracle)
d6 = d // 6  # 21
band0_cos, band0_sin = rope_params(1024, d - 4*d6)
band1_cos, band1_sin = rope_params(1024, 2*d6)
band2_cos, band2_sin = rope_params(1024, 2*d6)

# Save candidate as .npz
candidate = {
    "seed": np.array(seed, dtype=np.int64),
    "rope/video/freq_table_real": video_cos.astype(np.float64),
    "rope/video/freq_table_imag": video_sin.astype(np.float64),
    "rope/audio/freq_table_real": audio_cos.astype(np.float64),
    "rope/audio/freq_table_imag": audio_sin.astype(np.float64),
    "rope/video/band0_freq_table_real": band0_cos.astype(np.float64),
    "rope/video/band0_freq_table_imag": band0_sin.astype(np.float64),
    "rope/video/band1_freq_table_real": band1_cos.astype(np.float64),
    "rope/video/band1_freq_table_imag": band1_sin.astype(np.float64),
    "rope/video/band2_freq_table_real": band2_cos.astype(np.float64),
    "rope/video/band2_freq_table_imag": band2_sin.astype(np.float64),
    "rope/video/rope_apply_3d/input": x_3d,
    "rope/video/rope_apply_3d/output": x_3d_out,
    "rope/video/rope_apply_3d/grid_sizes": grid_3d,
    "rope/audio/rope_apply_1d/input": x_1d,
    "rope/audio/rope_apply_1d/output": x_1d_out,
    "rope/audio/rope_apply_1d/grid_sizes": grid_1d,
}

candidate_path = str(_PROJECT_ROOT / "data" / "candidate_rope.npz")
np.savez_compressed(candidate_path, **candidate)
print(f"Saved candidate to {candidate_path}")

# Compare using parity.py
oracle_path = str(_PROJECT_ROOT / "data" / "oracle_rope_numpy.npz")
result = compare_npz(oracle_path, candidate_path)
print(f"\nOverall: {'PASS' if result['overall_pass'] else 'FAIL'}")

# Print per-tensor results
for key, res in sorted(result["per_tensor"].items()):
    if res.get("error"):
        print(f"  {key}: FAIL ({res['error']})")
    elif res["pass"]:
        print(f"  {key}: OK (max_abs_err={res['max_abs_err']:.2e})")
    else:
        print(f"  {key}: FAIL (max_abs_err={res['max_abs_err']:.2e}, failures={res['failures']})")

if result["shape_mismatches"]:
    print(f"\nShape mismatches: {result['shape_mismatches']}")
if result["oracle_only"]:
    print(f"\nOracle-only keys: {result['oracle_only']}")
if result["candidate_only"]:
    print(f"\nCandidate-only keys: {result['candidate_only']}")

if not result["overall_pass"]:
    print("\nFAIL — some tensors did not meet thresholds")
    sys.exit(1)
else:
    print("\nPASS — all tensors within tolerances")
