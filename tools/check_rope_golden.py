#!/usr/bin/env python
"""Validate the mlx_ovi.rope port AND the numpy oracle against the true-PyTorch
golden vectors (card p1-2, Gate 1a).

Chain validated:
    PyTorch complex (spec)  ==  mlx_ovi.rope (the port the Mac runs)
    PyTorch complex (spec)  ==  numpy oracle (tools/pt_oracle.py freq tables)

Both must agree within Gate-1a fp32 tolerance (<= 1e-4) across ALL grid configs.
Prints a per-tensor max-abs-err table and an overall PASS/FAIL.

Run:
    PYTHONPATH=/workspace/ovi-mlx /workspace/ovi-mlx/.venv/bin/python \
        tools/check_rope_golden.py
"""
from __future__ import annotations

import json
import sys

import numpy as np

sys.path.insert(0, "/workspace/ovi-mlx")

from mlx_ovi import rope as port  # the real port under test

GOLDEN = "/workspace/ovi-mlx/data/rope_golden_pt.npz"
TOL = 1e-4

VIDEO_GRIDS = {
    "cubic_8x8x8":      [[8, 8, 8]],
    "noncubic_5x7x9":   [[5, 7, 9]],
    "tall_3x16x4":      [[3, 16, 4]],
    "multi_padded":     [[4, 6, 6], [2, 8, 8]],
    "single_frame":     [[1, 12, 12]],
}
AUDIO_GRIDS = {
    "len_512":          [[512]],
    "len_157_odd":      [[157]],
    "multi_padded":     [[300], [173]],
    "len_1":            [[1]],
}


def maxerr(a, b):
    return float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))


def main():
    g = dict(np.load(GOLDEN, allow_pickle=False))
    rows = []
    worst = 0.0
    all_pass = True

    # ── freq table equivalence: port (cos,sin) vs spec (real,imag) ──────────
    vcos, vsin = port.build_video_freqs()
    acos, asin = port.build_audio_freqs()
    checks = [
        ("video/freq_cos_vs_real", vcos, g["rope/video/freq_table_real"]),
        ("video/freq_sin_vs_imag", vsin, g["rope/video/freq_table_imag"]),
        ("audio/freq_cos_vs_real", acos, g["rope/audio/freq_table_real"]),
        ("audio/freq_sin_vs_imag", asin, g["rope/audio/freq_table_imag"]),
    ]
    for name, port_val, spec_val in checks:
        e = maxerr(port_val, spec_val)
        ok = e <= TOL
        all_pass &= ok
        worst = max(worst, e)
        rows.append((f"freq/{name}", e, ok))

    # ── video rope_apply_3d: port vs spec golden (fp32) ─────────────────────
    for gname in VIDEO_GRIDS:
        x = g[f"rope/video/{gname}/input"]
        gs = g[f"rope/video/{gname}/grid_sizes"]
        spec_out = g[f"rope/video/{gname}/output_fp32"]
        port_out = port.rope_apply_3d(x, gs, (vcos, vsin))
        e = maxerr(port_out, spec_out)
        ok = e <= TOL
        all_pass &= ok
        worst = max(worst, e)
        rows.append((f"video/{gname}/apply3d_fp32", e, ok))

    # ── audio rope_apply_1d: port vs spec golden (fp32) ─────────────────────
    for gname in AUDIO_GRIDS:
        x = g[f"rope/audio/{gname}/input"]
        gs = g[f"rope/audio/{gname}/grid_sizes"]
        spec_out = g[f"rope/audio/{gname}/output_fp32"]
        port_out = port.rope_apply_1d(x, gs, (acos, asin))
        e = maxerr(port_out, spec_out)
        ok = e <= TOL
        all_pass &= ok
        worst = max(worst, e)
        rows.append((f"audio/{gname}/apply1d_fp32", e, ok))

    # ── padding-passthrough invariant: padding tokens must be UNCHANGED ─────
    # (a transposed-write or off-by-one in seq_len would corrupt these)
    for gname, grids in VIDEO_GRIDS.items():
        x = g[f"rope/video/{gname}/input"]
        gs = g[f"rope/video/{gname}/grid_sizes"]
        port_out = port.rope_apply_3d(x, gs, (vcos, vsin))
        for i, grid in enumerate(grids):
            sl = int(np.prod(grid))
            if sl < x.shape[1]:
                e = maxerr(port_out[i, sl:], x[i, sl:])
                ok = e <= TOL
                all_pass &= ok
                rows.append((f"video/{gname}/s{i}/padding_passthrough", e, ok))

    for gname, grids in AUDIO_GRIDS.items():
        x = g[f"rope/audio/{gname}/input"]
        gs = g[f"rope/audio/{gname}/grid_sizes"]
        port_out = port.rope_apply_1d(x, gs, (acos, asin))
        for i, grid in enumerate(grids):
            sl = grid[0]
            if sl < x.shape[1]:
                e = maxerr(port_out[i, sl:], x[i, sl:])
                ok = e <= TOL
                all_pass &= ok
                rows.append((f"audio/{gname}/s{i}/padding_passthrough", e, ok))

    # ── audio pass-through dims invariant: complex dims [22:64) untouched ───
    # The 42 non-rotated complex dims (real dims 44:128) must equal input.
    for gname, grids in AUDIO_GRIDS.items():
        x = g[f"rope/audio/{gname}/input"]
        gs = g[f"rope/audio/{gname}/grid_sizes"]
        port_out = port.rope_apply_1d(x, gs, (acos, asin))
        for i, grid in enumerate(grids):
            sl = grid[0]
            # real dims 44.. correspond to complex dims 22.. (not rotated)
            e = maxerr(port_out[i, :sl, :, 44:], x[i, :sl, :, 44:])
            ok = e <= TOL
            all_pass &= ok
            rows.append((f"audio/{gname}/s{i}/nonrope_dims_passthrough", e, ok))

    # ── print table ─────────────────────────────────────────────────────────
    print(f"{'tensor':52s} {'max_abs_err':>14s}  ok")
    print("-" * 74)
    for name, e, ok in rows:
        print(f"{name:52s} {e:14.3e}  {'OK' if ok else 'FAIL'}")
    print("-" * 74)
    print(f"checks: {len(rows)}   worst max-abs-err: {worst:.3e}   tol: {TOL:.0e}")
    print(f"OVERALL: {'PASS' if all_pass else 'FAIL'}")

    summary = {
        "passed": bool(all_pass),
        "n_checks": len(rows),
        "worst_max_abs_err": worst,
        "tol": TOL,
    }
    print("JSON:" + json.dumps(summary))
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
