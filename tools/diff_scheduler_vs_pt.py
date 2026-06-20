#!/usr/bin/env python3
"""Diff MLX scheduler numpy outputs vs the PT golden sigma/timestep sequences.

This is the p5-2 review harness. The validation config (Ovi default for 720x720,
50 steps, shift=5.0, num_train_timesteps=1000) is exercised against both UniPC
and FlowMatchEulerDiscrete schedulers from the PT reference. Every difference
is reported; non-zero diffs are categorised into "shape / dtype / numeric" so
the review notes can name the exact remediation.

Run with the project venv:
    /workspace/ovi-mlx/.venv/bin/python tools/diff_scheduler_vs_pt.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/workspace/ovi-mlx")
sys.path.insert(0, str(ROOT))

from mlx_ovi.scheduler import (
    FlowMatchEulerDiscreteScheduler as MLXEuler,
    FlowUniPCMultistepScheduler as MLXUniPC,
    get_sampling_sigmas as mlx_get_sampling_sigmas,
)

ORACLE = np.load(ROOT / "tests" / "data" / "pt_scheduler_oracle.npz")


def _cmp(name: str, mlx: np.ndarray, pt: np.ndarray, *, exact: bool = False, atol: float = 1e-6):
    mlx = np.asarray(mlx)
    pt = np.asarray(pt)
    rec: dict = {"name": name, "ok": True, "notes": []}
    rec["mlx_shape"] = list(mlx.shape)
    rec["pt_shape"] = list(pt.shape)
    rec["mlx_dtype"] = str(mlx.dtype)
    rec["pt_dtype"] = str(pt.dtype)

    if mlx.shape != pt.shape:
        rec["ok"] = False
        rec["notes"].append(f"shape mismatch: mlx={mlx.shape} pt={pt.shape}")
        return rec

    if mlx.dtype != pt.dtype:
        rec["notes"].append(f"dtype mismatch (informational): mlx={mlx.dtype} pt={pt.dtype}")

    # Cast both to float64 for comparison (handles int vs float gracefully).
    a = mlx.astype(np.float64)
    b = pt.astype(np.float64)
    diff = np.abs(a - b)
    rec["max_abs_err"] = float(diff.max()) if diff.size else 0.0
    rec["mean_abs_err"] = float(diff.mean()) if diff.size else 0.0

    if exact:
        if not np.array_equal(mlx, pt):
            rec["ok"] = False
            rec["notes"].append("exact-equality required but failed")
    else:
        if not np.allclose(a, b, atol=atol, rtol=0):
            rec["ok"] = False
            rec["notes"].append(f"atol={atol} exceeded (max_abs_err={rec['max_abs_err']:.3e})")

    return rec


def diff_unipc_primary():
    s = MLXUniPC(num_train_timesteps=1000, shift=1.0, use_dynamic_shifting=False) if False else MLXUniPC(
        num_train_timesteps=1000, shift=1.0
    )
    s.set_timesteps(50, shift=5.0)
    results = []
    results.append(
        _cmp("UniPC sigmas (50 steps, shift=5)", s.sigmas, ORACLE["primary_unipc_sigmas"], atol=1e-6)
    )
    # PT yields int64; MLX yields float32 — compare value-wise and call out the dtype gap.
    results.append(
        _cmp(
            "UniPC timesteps (50 steps, shift=5)",
            s.timesteps,
            ORACLE["primary_unipc_timesteps_int64"],
            atol=1.0,  # PT casts to int64 (floor by truncation); MLX keeps float
        )
    )
    results.append(
        _cmp(
            "UniPC sigma_min (50 steps, shift=5)",
            np.array(s.sigma_min, dtype=np.float32),
            ORACLE["primary_unipc_sigma_min"],
            atol=1e-6,
        )
    )
    results.append(
        _cmp(
            "UniPC sigma_max (50 steps, shift=5)",
            np.array(s.sigma_max, dtype=np.float32),
            ORACLE["primary_unipc_sigma_max"],
            atol=1e-6,
        )
    )
    return results


def diff_unipc_parity():
    """4-step parity run (matches Tier-1 parity convention from §10)."""
    s = MLXUniPC(num_train_timesteps=1000, shift=1.0)
    s.set_timesteps(4, shift=5.0)
    return [
        _cmp("UniPC sigmas (4 steps, shift=5)", s.sigmas, ORACLE["parity_unipc_sigmas"], atol=1e-6),
        _cmp(
            "UniPC timesteps (4 steps, shift=5)",
            s.timesteps,
            ORACLE["parity_unipc_timesteps_int64"],
            atol=1.0,
        ),
    ]


def diff_euler():
    s = MLXEuler(num_train_timesteps=1000, shift=5.0)
    s.set_timesteps(num_inference_steps=50)
    return [
        _cmp("Euler sigmas (50 steps, shift=5)", s.sigmas, ORACLE["euler50_euler_sigmas"], atol=1e-6),
        _cmp(
            "Euler timesteps (50 steps, shift=5)",
            s.timesteps,
            ORACLE["euler50_euler_timesteps"],
            atol=1e-3,
        ),
    ]


def diff_shift1():
    """shift=1 should preserve the linear schedule exactly."""
    s = MLXUniPC(num_train_timesteps=1000, shift=1.0)
    s.set_timesteps(50, shift=1.0)
    return [
        _cmp("UniPC shift=1 sigmas", s.sigmas, ORACLE["shift1_unipc_sigmas"], atol=1e-6),
        _cmp(
            "UniPC shift=1 timesteps",
            s.timesteps,
            ORACLE["shift1_unipc_timesteps_int64"],
            atol=1.0,
        ),
    ]


def diff_sampling_sigmas():
    """get_sampling_sigmas helper (dpm++ entry point) — shift=5 and shift=1."""
    a = np.asarray(mlx_get_sampling_sigmas(50, shift=5.0), dtype=np.float32)
    b = ORACLE["ss_steps50_shift5_sampling_sigmas"]
    res = [_cmp("get_sampling_sigmas(50, shift=5)", a, b, atol=1e-6)]

    a = np.asarray(mlx_get_sampling_sigmas(50, shift=1.0), dtype=np.float32)
    b = ORACLE["ss_steps50_shift1_sampling_sigmas"]
    res.append(_cmp("get_sampling_sigmas(50, shift=1)", a, b, atol=1e-6))
    return res


def diff_slg_index():
    """SLG validates by *semantics*: when slg_layer == i, that single fusion
    block is skipped in the negative pass only.  No numerics are produced here
    — but we assert the PT reference and the MLX engine agree on the index
    formula.  The PT code is `if slg_layer > 0 and i == slg_layer: continue`.
    The MLX port must do the same in `mlx_ovi.fusion`.
    """
    import re

    fusion_py = (ROOT / "mlx_ovi" / "fusion.py").read_text()
    # Look for any "slg_layer" handling and check the formula.
    matches = re.findall(r"slg_layer[^\n]*", fusion_py)
    has_skip = any(
        ("i == slg_layer" in m or "i==slg_layer" in m or "== slg_layer" in m) for m in matches
    )
    has_guard = any(("slg_layer > 0" in m or "slg_layer>0" in m) for m in matches)
    return [
        {
            "name": "SLG semantics — i == slg_layer skip (negative pass only)",
            "ok": has_skip and has_guard,
            "notes": [
                f"found {len(matches)} slg_layer references in fusion.py",
                f"has 'i == slg_layer' branch: {has_skip}",
                f"has 'slg_layer > 0' guard: {has_guard}",
            ],
            "matches": matches[:8],
        }
    ]


def main():
    sections = {
        "UniPC primary (validation config)": diff_unipc_primary(),
        "UniPC parity (4-step)": diff_unipc_parity(),
        "FlowMatch Euler": diff_euler(),
        "UniPC shift=1 (linear)": diff_shift1(),
        "get_sampling_sigmas helper": diff_sampling_sigmas(),
        "SLG layer-skip semantics": diff_slg_index(),
    }

    print("=" * 78)
    print(" Scheduler numerics — MLX vs PT golden  (validation config)")
    print("=" * 78)
    total = 0
    failed = 0
    for section, rows in sections.items():
        print(f"\n[{section}]")
        for r in rows:
            total += 1
            status = "PASS" if r["ok"] else "FAIL"
            extra = ""
            if "max_abs_err" in r:
                extra = f"  (max_abs_err={r['max_abs_err']:.3e})"
            print(f"  {status:4s}  {r['name']}{extra}")
            for n in r.get("notes", []):
                print(f"          · {n}")
            if not r["ok"]:
                failed += 1

    print()
    print(f"{total - failed}/{total} checks passed, {failed} failed")
    out_path = ROOT / "tests" / "data" / "scheduler_diff_report.json"
    out_path.write_text(json.dumps(sections, indent=2, default=str))
    print(f"full JSON report → {out_path}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
