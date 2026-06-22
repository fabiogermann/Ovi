#!/usr/bin/env python3
"""parity.py — Pure-numpy comparator for OVI MLX port validation.

Loads two .npz dumps (PT oracle vs MLX-produced) and reports per-tensor
metrics against configurable thresholds. No MLX dependency.

Metrics computed per shared key:
  - max_abs_err:       maximum absolute element-wise difference
  - cosine_similarity:  cosine of the angle between flattened tensors
  - psnr:              peak signal-to-noise ratio in dB
  - waveform_corr:     Pearson correlation coefficient (waveform shape match)

Exit code 0 if all tensors pass all thresholds; exit code 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

# ── default thresholds (tuned for float32 parity) ────────────────────────────
DEFAULT_THRESHOLDS: dict[str, float] = {
    "max_abs_err": 1e-5,
    "cosine_similarity": 0.9999,
    "psnr": 60.0,
    "waveform_corr": 0.9999,
}


# ── helpers ──────────────────────────────────────────────────────────────────

def load_npz(path: str | Path) -> dict[str, np.ndarray]:
    """Load a .npz file and return a dict of array-name → array.

    allow_pickle=True is required to handle object-dtype arrays (e.g.
    text_embed/prompts) that may be stored in oracle NPZs. Non-numeric
    arrays are filtered out during comparison by _is_numeric().
    """
    with np.load(path, allow_pickle=True) as data:
        return {key: data[key] for key in sorted(data.files)}


def _flatten(arr: np.ndarray) -> np.ndarray:
    """Flatten array to 1-D float64 for stable metric computation."""
    return np.asarray(arr, dtype=np.float64).ravel()


# ── metric functions ─────────────────────────────────────────────────────────

def max_abs_err(a: np.ndarray, b: np.ndarray) -> float:
    """Maximum absolute element-wise difference between a and b."""
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    fa = _flatten(a)
    fb = _flatten(b)
    if fa.size == 0:
        return 0.0
    return float(np.max(np.abs(fa - fb)))


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between flattened a and b.

    Returns 1.0 when a and b are proportional (or both all-zeros).
    """
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    fa = _flatten(a)
    fb = _flatten(b)
    na = float(np.linalg.norm(fa))
    nb = float(np.linalg.norm(fb))
    if na < 1e-30 or nb < 1e-30:
        # Both zero (or near-zero) vectors → perfectly similar
        return 1.0
    dot = float(np.dot(fa, fb))
    return dot / (na * nb)


def psnr(a: np.ndarray, b: np.ndarray, data_range: float | None = None) -> float:
    """Peak signal-to-noise ratio (dB) between a and b.

    data_range is max_val - min_val.  If None, defaults to max(|a|, |b|)
    clamped to at least 1.0 to avoid -inf on all-zero signals.
    """
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    fa = _flatten(a)
    fb = _flatten(b)
    if fa.size == 0:
        return float("inf")
    mse = float(np.mean((fa - fb) ** 2))
    if mse < 1e-30:
        return float("inf")
    if data_range is None:
        fa_abs_max = float(np.max(np.abs(fa))) if fa.size > 0 else 0.0
        fb_abs_max = float(np.max(np.abs(fb))) if fb.size > 0 else 0.0
        data_range = max(fa_abs_max, fb_abs_max, 1.0)
    if data_range <= 0:
        return float("inf")
    return float(20.0 * np.log10(data_range) - 10.0 * np.log10(mse))


def waveform_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation coefficient between flattened a and b.

    Measures waveform shape similarity [−1, 1]; 1.0 = perfect match.
    Returns 1.0 when both signals have zero variance (constant signals).
    """
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    fa = _flatten(a)
    fb = _flatten(b)
    if fa.size < 2:
        return float(fa[0] == fb[0]) if fa.size == 1 else 1.0
    # Avoid overflow via float64
    fa = np.asarray(fa, dtype=np.float64)
    fb = np.asarray(fb, dtype=np.float64)
    cc = np.corrcoef(fa, fb)[0, 1]
    if np.isnan(cc):
        # Both are constant signals → perfect correlation
        return 1.0
    return float(cc)


# ── comparator ───────────────────────────────────────────────────────────────

def compare_arrays(
    a: np.ndarray,
    b: np.ndarray,
    thresholds: dict[str, float],
    *,
    data_range: float | None = None,
) -> dict[str, Any]:
    """Compute all metrics for a pair of arrays and check against thresholds.

    Returns a dict with keys matching METRIC_NAMES plus ``pass`` (bool) and
    ``failures`` (list of failed metric names).
    """
    metrics: dict[str, float] = {
        "max_abs_err": max_abs_err(a, b),
        "cosine_similarity": cosine_similarity(a, b),
        "psnr": psnr(a, b, data_range),
        "waveform_corr": waveform_corr(a, b),
    }

    failures: list[str] = []
    for name, value in metrics.items():
        limit = thresholds.get(name)
        if limit is None:
            continue
        # For max_abs_err, value must be ≤ limit (lower is better)
        # For cosine_similarity, waveform_corr, value must be ≥ limit (higher is better)
        # For PSNR, value must be ≥ limit (higher is better)
        if name == "max_abs_err":
            if value > limit:
                failures.append(name)
        else:
            if value < limit:
                failures.append(name)

    return {
        **metrics,
        "pass": len(failures) == 0,
        "failures": failures,
    }


def _is_numeric(arr: np.ndarray) -> bool:
    """Return True if the array dtype is numeric (int, float, complex)."""
    return np.issubdtype(arr.dtype, np.number)


def compare_npz(
    oracle_path: str | Path,
    candidate_path: str | Path,
    thresholds: dict[str, float] | None = None,
    *,
    keys: list[str] | None = None,
    data_range: float | None = None,
) -> dict[str, Any]:
    """Compare two .npz files tensor-by-tensor.

    Parameters
    ----------
    oracle_path : str | Path
        Path to the PT oracle .npz (ground truth).
    candidate_path : str | Path
        Path to the MLX-produced .npz.
    thresholds : dict[str, float], optional
        Per-metric tolerance thresholds.  Defaults to DEFAULT_THRESHOLDS.
    keys : list[str], optional
        Subset of tensor keys to compare.  If None, compares all common keys.
    data_range : float, optional
        Explicit data_range for PSNR; auto-detected if omitted.

    Returns
    -------
    dict
        ``overall_pass`` (bool) — True if all tensors pass all thresholds.
        ``per_tensor`` (dict) — key → result dict from compare_arrays().
        ``shape_mismatches`` (list[str]) — keys with differing shapes.
        ``oracle_only`` (list[str]) — keys only in oracle.
        ``candidate_only`` (list[str]) — keys only in candidate.
    """
    # Merge provided thresholds with defaults.
    # If a threshold is explicitly set to None, it disables that metric.
    merged = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        merged.update(thresholds)
    # Remove disabled metrics (None values) after merge
    thresholds = {k: v for k, v in merged.items() if v is not None}
    oracle = load_npz(oracle_path)
    candidate = load_npz(candidate_path)

    if keys is None:
        keys = sorted(set(oracle) & set(candidate))

    oracle_only = sorted(set(oracle) - set(candidate))
    candidate_only = sorted(set(candidate) - set(oracle))

    per_tensor: dict[str, Any] = {}
    shape_mismatches: list[str] = []
    overall_pass = True
    meta_keys: list[str] = []

    for key in keys:
        a = oracle[key]
        b = candidate[key]

        # Skip non-numeric (metadata) arrays
        if not _is_numeric(a) or not _is_numeric(b):
            meta_keys.append(key)
            continue
        if a.shape != b.shape:
            shape_mismatches.append(f"{key}: {a.shape} vs {b.shape}")
            per_tensor[key] = {
                "max_abs_err": None,
                "cosine_similarity": None,
                "psnr": None,
                "waveform_corr": None,
                "pass": False,
                "failures": ["shape_mismatch"],
                "error": f"shape mismatch: {a.shape} vs {b.shape}",
            }
            overall_pass = False
            continue

        result = compare_arrays(a, b, thresholds, data_range=data_range)
        per_tensor[key] = result
        if not result["pass"]:
            overall_pass = False

    return {
        "overall_pass": overall_pass and len(shape_mismatches) == 0,
        "per_tensor": per_tensor,
        "shape_mismatches": shape_mismatches,
        "oracle_only": oracle_only,
        "candidate_only": candidate_only,
        "meta_keys": meta_keys,
        "thresholds_used": thresholds,
    }


# ── CLI ──────────────────────────────────────────────────────────────────────

def _format_result(comparison: dict[str, Any]) -> str:
    """Format comparison result as a human-readable string."""
    lines: list[str] = []
    overall = "PASS" if comparison["overall_pass"] else "FAIL"

    lines.append("=" * 72)
    lines.append(f"  OVI Parity Check — {overall}")
    lines.append("=" * 72)
    lines.append(f"  Thresholds: {json.dumps(comparison['thresholds_used'])}")
    lines.append("")

    header = f"  {'Tensor':<30s} {'max(|err|)':>12s} {'cos sim':>10s} {'PSNR':>10s} {'corr':>10s}  STATUS"
    lines.append(header)
    lines.append("  " + "-" * (len(header) - 2))

    for key, res in comparison["per_tensor"].items():
        if res.get("error"):
            status = "FAIL (shape)"
            metric_str = "          N/A       N/A        N/A        N/A"
        else:
            status = "  OK" if res["pass"] else "FAIL"
            metric_str = (
                f"  {res['max_abs_err']:10.2e}"
                f"  {res['cosine_similarity']:8.6f}"
                f"  {res['psnr']:8.2f}"
                f"  {res['waveform_corr']:8.6f}"
            )
        lines.append(f"  {key:<30s}{metric_str}  {status}")

    lines.append("")

    # Summary of issues
    if comparison["shape_mismatches"]:
        lines.append("  Shape mismatches:")
        for sm in comparison["shape_mismatches"]:
            lines.append(f"    - {sm}")
    if comparison["oracle_only"]:
        lines.append(f"  Keys only in oracle: {comparison['oracle_only']}")
    if comparison["candidate_only"]:
        lines.append(f"  Keys only in candidate: {comparison['candidate_only']}")

    failed_keys = [
        k for k, v in comparison["per_tensor"].items() if not v["pass"]
    ]
    if failed_keys:
        lines.append(f"\n  Failed tensors: {failed_keys}")
    else:
        lines.append("\n  All tensors passed.")

    lines.append("=" * 72)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare two .npz dumps (PT oracle vs MLX-produced) "
        "with configurable tolerance gates.",
    )
    parser.add_argument(
        "oracle",
        type=Path,
        help="Path to the PT oracle .npz (ground truth).",
    )
    parser.add_argument(
        "candidate",
        type=Path,
        help="Path to the MLX-produced .npz.",
    )
    parser.add_argument(
        "-t", "--thresholds",
        type=Path,
        default=None,
        help="JSON file with per-metric thresholds.  Keys: max_abs_err, "
        "cosine_similarity, psnr, waveform_corr.",
    )
    parser.add_argument(
        "--thresholds-json",
        type=str,
        default=None,
        help="Inline JSON thresholds string (overrides --thresholds file).",
    )
    parser.add_argument(
        "-k", "--keys",
        nargs="*",
        default=None,
        help="Specific tensor keys to compare (default: all common keys).",
    )
    parser.add_argument(
        "--data-range",
        type=float,
        default=None,
        help="Explicit data range for PSNR (default: auto-detect).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Output JSON instead of human-readable table.",
    )
    args = parser.parse_args(argv)

    # Resolve thresholds
    # Start with defaults; profile can override (including setting a metric to null
    # to disable it — null values are preserved so compare_npz can strip them).
    thresholds: dict = dict(DEFAULT_THRESHOLDS)
    if args.thresholds:
        with open(args.thresholds) as f:
            file_thresholds = json.load(f)
        thresholds.update(file_thresholds)
    if args.thresholds_json:
        inline = json.loads(args.thresholds_json)
        thresholds.update(inline)

    # Validate inputs exist
    if not args.oracle.is_file():
        print(f"ERROR: oracle file not found: {args.oracle}", file=sys.stderr)
        return 2
    if not args.candidate.is_file():
        print(f"ERROR: candidate file not found: {args.candidate}", file=sys.stderr)
        return 2

    comparison = compare_npz(
        args.oracle,
        args.candidate,
        thresholds=thresholds,
        keys=args.keys,
        data_range=args.data_range,
    )

    if args.json:
        print(json.dumps(comparison, indent=2, default=str))
    else:
        print(_format_result(comparison))

    return 0 if comparison["overall_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
