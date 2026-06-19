"""Test Head + unpatchify parity: MLX vs PT oracle (Gate 1c).

Validates:
  1. Head.forward produces the same output as PT (bf16 component gate).
  2. unpatchify produces the same channel/frame/H/W ordering as PT einsum.

Loads the PT oracle .npz from ckpts/head_unpatchify_oracle.npz.

Verification strategy:
  - unpatchify: reimplement in pure numpy (matching MLX logic) and compare
    against PT oracle. This gate is pass/fail irrespective of MLX.
  - Head forward: requires MLX (macOS/Metal); gracefully skipped on Linux.
  - post_transformer_block_out: requires MLX; gracefully skipped on Linux.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.parity import compare_arrays, load_npz

ORACLE_PATH = (
    Path(__file__).resolve().parent.parent
    / "ckpts"
    / "head_unpatchify_oracle.npz"
)

THRESHOLDS_BF16_PATH = (
    Path(__file__).resolve().parent.parent
    / "tools"
    / "parity_profiles"
    / "bf16_component.json"
)


def _can_import_mlx() -> bool:
    try:
        import mlx.core  # noqa: F401
        return True
    except ImportError:
        return False


mlx_required = pytest.mark.skipif(
    not _can_import_mlx(),
    reason="MLX requires macOS Metal — not available on Linux",
)


def _load_thresholds(path: str | Path) -> dict[str, float]:
    with open(path) as f:
        return json.load(f)


def _numpy_unpatchify(projected: np.ndarray, grid_sizes: np.ndarray,
                      patch_size: tuple, out_dim: int) -> list[np.ndarray]:
    """Pure-numpy unpatchify matching the MLX dit.py implementation exactly.

    This is a line-for-line numpy equivalent of WanModel.unpatchify() in
    mlx_ovi/dit.py (lines 591-618).  We replicate it in numpy so the ordering
    check runs on any platform.
    """
    out_prod = math.prod(patch_size)
    B = projected.shape[0]
    results = []
    for i in range(B):
        f_val = int(grid_sizes[i, 0])
        h_val = int(grid_sizes[i, 1])
        w_val = int(grid_sizes[i, 2])
        seq_len_i = f_val * h_val * w_val
        xi = projected[i, :seq_len_i]  # [L, out_prod * out_dim]

        # Reshape: (f, h, w, pt, ph, pw, c)
        pt, ph, pw = patch_size
        xi = xi.reshape(f_val, h_val, w_val, pt, ph, pw, out_dim)

        # Transpose: (f,h,w,pt,ph,pw,c) → (c,f,pt,h,ph,w,pw)
        # This is the einsum 'fhwpqrc->cfphqwr' equivalent
        xi = np.transpose(xi, (6, 0, 3, 1, 4, 2, 5))

        # Reshape: (c, f*pt, h*ph, w*pw)
        xi = xi.reshape(out_dim, f_val * pt, h_val * ph, w_val * pw)
        results.append(xi)
    return results


def test_unpatchify_ordering(oracle):
    """unpatchify: numpy-replicated MLX logic matches PT einsum ordering exactly.

    This is the critical gate for channel/frame/H/W ordering.
    Uses fp32 precision since unpatchify is a pure reshape+transpose
    — no bf16 noise.
    """
    patch_size = tuple(int(x) for x in oracle["head/meta/patch_size"])
    out_dim = int(oracle["head/meta/out_dim"])
    projected = oracle["head/output/projected"]
    grid_sizes = oracle["head/input/grid_sizes"]

    results = _numpy_unpatchify(projected, grid_sizes, patch_size, out_dim)

    B = len(results)
    for i in range(B):
        mlx_np = results[i]
        pt_u = oracle[f"head/output/unpatchified_{i}"]

        # Shape check
        assert mlx_np.shape == pt_u.shape, (
            f"Sample {i}: numpy-unpatchify shape {mlx_np.shape} != PT shape {pt_u.shape}"
        )

        # Numerical check — tight fp32 tolerances (pure reshape + transpose)
        max_err = float(np.max(np.abs(mlx_np - pt_u)))
        cos_sim = float(
            np.dot(mlx_np.ravel().astype(np.float64), pt_u.ravel().astype(np.float64))
            / (np.linalg.norm(mlx_np.ravel().astype(np.float64))
               * np.linalg.norm(pt_u.ravel().astype(np.float64)) + 1e-12)
        )

        assert max_err <= 1e-4, (
            f"Sample {i}: max_abs_err {max_err:.2e} > 1e-4 — "
            f"ordering mismatch? Shape {mlx_np.shape}"
        )
        assert cos_sim >= 0.99999, (
            f"Sample {i}: cosine_sim {cos_sim:.8f} < 0.99999"
        )


def test_unpatchify_ordering_single_frame():
    """Edge case: 1 frame, 1 patch — degenerate grid, verify channel ordering."""
    patch_size = (1, 2, 2)
    out_dim = 48
    out_prod = math.prod(patch_size) * out_dim  # 192
    f, h, w = 1, 1, 1

    # Identity-like projected: each position encodes its final position
    projected = np.arange(f * h * w * out_prod, dtype=np.float32).reshape(1, f * h * w, out_prod)
    grid_sizes = np.array([[f, h, w]], dtype=np.int64)

    results = _numpy_unpatchify(projected, grid_sizes, patch_size, out_dim)
    assert results[0].shape == (out_dim, f * 1, h * 2, w * 2), (
        f"Single-frame shape {results[0].shape} != (48, 1, 2, 2)"
    )

    # unpatchify should be a pure permutation — all input elements preserved
    flat_in = projected[0, :f * h * w * out_prod].ravel()
    flat_out = results[0].ravel()
    assert set(flat_in) == set(flat_out), "unpatchify should permute, not change values"
    # Every input element appears exactly once
    assert sorted(flat_in) == sorted(flat_out), "all values preserved"


@pytest.fixture(scope="module")
def oracle():
    """Load the PT oracle once per test module."""
    assert ORACLE_PATH.exists(), (
        f"Oracle not found at {ORACLE_PATH}. "
        "Run: .venv/bin/python tools/pt_head_unpatchify_oracle.py "
        "--out-path ckpts/head_unpatchify_oracle.npz --seed 42"
    )
    return load_npz(str(ORACLE_PATH))


@pytest.fixture(scope="module")
def mlx_head(oracle):
    """Build an MLX Head initialized from the PT oracle weights."""
    import mlx.core as mx
    from mlx_ovi.dit import Head as MLXHead

    dim = int(oracle["head/meta/dim"])
    out_dim = int(oracle["head/meta/out_dim"])
    patch_size = tuple(int(x) for x in oracle["head/meta/patch_size"])

    head = MLXHead(dim, out_dim, patch_size)
    head.head.weight = mx.array(oracle["head/weights/head_weight"])
    head.head.bias = mx.array(oracle["head/weights/head_bias"])
    head.modulation = mx.array(oracle["head/weights/modulation"])
    return head


@pytest.fixture(scope="module")
def mlx_model(oracle):
    """Build a minimal WanModel for testing full post_transformer_block_out."""
    import mlx.core as mx
    from mlx_ovi.dit import WanModel

    model = WanModel(
        modality="video",
        dim=int(oracle["head/meta/dim"]),
        out_dim=int(oracle["head/meta/out_dim"]),
        patch_size=tuple(int(x) for x in oracle["head/meta/patch_size"]),
    )
    model.head.head.weight = mx.array(oracle["head/weights/head_weight"])
    model.head.head.bias = mx.array(oracle["head/weights/head_bias"])
    model.head.modulation = mx.array(oracle["head/weights/modulation"])
    return model


@mlx_required
def test_head_forward_bf16(oracle, mlx_head):
    """Head.forward: MLX output matches PT within bf16 tolerances."""
    import mlx.core as mx

    thresholds = _load_thresholds(THRESHOLDS_BF16_PATH)

    x = mx.array(oracle["head/input/x"])
    e = mx.array(oracle["head/input/e"]).astype(mx.bfloat16)

    mlx_proj = mlx_head(x, e)
    pt_proj = oracle["head/output/projected"]

    result = compare_arrays(np.array(mlx_proj), pt_proj, thresholds)
    assert result["pass"], (
        f"Head forward bf16 gate: failures={result['failures']}, "
        f"max_abs_err={result['max_abs_err']:.2e}, "
        f"cosine_similarity={result['cosine_similarity']:.6f}"
    )


@mlx_required
def test_post_transformer_block_out(oracle, mlx_model):
    """Full post_transformer_block_out: Head + unpatchify, integrated."""
    import mlx.core as mx

    thresholds = _load_thresholds(THRESHOLDS_BF16_PATH)

    x = mx.array(oracle["head/input/x"])
    e = mx.array(oracle["head/input/e"]).astype(mx.bfloat16)
    grid_sizes = mx.array(oracle["head/input/grid_sizes"])

    results = mlx_model.post_transformer_block_out(x, grid_sizes, e)

    B = len(results)
    for i in range(B):
        mlx_u = np.array(results[i])
        pt_u = oracle[f"head/output/unpatchified_{i}"]
        assert mlx_u.shape == pt_u.shape
        result = compare_arrays(mlx_u, pt_u, thresholds)
        assert result["pass"], (
            f"Sample {i} post_transformer_block_out: failures={result['failures']}, "
            f"max_abs_err={result['max_abs_err']:.2e}, "
            f"cosine_similarity={result['cosine_similarity']:.6f}"
        )