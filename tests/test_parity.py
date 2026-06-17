"""Unit tests for tools/parity.py — synthetic-array validation."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

# Inject tools/ onto sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.parity import (
    DEFAULT_THRESHOLDS,
    compare_arrays,
    compare_npz,
    cosine_similarity,
    load_npz,
    main,
    max_abs_err,
    psnr,
    waveform_corr,
)

# ── synthetic helpers ────────────────────────────────────────────────────────

@pytest.fixture
def rng():
    return np.random.default_rng(42)


def _npz(tmp_path: Path, **arrays: np.ndarray) -> Path:
    """Write a temp .npz file and return its path."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "test.npz"
    np.savez(path, **arrays)
    return path


# ── max_abs_err ────────────────────────────────────────────────────────────

class TestMaxAbsErr:
    def test_identical(self):
        a = np.array([1.0, 2.0, 3.0])
        assert max_abs_err(a, a) == 0.0

    def test_simple_diff(self):
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([1.0, 2.5, 3.0])
        assert max_abs_err(a, b) == 0.5

    def test_large_diff(self):
        a = np.zeros((10, 10))
        b = np.ones((10, 10))
        assert max_abs_err(a, b) == 1.0

    def test_negative_values(self):
        a = np.array([-5.0, 0.0, 5.0])
        b = np.array([-5.1, 0.0, 4.9])
        assert max_abs_err(a, b) == pytest.approx(0.1)

    def test_shape_mismatch(self):
        with pytest.raises(ValueError, match="shape mismatch"):
            max_abs_err(np.array([1, 2]), np.array([1, 2, 3]))

    def test_multidimensional(self, rng):
        a = rng.random((4, 16, 64)).astype(np.float32)
        b = a + 0.001 * rng.random(a.shape).astype(np.float32)
        assert 0 < max_abs_err(a, b) < 0.002


# ── cosine_similarity ──────────────────────────────────────────────────────

class TestCosineSimilarity:
    def test_identical(self):
        a = np.array([3.0, 4.0])
        assert cosine_similarity(a, a) == pytest.approx(1.0)

    def test_proportional(self):
        a = np.array([1.0, 2.0, 3.0])
        b = a * 5.0
        assert cosine_similarity(a, b) == pytest.approx(1.0)

    def test_orthogonal(self, rng):
        a = rng.random(100)
        b = rng.random(100)
        # Make b orthogonal to a
        b -= (np.dot(b, a) / np.dot(a, a)) * a
        assert cosine_similarity(a, b) == pytest.approx(0.0, abs=1e-10)

    def test_opposing(self):
        a = np.array([1.0, 2.0])
        b = np.array([-1.0, -2.0])
        assert cosine_similarity(a, b) == pytest.approx(-1.0)

    def test_zero_vector_a(self):
        a = np.zeros(10)
        b = np.ones(10)
        assert cosine_similarity(a, b) == 1.0

    def test_zero_vector_b(self):
        a = np.ones(10)
        b = np.zeros(10)
        assert cosine_similarity(a, b) == 1.0

    def test_both_zero(self):
        a = np.zeros(10)
        b = np.zeros(10)
        assert cosine_similarity(a, b) == 1.0

    def test_near_identical_float32(self, rng):
        a = rng.random((64, 128)).astype(np.float32)
        b = a + 1e-6 * rng.random(a.shape).astype(np.float32)
        assert cosine_similarity(a, b) > 0.9999

    def test_shape_mismatch(self):
        with pytest.raises(ValueError, match="shape mismatch"):
            cosine_similarity(np.array([1, 2]), np.array([1, 2, 3]))


# ── PSNR ──────────────────────────────────────────────────────────────────

class TestPSNR:
    def test_identical(self):
        a = np.random.default_rng(0).random(100)
        assert psnr(a, a) == float("inf")

    def test_noisy(self):
        a = np.ones(1000)
        b = a + 0.01  # small noise
        # data_range=1, mse=0.0001 → PSNR = 10*log10(1/0.0001) = 40
        assert psnr(a, b, data_range=1.0) == pytest.approx(40.0, rel=0.01)

    def test_max_psnr_finite_if_noisy(self):
        a = np.random.default_rng(1).random(100)
        b = a + 1e-6
        p = psnr(a, b)
        assert p > 60
        assert p != float("inf")

    def test_shape_mismatch(self):
        with pytest.raises(ValueError, match="shape mismatch"):
            psnr(np.array([1, 2]), np.array([1, 2, 3]))

    def test_data_range_default(self):
        a = np.array([0.0, 1.0, 2.0])
        b = np.array([0.0, 1.0, 2.0])
        assert psnr(a, b) == float("inf")

    def test_all_zeros_same(self):
        a = np.zeros(100)
        b = np.zeros(100)
        # data_range clamped to 1.0, mse ≈ 0 → inf
        assert psnr(a, b) == float("inf")

    def test_all_zeros_different_data_range(self):
        a = np.zeros(100)
        b = np.zeros(100)
        # Explicit data_range with non-zero signals
        p = psnr(a, b, data_range=1.0)
        assert p == float("inf")


# ── waveform_corr ─────────────────────────────────────────────────────────

class TestWaveformCorr:
    def test_identical(self):
        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        assert waveform_corr(a, a) == pytest.approx(1.0)

    def test_linear(self):
        a = np.array([1.0, 2.0, 3.0, 4.0])
        b = a * 3.0 + 7.0
        assert waveform_corr(a, b) == pytest.approx(1.0)

    def test_anti_correlated(self):
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([-1.0, -2.0, -3.0])
        assert waveform_corr(a, b) == pytest.approx(-1.0)

    def test_uncorrelated(self, rng):
        a = rng.random(1000)
        b = rng.random(1000)
        c = waveform_corr(a, b)
        assert abs(c) < 0.1  # should be near zero for random

    def test_near_identical_float32(self, rng):
        a = rng.random((128, 64)).astype(np.float32)
        b = a + 1e-6 * rng.random(a.shape).astype(np.float32)
        assert waveform_corr(a, b) > 0.9999

    def test_single_element(self):
        a = np.array([5.0])
        b = np.array([5.0])
        assert waveform_corr(a, b) == 1.0

    def test_single_element_different(self):
        a = np.array([5.0])
        b = np.array([3.0])
        assert waveform_corr(a, b) == 0.0

    def test_constant_signal(self):
        a = np.array([3.0, 3.0, 3.0, 3.0])
        b = np.array([3.0, 3.0, 3.0, 3.0])
        assert waveform_corr(a, b) == pytest.approx(1.0)

    def test_shape_mismatch(self):
        with pytest.raises(ValueError, match="shape mismatch"):
            waveform_corr(np.array([1, 2]), np.array([1, 2, 3]))


# ── load_npz ──────────────────────────────────────────────────────────────

class TestLoadNpz:
    def test_basic(self, tmp_path):
        path = _npz(tmp_path, x=np.array([1, 2]), y=np.array([3, 4]))
        data = load_npz(path)
        assert list(data.keys()) == ["x", "y"]
        np.testing.assert_array_equal(data["x"], [1, 2])
        np.testing.assert_array_equal(data["y"], [3, 4])

    def test_keys_sorted(self, tmp_path):
        path = _npz(tmp_path, c=np.array([1]), a=np.array([2]), b=np.array([3]))
        data = load_npz(path)
        assert list(data.keys()) == ["a", "b", "c"]

    def test_empty(self, tmp_path):
        path = _npz(tmp_path)
        data = load_npz(path)
        assert data == {}


# ── compare_arrays ────────────────────────────────────────────────────────

class TestCompareArrays:
    def test_all_pass(self):
        a = np.ones((10, 10))
        b = a + 1e-10
        result = compare_arrays(a, b, DEFAULT_THRESHOLDS)
        assert result["pass"] is True
        assert result["failures"] == []
        assert 0 <= result["max_abs_err"] <= 1e-5
        assert result["cosine_similarity"] > DEFAULT_THRESHOLDS["cosine_similarity"]
        assert result["psnr"] > DEFAULT_THRESHOLDS["psnr"]
        assert result["waveform_corr"] > DEFAULT_THRESHOLDS["waveform_corr"]

    def test_many_failures(self):
        a = np.ones(100)
        b = np.zeros(100)
        result = compare_arrays(a, b, DEFAULT_THRESHOLDS)
        assert result["pass"] is False
        assert "max_abs_err" in result["failures"]
        # cosine_similarity returns 1.0 for zero-vs-nonzero (by design — zero
        # vector is treated as perfectly similar), so it won't fail here.
        assert "psnr" in result["failures"]
        # waveform_corr: np.corrcoef of constant ones vs constant zeros
        # returns NaN (both are constant). Our wrapper treats NaN as 1.0
        # since both are constant → won't fail waveform_corr.
        assert len(result["failures"]) >= 1

    def test_loose_thresholds_pass(self):
        a = np.ones(100)
        b = np.zeros(100)
        loose = {"max_abs_err": 2.0, "cosine_similarity": -1.0, "psnr": -100.0, "waveform_corr": -1.0}
        result = compare_arrays(a, b, loose)
        assert result["pass"] is True

    def test_custom_data_range(self):
        a = np.array([0.0, 1.0])
        b = np.array([0.0, 1.0])
        result = compare_arrays(a, b, DEFAULT_THRESHOLDS, data_range=1.0)
        assert result["pass"] is True
        assert result["psnr"] == float("inf")

    def test_empty_array(self):
        a = np.array([])
        b = np.array([])
        result = compare_arrays(a, b, DEFAULT_THRESHOLDS)
        # Empty arrays: all metrics should be well-defined
        # max_abs_err: max of empty → 0.0
        # cosine_similarity: both zero → 1.0
        # psnr: 0 mse → inf
        # waveform_corr: size < 2 → returns 1.0
        assert result["max_abs_err"] == 0.0
        assert result["cosine_similarity"] == 1.0
        assert result["psnr"] == float("inf")
        assert result["waveform_corr"] == 1.0
        assert result["pass"] is True


# ── compare_npz ───────────────────────────────────────────────────────────

class TestCompareNpz:
    def test_two_identical_files(self, tmp_path):
        a = np.array([1.0, 2.0, 3.0])
        oracle_path = _npz(tmp_path / "oracle", weights=a)
        cand_path = _npz(tmp_path / "cand", weights=a)
        result = compare_npz(oracle_path, cand_path)
        assert result["overall_pass"] is True
        assert result["per_tensor"]["weights"]["pass"] is True

    def test_different_keys(self, tmp_path):
        path_a = _npz(tmp_path / "a", x=np.array([1]), y=np.array([2]))
        path_b = _npz(tmp_path / "b", x=np.array([1]), z=np.array([3]))
        result = compare_npz(path_a, path_b)
        assert result["oracle_only"] == ["y"]
        assert result["candidate_only"] == ["z"]
        # Only 'x' is compared
        assert len(result["per_tensor"]) == 1
        assert "x" in result["per_tensor"]
        assert result["per_tensor"]["x"]["pass"] is True

    def test_shape_mismatch(self, tmp_path):
        path_a = _npz(tmp_path / "a", w=np.array([1.0, 2.0]))
        path_b = _npz(tmp_path / "b", w=np.array([1.0, 2.0, 3.0]))
        result = compare_npz(path_a, path_b)
        assert result["overall_pass"] is False
        assert len(result["shape_mismatches"]) == 1
        assert "w" in result["per_tensor"]
        assert not result["per_tensor"]["w"]["pass"]
        assert result["per_tensor"]["w"]["failures"] == ["shape_mismatch"]

    def test_keys_subset(self, tmp_path):
        path_a = _npz(tmp_path / "a", x=np.array([1]), y=np.array([2]), z=np.array([3]))
        path_b = _npz(tmp_path / "b", x=np.array([1]), y=np.array([2]), z=np.array([3]))
        result = compare_npz(path_a, path_b, keys=["x", "y"])
        assert len(result["per_tensor"]) == 2
        assert result["overall_pass"] is True

    def test_failing_tensor(self, tmp_path):
        path_a = _npz(tmp_path / "a", w=np.ones((10, 10)))
        path_b = _npz(tmp_path / "b", w=np.zeros((10, 10)))
        result = compare_npz(path_a, path_b)
        assert result["overall_pass"] is False
        assert not result["per_tensor"]["w"]["pass"]

    def test_multiple_tensors_mixed(self, tmp_path):
        path_a = _npz(tmp_path / "a", good=np.ones(100), bad=np.ones(100))
        path_b = _npz(tmp_path / "b", good=np.ones(100), bad=np.zeros(100))
        result = compare_npz(path_a, path_b)
        assert result["overall_pass"] is False
        assert result["per_tensor"]["good"]["pass"] is True
        assert result["per_tensor"]["bad"]["pass"] is False

    def test_custom_thresholds(self, tmp_path):
        path_a = _npz(tmp_path / "a", w=np.array([1.0, 2.0, 3.0]))
        path_b = _npz(tmp_path / "b", w=np.array([1.0, 2.0, 3.1]))
        strict = {"max_abs_err": 0.05}
        result = compare_npz(path_a, path_b, thresholds=strict)
        assert result["overall_pass"] is False
        assert result["thresholds_used"]["max_abs_err"] == 0.05
        assert "max_abs_err" in result["per_tensor"]["w"]["failures"]

    def test_partial_thresholds(self, tmp_path):
        """When only a subset of thresholds is provided, missing ones get defaults."""
        path_a = _npz(tmp_path / "a", w=np.ones(100))
        path_b = _npz(tmp_path / "b", w=np.ones(100) + 1e-10)
        result = compare_npz(path_a, path_b, thresholds={"max_abs_err": 1e-5})
        # Defaults fill in for missing keys
        assert result["thresholds_used"]["cosine_similarity"] == DEFAULT_THRESHOLDS["cosine_similarity"]
        assert result["thresholds_used"]["psnr"] == DEFAULT_THRESHOLDS["psnr"]

    def test_different_dtypes(self, tmp_path):
        path_a = _npz(tmp_path / "a", w=np.array([1, 2, 3], dtype=np.int32))
        path_b = _npz(tmp_path / "b", w=np.array([1, 2, 3], dtype=np.float64))
        result = compare_npz(path_a, path_b)
        assert result["per_tensor"]["w"]["pass"] is True

    def test_scalar_arrays(self, tmp_path):
        path_a = _npz(tmp_path / "a", w=np.array(3.14))
        path_b = _npz(tmp_path / "b", w=np.array(3.14))
        result = compare_npz(path_a, path_b)
        assert result["per_tensor"]["w"]["pass"] is True

    def test_highdim_tensors(self, rng, tmp_path):
        a = rng.random((2, 3, 64, 128)).astype(np.float32)
        b = a + 1e-6 * rng.random(a.shape).astype(np.float32)
        path_a = _npz(tmp_path / "a", tensor=a)
        path_b = _npz(tmp_path / "b", tensor=b)
        result = compare_npz(path_a, path_b, thresholds={"max_abs_err": 1e-4})
        assert result["per_tensor"]["tensor"]["pass"] is True


# ── CLI ───────────────────────────────────────────────────────────────────

class TestCLI:
    def test_basic(self, tmp_path, capsys):
        path_a = _npz(tmp_path / "a", w=np.ones((10, 10)))
        path_b = _npz(tmp_path / "b", w=np.ones((10, 10)))
        exit_code = main([str(path_a), str(path_b)])
        captured = capsys.readouterr()
        assert exit_code == 0
        assert "PASS" in captured.out
        assert "w" in captured.out

    def test_fail(self, tmp_path, capsys):
        path_a = _npz(tmp_path / "a", w=np.ones(100))
        path_b = _npz(tmp_path / "b", w=np.zeros(100))
        exit_code = main([str(path_a), str(path_b)])
        assert exit_code == 1

    def test_json_output(self, tmp_path, capsys):
        path_a = _npz(tmp_path / "a", w=np.array([1.0, 2.0]))
        path_b = _npz(tmp_path / "b", w=np.array([1.0, 2.0]))
        exit_code = main([str(path_a), str(path_b), "--json"])
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert exit_code == 0
        assert data["overall_pass"] is True
        assert "w" in data["per_tensor"]

    def test_thresholds_file(self, tmp_path, capsys):
        thresh_path = tmp_path / "thresholds.json"
        thresh_path.write_text(json.dumps({"max_abs_err": 0.1}))
        path_a = _npz(tmp_path / "a", w=np.array([1.0, 2.0]))
        path_b = _npz(tmp_path / "b", w=np.array([1.0, 2.0]))  # identical, all passes
        exit_code = main([str(path_a), str(path_b), "-t", str(thresh_path)])
        assert exit_code == 0

    def test_thresholds_inline(self, tmp_path, capsys):
        path_a = _npz(tmp_path / "a", w=np.array([1.0, 2.0]))
        path_b = _npz(tmp_path / "b", w=np.array([1.05, 2.0]))
        exit_code = main([
            str(path_a), str(path_b),
            "--thresholds-json", '{"max_abs_err": 0.1, "cosine_similarity": 0.99, "psnr": 30.0}',
        ])
        assert exit_code == 0

    def test_keys_subset(self, tmp_path, capsys):
        path_a = _npz(tmp_path / "a", x=np.ones(10), y=np.ones(10))
        path_b = _npz(tmp_path / "b", x=np.ones(10), y=np.zeros(10))
        exit_code = main([str(path_a), str(path_b), "-k", "x"])
        captured = capsys.readouterr()
        assert exit_code == 0
        assert "x" in captured.out
        # "y" should not appear as a tensor key in the comparison table —
        # but "Parity" (the word in the header) contains 'y', so strip header
        output_lines = [l for l in captured.out.splitlines()
                        if not l.startswith("  OVI")]
        output_text = "\n".join(output_lines)
        assert "  y " not in output_text

    def test_missing_oracle_file(self, capsys):
        exit_code = main(["/nonexistent/a.npz", "/nonexistent/b.npz"])
        assert exit_code == 2

    def test_missing_candidate_file(self, tmp_path, capsys):
        path_a = _npz(tmp_path / "a", w=np.ones(10))
        exit_code = main([str(path_a), "/nonexistent/b.npz"])
        assert exit_code == 2

    def test_data_range_flag(self, tmp_path, capsys):
        path_a = _npz(tmp_path / "a", sig=np.array([0.0, 1.0]))
        path_b = _npz(tmp_path / "b", sig=np.array([0.0, 1.0]))
        exit_code = main([
            str(path_a), str(path_b),
            "--json",
            "--data-range", "1.0",
        ])
        assert exit_code == 0

    def test_shape_mismatch_json_output(self, tmp_path, capsys):
        path_a = _npz(tmp_path / "a", w=np.array([1.0, 2.0]))
        path_b = _npz(tmp_path / "b", w=np.array([1.0, 2.0, 3.0]))
        exit_code = main([str(path_a), str(path_b), "--json"])
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert exit_code == 1
        assert len(data["shape_mismatches"]) == 1
        assert not data["per_tensor"]["w"]["pass"]


# ── threshold edge cases ─────────────────────────────────────────────────

class TestThresholdEdgeCases:
    def test_partial_thresholds_omit_some_keys(self, tmp_path):
        """Thresholds dict may omit some metric keys — those get defaults."""
        path_a = _npz(tmp_path / "a", w=np.ones(100))
        path_b = _npz(tmp_path / "b", w=np.ones(100) + 1e-10)
        partial = {"max_abs_err": 1e-5}  # cos sim, psnr, corr get defaults
        result = compare_npz(path_a, path_b, thresholds=partial)
        assert "cosine_similarity" in result["thresholds_used"]
        assert result["overall_pass"] is True

    def test_extra_threshold_keys_ignored(self, tmp_path):
        path_a = _npz(tmp_path / "a", w=np.ones(10))
        path_b = _npz(tmp_path / "b", w=np.ones(10))
        result = compare_npz(
            path_a, path_b,
            thresholds={"max_abs_err": 1e-5, "bogus_key": 999.0},
        )
        assert result["overall_pass"] is True
