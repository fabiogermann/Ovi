"""Tests for tools/convert_ovi_to_mlx.py — PT→MLX weight converter.

Tests the core conversion logic with small representative tensors:
  - Conv3d weight permute (O,I,D,H,W) → (O,D,H,W,I)
  - Conv1d weight permute (O,I,K) → (O,K,I)
  - Round-trip: PT → convert → MLX → reverse-permute → compare
  - Name mapping (identity for dit subsystem)
  - Strict key coverage validation
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

# Make tools/ importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.convert_ovi_to_mlx import (
    permute_conv3d,
    unpermute_conv3d,
    permute_conv1d,
    unpermute_conv1d,
    needs_conv3d_permute,
    needs_conv1d_permute,
    convert_tensor,
    build_name_map,
    save_mlx_safetensors,
    validate_coverage,
    CONV3D_WEIGHT_KEYS,
    CONV1D_WEIGHT_KEYS,
)


# ── Permute functions ────────────────────────────────────────────────────────

class TestConv3dPermute:
    """Conv3d: PT (O, I, D, H, W) → MLX (O, D, H, W, I)"""

    def test_small_conv3d(self):
        """4D-like example with small dims."""
        # Video patch embedding: (3072, 48, 1, 2, 2) in practice
        w = np.arange(2 * 3 * 1 * 4 * 5, dtype=np.float32).reshape(2, 3, 1, 4, 5)
        result = permute_conv3d(w)
        assert result.shape == (2, 1, 4, 5, 3)  # (O, D, H, W, I)
        # Check that unpermute restores original
        restored = unpermute_conv3d(result)
        np.testing.assert_array_equal(restored, w)

    def test_video_patch_embed_shape(self):
        """Actual video patch embedding shape: (3072, 48, 1, 2, 2)."""
        w = np.random.default_rng(0).normal(size=(3072, 48, 1, 2, 2)).astype(np.float32)
        result = permute_conv3d(w)
        assert result.shape == (3072, 1, 2, 2, 48)
        restored = unpermute_conv3d(result)
        np.testing.assert_array_almost_equal(restored, w, decimal=5)

    def test_permute_idempotent(self):
        """Double permute/unpermute should be identity."""
        w = np.random.default_rng(1).normal(size=(4, 8, 2, 3, 3)).astype(np.float32)
        # permute then unpermute = identity
        r1 = unpermute_conv3d(permute_conv3d(w))
        np.testing.assert_array_almost_equal(r1, w, decimal=6)
        # unpermute then permute = identity
        p = permute_conv3d(w)
        r2 = permute_conv3d(unpermute_conv3d(p))
        np.testing.assert_array_almost_equal(r2, p, decimal=6)

    def test_rejects_wrong_ndim(self):
        with pytest.raises(ValueError, match="5D"):
            permute_conv3d(np.ones((2, 3, 4)))


class TestConv1dPermute:
    """Conv1d: PT (O, I, K) → MLX (O, K, I)"""

    def test_small_conv1d(self):
        w = np.arange(2 * 3 * 7, dtype=np.float32).reshape(2, 3, 7)
        result = permute_conv1d(w)
        assert result.shape == (2, 7, 3)  # (O, K, I)
        restored = unpermute_conv1d(result)
        np.testing.assert_array_equal(restored, w)

    def test_audio_patch_embed_shape(self):
        """Audio patch embedding: ChannelLastConv1d (3072, 20, 7)."""
        w = np.random.default_rng(0).normal(size=(3072, 20, 7)).astype(np.float32)
        result = permute_conv1d(w)
        assert result.shape == (3072, 7, 20)
        restored = unpermute_conv1d(result)
        np.testing.assert_array_almost_equal(restored, w, decimal=5)

    def test_convmlp_w1_shape(self):
        """ConvMLP w1: (O, I, K) → (O, K, I) — tested at reduced scale."""
        w = np.random.default_rng(1).normal(size=(16, 32, 7)).astype(np.float32)
        result = permute_conv1d(w)
        assert result.shape == (16, 7, 32)
        restored = unpermute_conv1d(result)
        np.testing.assert_array_almost_equal(restored, w, decimal=5)

    def test_convmlp_w2_shape(self):
        """ConvMLP w2: (O, I, K) → (O, K, I) — tested at reduced scale."""
        w = np.random.default_rng(2).normal(size=(32, 64, 7)).astype(np.float32)
        result = permute_conv1d(w)
        assert result.shape == (32, 7, 64)
        restored = unpermute_conv1d(result)
        np.testing.assert_array_almost_equal(restored, w, decimal=5)


# ── Key identification ───────────────────────────────────────────────────────

class TestKeyIdentification:
    """Verify which keys get flagged for permuting."""

    def test_conv3d_keys_identified(self):
        assert needs_conv3d_permute("video_model.patch_embedding.weight")
        assert not needs_conv3d_permute("video_model.patch_embedding.bias")
        assert not needs_conv3d_permute("video_model.blocks.0.self_attn.q.weight")

    def test_conv1d_keys_identified(self):
        assert needs_conv1d_permute("audio_model.patch_embedding.0.weight")
        assert needs_conv1d_permute("audio_model.patch_embedding.2.w1.weight")
        assert needs_conv1d_permute("audio_model.patch_embedding.2.w2.weight")
        assert needs_conv1d_permute("audio_model.patch_embedding.2.w3.weight")
        assert not needs_conv1d_permute("audio_model.patch_embedding.0.bias")
        assert not needs_conv1d_permute("audio_model.blocks.0.self_attn.q.weight")

    def test_non_conv_keys_pass_through(self):
        """Linear weights and biases should not be flagged."""
        assert not needs_conv3d_permute("video_model.blocks.0.self_attn.q.weight")
        assert not needs_conv3d_permute("video_model.blocks.0.ffn.0.weight")
        assert not needs_conv1d_permute("audio_model.blocks.5.cross_attn.k.weight")
        assert not needs_conv1d_permute("video_model.head.head.weight")


# ── convert_tensor ───────────────────────────────────────────────────────────

class TestConvertTensor:
    """convert_tensor applies the right permute based on key."""

    def test_conv3d_conversion(self):
        w = np.arange(120, dtype=np.float32).reshape(2, 3, 1, 4, 5)
        result = convert_tensor("video_model.patch_embedding.weight", w)
        assert result.shape == (2, 1, 4, 5, 3)

    def test_conv1d_conversion(self):
        w = np.arange(42, dtype=np.float32).reshape(2, 3, 7)
        result = convert_tensor("audio_model.patch_embedding.0.weight", w)
        assert result.shape == (2, 7, 3)

    def test_linear_no_change(self):
        w = np.ones((3072, 3072), dtype=np.float32)
        result = convert_tensor("video_model.blocks.0.self_attn.q.weight", w)
        assert result is w  # no copy for unchanged tensors

    def test_bias_no_change(self):
        b = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        result = convert_tensor("video_model.patch_embedding.bias", b)
        assert result is b


# ── Name mapping ─────────────────────────────────────────────────────────────

class TestNameMapping:
    """build_name_map returns the PT→MLX key mapping."""

    def test_dit_mapping_is_identity(self):
        name_map = build_name_map("dit")
        # Empty dict means identity mapping
        assert name_map == {}

    def test_all_subsystems_valid(self):
        for subsystem in ["dit", "video_vae", "audio_vae", "t5"]:
            name_map = build_name_map(subsystem)
            assert isinstance(name_map, dict)


# ── Strict coverage validation ───────────────────────────────────────────────

class TestCoverageValidation:
    """validate_coverage checks manifest completeness."""

    def test_full_coverage_passes(self):
        manifest_tensors = [
            {"key": "model.a.weight"},
            {"key": "model.a.bias"},
            {"key": "model.b.weight"},
        ]
        input_keys = {"model.a.weight", "model.a.bias", "model.b.weight"}
        output_keys = {"model.a.weight", "model.a.bias", "model.b.weight"}
        missing_in, missing_out, extras = validate_coverage(
            input_keys, output_keys, manifest_tensors, "dit"
        )
        assert missing_in == []
        assert missing_out == []
        assert extras == []

    def test_missing_from_input_detected(self):
        manifest_tensors = [
            {"key": "model.a.weight"},
            {"key": "model.b.weight"},
        ]
        input_keys = {"model.a.weight"}  # missing model.b.weight
        output_keys = {"model.a.weight", "model.b.weight"}
        missing_in, missing_out, extras = validate_coverage(
            input_keys, output_keys, manifest_tensors, "dit"
        )
        assert "model.b.weight" in missing_in
        assert missing_out == []
        assert extras == []

    def test_missing_from_output_detected(self):
        manifest_tensors = [
            {"key": "model.a.weight"},
            {"key": "model.b.weight"},
        ]
        input_keys = {"model.a.weight", "model.b.weight"}
        output_keys = {"model.a.weight"}  # dropped model.b.weight
        missing_in, missing_out, extras = validate_coverage(
            input_keys, output_keys, manifest_tensors, "dit"
        )
        assert missing_in == []
        assert "model.b.weight" in missing_out
        assert extras == []

    def test_extra_in_output_detected(self):
        manifest_tensors = [
            {"key": "model.a.weight"},
        ]
        input_keys = {"model.a.weight", "model.extra.weight"}
        output_keys = {"model.a.weight", "model.extra.weight"}
        missing_in, missing_out, extras = validate_coverage(
            input_keys, output_keys, manifest_tensors, "dit"
        )
        assert missing_in == []
        assert missing_out == []
        assert "model.extra.weight" in extras


# ── Integration: full round-trip with representative tensors ─────────────────

REPRESENTATIVE_TENSORS = {
    # Conv3d weight (video patch embedding)
    "video_model.patch_embedding.weight": np.random.default_rng(0)
        .normal(0, 0.02, size=(3072, 48, 1, 2, 2)).astype(np.float32),
    "video_model.patch_embedding.bias": np.random.default_rng(1)
        .normal(0, 0.02, size=(3072,)).astype(np.float32),

    # Conv1d weights (audio patch embedding)
    "audio_model.patch_embedding.0.weight": np.random.default_rng(2)
        .normal(0, 0.02, size=(3072, 20, 7)).astype(np.float32),
    "audio_model.patch_embedding.0.bias": np.random.default_rng(3)
        .normal(0, 0.02, size=(3072,)).astype(np.float32),

    # ConvMLP weights (reduced scale for testing)
    "audio_model.patch_embedding.2.w1.weight": np.random.default_rng(4)
        .normal(0, 0.02, size=(64, 128, 7)).astype(np.float32),
    "audio_model.patch_embedding.2.w2.weight": np.random.default_rng(5)
        .normal(0, 0.02, size=(128, 64, 7)).astype(np.float32),
    "audio_model.patch_embedding.2.w3.weight": np.random.default_rng(6)
        .normal(0, 0.02, size=(64, 128, 7)).astype(np.float32),

    # Linear layer (self-attn qkv)
    "video_model.blocks.0.self_attn.q.weight": np.random.default_rng(7)
        .normal(0, 0.02, size=(3072, 3072)).astype(np.float32),
    "video_model.blocks.0.self_attn.q.bias": np.random.default_rng(8)
        .normal(0, 0.02, size=(3072,)).astype(np.float32),
    "video_model.blocks.0.self_attn.k.weight": np.random.default_rng(9)
        .normal(0, 0.02, size=(3072, 3072)).astype(np.float32),

    # Fusion-injected Linear weights
    "video_model.blocks.0.cross_attn.k_fusion.weight": np.random.default_rng(10)
        .normal(0, 0.02, size=(3072, 3072)).astype(np.float32),
    "video_model.blocks.0.cross_attn.k_fusion.bias": np.random.default_rng(11)
        .normal(0, 0.02, size=(3072,)).astype(np.float32),
    "video_model.blocks.0.cross_attn.v_fusion.weight": np.random.default_rng(12)
        .normal(0, 0.02, size=(3072, 3072)).astype(np.float32),

    # RMSNorm / LayerNorm weights (1D)
    "video_model.blocks.0.self_attn.norm_q.weight": np.random.default_rng(13)
        .normal(0, 0.02, size=(3072,)).astype(np.float32),
    "video_model.blocks.0.norm3.weight": np.random.default_rng(14)
        .normal(0, 0.02, size=(3072,)).astype(np.float32),
    "video_model.blocks.0.norm3.bias": np.random.default_rng(15)
        .normal(0, 0.02, size=(3072,)).astype(np.float32),

    # Modulation table (3D, NOT Conv — should pass through)
    "video_model.blocks.0.modulation.modulation": np.random.default_rng(16)
        .normal(0, 0.02, size=(1, 6, 3072)).astype(np.float32),

    # FFN Linear
    "video_model.blocks.0.ffn.0.weight": np.random.default_rng(17)
        .normal(0, 0.02, size=(14336, 3072)).astype(np.float32),
    "video_model.blocks.0.ffn.2.weight": np.random.default_rng(18)
        .normal(0, 0.02, size=(3072, 14336)).astype(np.float32),

    # Head / time projection / text embedding (Linear)
    "video_model.head.head.weight": np.random.default_rng(19)
        .normal(0, 0.02, size=(192, 3072)).astype(np.float32),
    "video_model.head.modulation": np.random.default_rng(20)
        .normal(0, 0.02, size=(1, 2, 3072)).astype(np.float32),
    "video_model.time_projection.1.weight": np.random.default_rng(21)
        .normal(0, 0.02, size=(18432, 3072)).astype(np.float32),
    "video_model.text_embedding.0.weight": np.random.default_rng(22)
        .normal(0, 0.02, size=(3072, 4096)).astype(np.float32),
}


class TestFullRoundTrip:
    """End-to-end: PT → convert → save → reload → reverse-permute → compare."""

    def test_round_trip_all_shapes_correct(self, tmp_path):
        """Convert all representative tensors, reload, and verify shapes."""
        from tools.convert_ovi_to_mlx import save_mlx_safetensors
        import safetensors.numpy as stn

        out_path = tmp_path / "test_dit.mlx.safetensors"

        # Convert
        mlx_weights = {}
        for pt_key, pt_tensor in REPRESENTATIVE_TENSORS.items():
            mlx_weights[pt_key] = convert_tensor(pt_key, pt_tensor)

        # Save
        save_mlx_safetensors(mlx_weights, out_path)
        assert out_path.exists()

        # Reload
        reloaded = {}
        with stn.safe_open(str(out_path), framework="np") as f:
            for key in f.keys():
                reloaded[key] = f.get_tensor(key)

        assert len(reloaded) == len(REPRESENTATIVE_TENSORS)

    def test_round_trip_values_match(self, tmp_path):
        """Convert → save → reload → reverse-permute → values match originals."""
        from tools.convert_ovi_to_mlx import save_mlx_safetensors
        import safetensors.numpy as stn

        out_path = tmp_path / "test_dit.mlx.safetensors"

        # Convert
        mlx_weights = {}
        for pt_key, pt_tensor in REPRESENTATIVE_TENSORS.items():
            mlx_weights[pt_key] = convert_tensor(pt_key, pt_tensor)

        save_mlx_safetensors(mlx_weights, out_path)

        # Reload and reverse
        with stn.safe_open(str(out_path), framework="np") as f:
            for key in f.keys():
                reloaded_tensor = f.get_tensor(key)
                original = REPRESENTATIVE_TENSORS[key]

                # Reverse any permutes
                if needs_conv3d_permute(key):
                    recovered = unpermute_conv3d(reloaded_tensor)
                elif needs_conv1d_permute(key):
                    recovered = unpermute_conv1d(reloaded_tensor)
                else:
                    recovered = reloaded_tensor

                assert recovered.shape == original.shape, \
                    f"Shape mismatch for {key}: {recovered.shape} vs {original.shape}"
                max_err = float(np.max(np.abs(
                    recovered.astype(np.float64) - original.astype(np.float64)
                )))
                assert max_err < 1e-6, \
                    f"Value mismatch for {key}: max_abs_err={max_err:.2e}"

    def test_conv3d_permute_correct(self):
        """Verify that a Conv3d tensor permutes to the correct MLX layout."""
        # Create a simple tensor where we can track elements
        w = np.zeros((2, 3, 1, 4, 5), dtype=np.float32)
        # Set w[0, 2, 0, 1, 3] = 42.0
        w[0, 2, 0, 1, 3] = 42.0
        # After permute, this should be at result[0, 0, 1, 3, 2]
        result = permute_conv3d(w)
        assert result[0, 0, 1, 3, 2] == 42.0

        # Unpermute should restore
        back = unpermute_conv3d(result)
        assert back[0, 2, 0, 1, 3] == 42.0

    def test_conv1d_permute_correct(self):
        """Verify that a Conv1d tensor permutes to the correct MLX layout."""
        w = np.zeros((4, 8, 16), dtype=np.float32)
        w[1, 5, 12] = 99.0
        # After permute (0, 2, 1): result[1, 12, 5]
        result = permute_conv1d(w)
        assert result[1, 12, 5] == 99.0

        back = unpermute_conv1d(result)
        assert back[1, 5, 12] == 99.0

    def test_modulation_table_unchanged(self):
        """The modulation table has 3D shape but is NOT a Conv1d — must pass through."""
        w = np.random.default_rng(99).normal(size=(1, 6, 3072)).astype(np.float32)
        result = convert_tensor("video_model.blocks.0.modulation.modulation", w)
        assert result is w  # identity — no copy

    def test_head_modulation_unchanged(self):
        """head.modulation is (1, 2, 3072) — 3D but NOT Conv — must pass through."""
        w = np.random.default_rng(100).normal(size=(1, 2, 3072)).astype(np.float32)
        result = convert_tensor("video_model.head.modulation", w)
        assert result is w

    def test_all_keys_accounted(self):
        """Every key in REPRESENTATIVE_TENSORS is either conv3d, conv1d, or pass-through."""
        for key in REPRESENTATIVE_TENSORS:
            is_conv3d = key in CONV3D_WEIGHT_KEYS
            is_conv1d = key in CONV1D_WEIGHT_KEYS
            assert needs_conv3d_permute(key) == is_conv3d
            assert needs_conv1d_permute(key) == is_conv1d
            # Every key is handled by one path or neither
            result = convert_tensor(key, REPRESENTATIVE_TENSORS[key])
            assert result is not None


# ── CLI smoke test ───────────────────────────────────────────────────────────

class TestCLI:
    """Smoke test the converter CLI."""

    def test_synthetic_conversion(self, tmp_path, monkeypatch):
        """Run full synthetic conversion with small manifest."""
        from tools.convert_ovi_to_mlx import main as converter_main

        # Create a tiny manifest
        tiny_manifest = {
            "_manifest_meta": {"total_tensors": 5},
            "tensors": [
                {"key": "video_model.patch_embedding.weight", "shape": [16, 8, 1, 2, 2], "dtype": "BF16", "tower": "video", "fusion_injected": False},
                {"key": "video_model.patch_embedding.bias", "shape": [16], "dtype": "BF16", "tower": "video", "fusion_injected": False},
                {"key": "audio_model.patch_embedding.0.weight", "shape": [16, 20, 7], "dtype": "BF16", "tower": "audio", "fusion_injected": False},
                {"key": "video_model.blocks.0.self_attn.q.weight", "shape": [16, 16], "dtype": "BF16", "tower": "video", "fusion_injected": False},
                {"key": "video_model.blocks.0.modulation.modulation", "shape": [1, 6, 16], "dtype": "BF16", "tower": "video", "fusion_injected": False},
            ],
        }
        manifest_path = tmp_path / "tiny_manifest.json"
        manifest_path.write_text(json.dumps(tiny_manifest))

        out_path = tmp_path / "test_out.mlx.safetensors"

        exit_code = converter_main([
            "--subsystem", "dit",
            "--synthetic",
            "--synthetic-seed", "1",
            "--manifest", str(manifest_path),
            "--out-path", str(out_path),
        ])
        assert exit_code == 0
        assert out_path.exists()

        # Reload and verify shapes
        import safetensors.numpy as stn
        with stn.safe_open(str(out_path), framework="np") as f:
            keys = list(f.keys())
            assert len(keys) == 5, f"Expected 5 keys, got {len(keys)}: {keys}"
            assert "video_model.patch_embedding.weight" in keys
            # Check Conv3d was permuted
            conv3d = f.get_tensor("video_model.patch_embedding.weight")
            assert conv3d.shape == (16, 1, 2, 2, 8)  # MLX layout
            # Check Conv1d was permuted
            conv1d = f.get_tensor("audio_model.patch_embedding.0.weight")
            assert conv1d.shape == (16, 7, 20)  # MLX layout
            # Check linear unchanged
            linear = f.get_tensor("video_model.blocks.0.self_attn.q.weight")
            assert linear.shape == (16, 16)
            # Check modulation unchanged (3D but NOT Conv)
            mod = f.get_tensor("video_model.blocks.0.modulation.modulation")
            assert mod.shape == (1, 6, 16)

    def test_help(self):
        """--help should work."""
        from tools.convert_ovi_to_mlx import main as converter_main
        with pytest.raises(SystemExit) as exc:
            converter_main(["--help"])
        assert exc.value.code == 0
