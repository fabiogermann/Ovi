"""p0-7 review assertions — silent layout/transpose & fusion-scaling bug guards.

These tests were added during the p0-7 review of tools/convert_ovi_to_mlx.py.
They harden three classes of *silent* bug that the converter is the last line of
defense against. Each silent bug produces a checkpoint that loads cleanly and
runs without error but yields a numerically wrong model ("looks like a video"
but is desynced / blurred). The existing test file proves the happy path; this
file pins the failure modes so a future refactor can't reintroduce them quietly.

Review targets (from the card):
  1. Conv permute correctness — verified against the *documented MLX layout*
     (Conv3d weight = (O, KD, KH, KW, I); Conv1d weight = (O, K, I)) with a
     fully hand-checked tensor where every axis is independently traceable.
  2. Fusion divide-by-10 handling — the /10 happens in FusionModel.init_weights()
     at construction, BEFORE the trained checkpoint is loaded, so it is already
     baked into Ovi/model.safetensors. The converter must pass fusion weights
     through UNSCALED. These tests assert no re-scaling sneaks in.
  3. Strict no-missing / no-extra key checks — the converter must FAIL LOUDLY,
     not silently emit a partial checkpoint.

Reference: mlx_port_docs/Ovi_MLX_port_plan.md §2.3 (fusion), §5.2 (converter);
weights_manifest.json '_manifest_meta.fusion_injection.weight_division_at_init'.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.convert_ovi_to_mlx import (
    permute_conv3d,
    unpermute_conv3d,
    permute_conv1d,
    unpermute_conv1d,
    convert_tensor,
    needs_conv3d_permute,
    needs_conv1d_permute,
    validate_coverage,
    convert_subsystem,
    save_mlx_safetensors,
    CONV3D_WEIGHT_KEYS,
    CONV1D_WEIGHT_KEYS,
)


# ─────────────────────────────────────────────────────────────────────────────
# 1. CONV PERMUTE CORRECTNESS — hand-checked against the documented MLX layout
# ─────────────────────────────────────────────────────────────────────────────

class TestConv3dPermuteHandChecked:
    """MLX docs: mlx.core.conv3d weight is (C_out, KD, KH, KW, C_in) i.e.
    (O, D, H, W, I). PT Conv3d weight is (O, I, D, H, W). The permute must move
    I from axis 1 to the last axis while preserving D,H,W order: np.transpose
    axes (0, 2, 3, 4, 1). We verify this by giving every axis a *distinct prime
    length* so a wrong permutation cannot accidentally produce the right shape,
    then asserting the full element mapping for a basis of one-hot tensors."""

    def test_axes_distinguishable_shape(self):
        # Distinct lengths => only the correct permutation yields this shape.
        O, I, D, H, W = 2, 3, 5, 7, 11
        w = np.arange(O * I * D * H * W, dtype=np.float64).reshape(O, I, D, H, W)
        out = permute_conv3d(w)
        assert out.shape == (O, D, H, W, I), (
            "Conv3d permute must land in MLX (O, D, H, W, I) layout")

    def test_full_element_mapping(self):
        """Every element w[o,i,d,h,w] must map to out[o,d,h,w,i]."""
        O, I, D, H, W = 2, 3, 2, 3, 2
        w = np.arange(O * I * D * H * W, dtype=np.float64).reshape(O, I, D, H, W)
        out = permute_conv3d(w)
        for o in range(O):
            for i in range(I):
                for d in range(D):
                    for h in range(H):
                        for ww in range(W):
                            assert out[o, d, h, ww, i] == w[o, i, d, h, ww], (
                                f"mismapped element at ({o},{i},{d},{h},{ww})")

    def test_video_patch_embed_exact_shape(self):
        """Real video patch embedding: PT (3072, 48, 1, 2, 2) -> (3072,1,2,2,48)."""
        w = np.zeros((3072, 48, 1, 2, 2), dtype=np.float32)
        out = permute_conv3d(w)
        assert out.shape == (3072, 1, 2, 2, 48)

    def test_unpermute_is_true_inverse(self):
        O, I, D, H, W = 2, 3, 5, 7, 11
        w = np.arange(O * I * D * H * W, dtype=np.float64).reshape(O, I, D, H, W)
        np.testing.assert_array_equal(unpermute_conv3d(permute_conv3d(w)), w)


class TestConv1dPermuteHandChecked:
    """MLX Conv1d weight is (O, K, I); PT is (O, I, K). Permute axes (0, 2, 1)."""

    def test_axes_distinguishable_shape(self):
        O, I, K = 2, 3, 5
        w = np.arange(O * I * K, dtype=np.float64).reshape(O, I, K)
        out = permute_conv1d(w)
        assert out.shape == (O, K, I)

    def test_full_element_mapping(self):
        O, I, K = 3, 4, 5
        w = np.arange(O * I * K, dtype=np.float64).reshape(O, I, K)
        out = permute_conv1d(w)
        for o in range(O):
            for i in range(I):
                for k in range(K):
                    assert out[o, k, i] == w[o, i, k], (
                        f"mismapped element at ({o},{i},{k})")

    def test_audio_convmlp_real_shapes(self):
        """ConvMLP weights from the manifest: w1/w3 (8192,3072,7), w2 (3072,8192,7)."""
        for shp, exp in [((8192, 3072, 7), (8192, 7, 3072)),
                         ((3072, 8192, 7), (3072, 7, 8192)),
                         ((3072, 20, 7), (3072, 7, 20))]:
            w = np.zeros(shp, dtype=np.float32)
            assert permute_conv1d(w).shape == exp

    def test_unpermute_is_true_inverse(self):
        O, I, K = 2, 3, 5
        w = np.arange(O * I * K, dtype=np.float64).reshape(O, I, K)
        np.testing.assert_array_equal(unpermute_conv1d(permute_conv1d(w)), w)


class TestConvDetectionIsAllowlistNotShapeHeuristic:
    """SILENT BUG GUARD: 62 *.modulation.modulation tensors are 3-D (1,6,3072)
    and (1,2,3072) but are NOT Conv1d. A shape-based 'ndim==3 => permute'
    heuristic would silently transpose them and corrupt modulation. The
    converter must rely on the explicit key allowlist instead. We assert that
    every modulation table is left untouched AND that no modulation key is in
    the conv allowlists."""

    MOD_KEYS = (
        [f"video_model.blocks.{i}.modulation.modulation" for i in range(30)]
        + [f"audio_model.blocks.{i}.modulation.modulation" for i in range(30)]
        + ["video_model.head.modulation", "audio_model.head.modulation"]
    )

    def test_no_modulation_key_in_conv_allowlists(self):
        for k in self.MOD_KEYS:
            assert k not in CONV1D_WEIGHT_KEYS
            assert k not in CONV3D_WEIGHT_KEYS
            assert not needs_conv1d_permute(k)
            assert not needs_conv3d_permute(k)

    def test_all_modulation_tables_pass_through_unchanged(self):
        rng = np.random.default_rng(7)
        for k in self.MOD_KEYS:
            n = 2 if "head" in k else 6
            w = rng.normal(size=(1, n, 3072)).astype(np.float32)
            out = convert_tensor(k, w)
            assert out is w, f"{k} must pass through (identity), got a copy/transpose"


# ─────────────────────────────────────────────────────────────────────────────
# 2. FUSION DIVIDE-BY-10 — must NOT be (re-)applied by the converter
# ─────────────────────────────────────────────────────────────────────────────

class TestFusionWeightsPassThroughUnscaled:
    """The /10 lives in FusionModel.init_weights() and runs at construction,
    BEFORE the trained checkpoint overwrites the params. So Ovi/model.safetensors
    already contains the /10-scaled trained weights. The converter must emit
    them byte-for-byte (no permute, no scale). If a future edit adds a 'helpful'
    div/mul on fusion keys, these tests fail loudly.

    The fusion-injected keys (per block, both towers): k_fusion.{weight,bias},
    v_fusion.{weight,bias}, pre_attn_norm_fusion.{weight,bias}, norm_k_fusion.weight.
    """

    FUSION_KEYS = [
        "video_model.blocks.0.cross_attn.k_fusion.weight",
        "video_model.blocks.0.cross_attn.k_fusion.bias",
        "video_model.blocks.0.cross_attn.v_fusion.weight",
        "video_model.blocks.0.cross_attn.v_fusion.bias",
        "video_model.blocks.0.cross_attn.pre_attn_norm_fusion.weight",
        "video_model.blocks.0.cross_attn.pre_attn_norm_fusion.bias",
        "video_model.blocks.0.cross_attn.norm_k_fusion.weight",
        "audio_model.blocks.29.cross_attn.k_fusion.weight",
        "audio_model.blocks.29.cross_attn.v_fusion.bias",
        "audio_model.blocks.29.cross_attn.norm_k_fusion.weight",
    ]

    def test_fusion_keys_not_in_conv_allowlists(self):
        for k in self.FUSION_KEYS:
            assert not needs_conv3d_permute(k)
            assert not needs_conv1d_permute(k)

    def test_fusion_weights_emitted_verbatim(self):
        rng = np.random.default_rng(11)
        for k in self.FUSION_KEYS:
            w = rng.normal(0, 0.02, size=((3072, 3072) if k.endswith("weight")
                                          and "norm" not in k else (3072,)))
            w = w.astype(np.float32)
            out = convert_tensor(k, w)
            # identity object => guaranteed no scale and no transpose
            assert out is w, f"fusion key {k} was modified by the converter"
            np.testing.assert_array_equal(out, w)

    def test_no_accidental_tenfold_scaling(self):
        """Belt-and-suspenders: if someone reintroduces a /10 or *10, the values
        would differ by exactly that factor. Assert the emitted tensor is neither
        10x nor 0.1x the input."""
        rng = np.random.default_rng(12)
        k = "video_model.blocks.5.cross_attn.k_fusion.weight"
        w = rng.normal(0, 0.5, size=(3072, 3072)).astype(np.float32)
        out = convert_tensor(k, w)
        assert not np.allclose(out, w * 10.0)
        assert not np.allclose(out, w / 10.0)
        np.testing.assert_array_equal(out, w)


# ─────────────────────────────────────────────────────────────────────────────
# 3. STRICT NO-MISSING / NO-EXTRA — converter must FAIL LOUDLY
# ─────────────────────────────────────────────────────────────────────────────

def _tiny_manifest(tmp_path, keys):
    shapes = {
        "video_model.patch_embedding.weight": [4, 8, 1, 2, 2],
        "audio_model.patch_embedding.0.weight": [4, 20, 7],
    }
    tensors = [{"key": k, "shape": shapes.get(k, [4, 4]),
                "dtype": "BF16", "tower": "video", "fusion_injected": False}
               for k in keys]
    p = tmp_path / "m.json"
    p.write_text(json.dumps({"_manifest_meta": {}, "tensors": tensors}))
    return p


def _make_pt_ckpt(tmp_path, keys):
    shapes = {
        "video_model.patch_embedding.weight": (4, 8, 1, 2, 2),
        "audio_model.patch_embedding.0.weight": (4, 20, 7),
    }
    d = {k: np.ones(shapes.get(k, (4, 4)), dtype=np.float32) for k in keys}
    p = tmp_path / "pt.safetensors"
    save_mlx_safetensors(d, p)
    return p


class TestStrictCoverageFailsLoudly:
    """validate_coverage is correct in isolation (covered by the existing
    TestCoverageValidation). Here we assert that convert_subsystem actually
    RAISES — not warns, not silently writes — on each mismatch class."""

    def test_missing_key_in_checkpoint_raises(self, tmp_path):
        manifest_keys = ["video_model.patch_embedding.weight",
                         "audio_model.patch_embedding.0.weight"]
        ckpt_keys = ["video_model.patch_embedding.weight"]  # missing one
        man = _tiny_manifest(tmp_path, manifest_keys)
        ckpt = _make_pt_ckpt(tmp_path, ckpt_keys)
        out = tmp_path / "out.safetensors"
        with pytest.raises(ValueError, match="coverage FAILED"):
            convert_subsystem(ckpt, out, "dit", manifest_path=man, validate=True)

    def test_extra_key_in_checkpoint_raises(self, tmp_path):
        manifest_keys = ["video_model.patch_embedding.weight"]
        ckpt_keys = ["video_model.patch_embedding.weight",
                     "video_model.surprise.weight"]  # extra
        man = _tiny_manifest(tmp_path, manifest_keys)
        ckpt = _make_pt_ckpt(tmp_path, ckpt_keys)
        out = tmp_path / "out.safetensors"
        with pytest.raises(ValueError, match="coverage FAILED"):
            convert_subsystem(ckpt, out, "dit", manifest_path=man, validate=True)

    def test_full_coverage_succeeds(self, tmp_path):
        keys = ["video_model.patch_embedding.weight",
                "audio_model.patch_embedding.0.weight"]
        man = _tiny_manifest(tmp_path, keys)
        ckpt = _make_pt_ckpt(tmp_path, keys)
        out = tmp_path / "out.safetensors"
        stats = convert_subsystem(ckpt, out, "dit", manifest_path=man, validate=True)
        assert out.exists()
        assert stats["num_permuted_conv3d"] == 1
        assert stats["num_permuted_conv1d"] == 1


class TestValidationGapIsClosed:
    """REVIEW FINDING (p0-7): convert_subsystem only validated when
    `subsystem == 'dit' AND manifest_path is provided AND validate=True`.
    Running the 'dit' converter with validate=True but NO manifest used to
    SILENTLY skip the strict key check — a partial/extra-key checkpoint would
    be written with no error. That violates §5.2 'fail loudly on key mismatch'.

    The fix makes a missing manifest under validate=True for the dit subsystem
    a hard error. This test pins that behavior."""

    def test_dit_validate_without_manifest_raises(self, tmp_path):
        keys = ["video_model.patch_embedding.weight"]
        ckpt = _make_pt_ckpt(tmp_path, keys)
        out = tmp_path / "out.safetensors"
        with pytest.raises(ValueError, match="(?i)manifest"):
            convert_subsystem(ckpt, out, "dit", manifest_path=None, validate=True)
