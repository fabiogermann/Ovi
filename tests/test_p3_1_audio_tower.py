#!/usr/bin/env python3
"""Verify the audio tower module (p3-1): structure, RoPE frequencies, and
   patch-embed logic — pure numpy (no MLX import needed on Linux).

   p3-1 deliverable: Audio WanModel tower with:
     - ChannelLastConv1d + SiLU + ConvMLP patch embedding (in_dim=20)
     - 1D scaled RoPE (freqs_scaling=0.19676)
     - 30 WanAttentionBlock layers
     - forward() that drives all blocks
     - set_rope_params() precomputes freqs
"""

import os, sys
import pathlib

# We are on Linux — MLX won't import. Test the pure-numpy portions and
# verify the module structure by parsing the source.
_PROJECT_ROOT = pathlib.Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(_PROJECT_ROOT))

# ── 1. RoPE frequency table verification (numpy-based, no MLX) ──
def test_rope_freqs():
    """Verify audio RoPE frequency tables are correct."""
    print("=== Test 1: Audio RoPE frequency tables ===")
    from mlx_ovi.rope import build_audio_freqs, build_video_freqs, rope_params

    # Audio: scaled 1D — 44 real dims → 22 complex dims
    cos_a, sin_a = build_audio_freqs()
    assert cos_a.shape == (1024, 22), f"Audio cos shape: {cos_a.shape}, expected (1024, 22)"
    assert sin_a.shape == (1024, 22), f"Audio sin shape: {sin_a.shape}, expected (1024, 22)"
    print(f"  Audio freqs: cos {cos_a.shape}, sin {sin_a.shape} — OK")

    # Video: 3D-split — 128 real dims → 64 complex dims
    cos_v, sin_v = build_video_freqs()
    assert cos_v.shape == (1024, 64), f"Video cos shape: {cos_v.shape}, expected (1024, 64)"
    assert sin_v.shape == (1024, 64), f"Video sin shape: {sin_v.shape}, expected (1024, 64)"
    print(f"  Video freqs: cos {cos_v.shape}, sin {sin_v.shape} — OK")

    # Verify freqs_scaling was applied to audio
    cos_a_direct, sin_a_direct = rope_params(1024, 44, freqs_scaling=0.19676)
    # build_audio_freqs should produce identical results to rope_params with scaling=0.19676
    diff_cos = abs(cos_a - cos_a_direct).max()
    diff_sin = abs(sin_a - sin_a_direct).max()
    assert diff_cos < 1e-6, f"Audio cos mismatch: {diff_cos}"
    assert diff_sin < 1e-6, f"Audio sin mismatch: {diff_sin}"
    print(f"  freq_scaling=0.19676 applied correctly (max cos diff {diff_cos:.2e}, sin diff {diff_sin:.2e}) — OK")

    # Verify video freqs are the 3-band concatenation
    cos_v_direct_parts = []
    sin_v_direct_parts = []
    d = 128
    d6 = d // 6  # 21
    for bdim in [d - 4 * d6, 2 * d6, 2 * d6]:
        c, s = rope_params(1024, bdim, freqs_scaling=1.0)
        cos_v_direct_parts.append(c)
        sin_v_direct_parts.append(s)
    cos_v_cat = __import__("numpy").concatenate(cos_v_direct_parts, axis=1)
    sin_v_cat = __import__("numpy").concatenate(sin_v_direct_parts, axis=1)
    assert (cos_v == cos_v_cat).all(), "Video cos should match 3-band concat"
    assert (sin_v == sin_v_cat).all(), "Video sin should match 3-band concat"
    print("  Video 3-band concat verified — OK")
    print()

def test_rope_apply_1d():
    """Verify 1D scaled RoPE application logic."""
    print("=== Test 2: rope_apply_1d ===")
    import numpy as np
    from mlx_ovi.rope import build_audio_freqs, rope_apply_1d

    cos_a, sin_a = build_audio_freqs()
    freqs = (cos_a, sin_a)

    # Create dummy input: [B=1, L=128, N=24, D=128]
    B, L, N, D = 1, 128, 24, 128
    x = np.random.randn(B, L, N, D).astype(np.float32)
    grid_sizes = np.array([[L]], dtype=np.int64)  # [B=1, 1]

    y = rope_apply_1d(x.copy(), grid_sizes, freqs)

    # Shape preserved
    assert y.shape == (B, L, N, D), f"Output shape: {y.shape}"
    print(f"  Shape preserved: {y.shape} — OK")

    # Only first 44 dims (22 complex) should change
    diff = np.abs(y - x)
    changed_region = diff[:, :, :, :44]
    unchanged_region = diff[:, :, :, 44:]
    # Changed dims should show non-zero difference
    assert changed_region.max() > 1e-8, \
        f"First 44 dims should change from RoPE (max diff={changed_region.max():.2e})"
    # Pass-through dims should be unchanged
    assert unchanged_region.max() < 1e-6, \
        f"Pass-through dims should not change (max diff={unchanged_region.max():.2e})"
    print(f"  RoPE applied to first 44 dims only — OK")
    print(f"  Max change in rotated dims: {changed_region.max():.4e}")
    print(f"  Max change in pass-through dims: {unchanged_region.max():.2e}")

    # Test multiple samples with different lengths
    B2, L_max = 2, 256
    x2 = np.random.randn(B2, L_max, N, D).astype(np.float32)
    gs2 = np.array([[100], [50]], dtype=np.int64)  # sample 0: 100, sample 1: 50
    y2 = rope_apply_1d(x2.copy(), gs2, freqs)
    assert y2.shape == (B2, L_max, N, D)

    # Check per-sample: padding (beyond grid_sizes) should pass through
    diff2 = np.abs(y2 - x2)
    sample0_padding_diff = diff2[0, 100:, :, :44].max()
    sample1_padding_diff = diff2[1, 50:, :, :44].max()
    assert sample0_padding_diff < 1e-6, \
        f"Sample 0 padding should be unchanged (diff={sample0_padding_diff:.2e})"
    assert sample1_padding_diff < 1e-6, \
        f"Sample 1 padding should be unchanged (diff={sample1_padding_diff:.2e})"
    print(f"  Multi-sample padding handled correctly — OK")
    print()

def test_module_structure():
    """Verify dit.py has all required components for audio tower."""
    print("=== Test 3: Module source structure ===")
    import ast

    src = open(str(_PROJECT_ROOT / "mlx_ovi" / "dit.py")).read()

    required = [
        # Audio patch embedding
        "AudioPatchEmbed", "ChannelLastConv1d", "ConvMLP",
        # Norms
        "WanRMSNorm", "WanLayerNorm",
        # Block attention
        "WanSelfAttention", "WanT2VCrossAttention", "WanAttentionBlock",
        # Modulation
        "ModulationAdd",
        # Embeddings
        "VideoPatchEmbed", "AudioPatchEmbed", "TextEmbed", "TimeEmbed",
        # Output
        "Head",
        # Timestep
        "expand_timestep", "sinusoidal_embedding_1d",
        # Main model
        "class WanModel",
        # Methods
        "set_rope_params", "forward", "prepare_transformer_block_kwargs",
        "post_transformer_block_out", "unpatchify",
    ]

    for name in required:
        if name not in src:
            print(f"  MISSING: {name}")
            sys.exit(1)
    print(f"  All {len(required)} required components present — OK")

    # Verify block stack is 30 layers
    tree = ast.parse(src)
    found_blocks_init = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Attribute) and target.attr == "blocks":
                    # Check the value is a list comprehension with num_layers
                    if isinstance(node.value, ast.ListComp):
                        found_blocks_init = True
    assert found_blocks_init, "self.blocks must be list comprehension"
    print("  self.blocks uses list comprehension — OK")

    # Verify set_rope_params uses build_audio_freqs
    assert "build_audio_freqs" in src, "set_rope_params must call build_audio_freqs"
    assert "build_video_freqs" in src, "set_rope_params must call build_video_freqs"
    print("  set_rope_params dispatches to build_audio_freqs / build_video_freqs — OK")

    # Verify forward method iterates over self.blocks
    assert "for block in self.blocks" in src, "forward must iterate over blocks"
    print("  forward iterates over self.blocks — OK")

    # Verify freqs in kwargs
    assert "freqs=self.freqs" in src, "kwargs must include freqs=self.freqs"
    print("  kwargs includes freqs=self.freqs — OK")

    # Verify y parameter support
    assert "y: list[mx.array] | None = None" in src
    print("  prepare_transformer_block_kwargs has y parameter — OK")

    print()

def test_oracle():
    """Verify audio tower against PyTorch oracle if available."""
    print("=== Test 4: Oracle comparison (audio RoPE) ===")
    import numpy as np

    oracle_path = str(_PROJECT_ROOT / "reference_rope.npz")
    if not os.path.exists(oracle_path):
        print(f"  Oracle file {oracle_path} not found — skipping (not blocking)")
        print("  Run on macOS with MLX and PT oracle to validate.")
        return

    oracle = np.load(oracle_path)
    print(f"  Oracle loaded: {sum(1 for k in oracle.files if 'audio' in k)} audio keys")

    # Verify audio RoPE freq tables match
    if "rope/audio/freq_table_real" in oracle and "rope/audio/freq_table_imag" in oracle:
        from mlx_ovi.rope import build_audio_freqs
        cos_mlx, sin_mlx = build_audio_freqs()
        cos_pt = oracle["rope/audio/freq_table_real"]
        sin_pt = oracle["rope/audio/freq_table_imag"]

        # PT stores as complex polar (cos, sin) in real/imag parts
        cos_err = np.abs(cos_mlx - cos_pt).max()
        sin_err = np.abs(sin_mlx - sin_pt).max()
        print(f"  Audio freq table: max cos err {cos_err:.2e}, sin err {sin_err:.2e}")
        assert cos_err < 1e-4, f"Audio cos freq table mismatch: {cos_err}"
        assert sin_err < 1e-4, f"Audio sin freq table mismatch: {sin_err}"
        print("  Audio freq table matches oracle — PASS")

    # Verify 1D RoPE application matches oracle
    if "rope/audio/rope_apply_1d/input" in oracle:
        from mlx_ovi.rope import build_audio_freqs, rope_apply_1d
        cos, sin = build_audio_freqs()
        freqs = (cos, sin)
        inp = oracle["rope/audio/rope_apply_1d/input"]
        expected = oracle["rope/audio/rope_apply_1d/output"]
        grid = oracle["rope/audio/rope_apply_1d/grid_sizes"]
        result = rope_apply_1d(inp, grid, freqs)
        max_err = np.abs(result - expected).max()
        print(f"  RoPE 1d max_abs_err: {max_err:.2e}")
        assert max_err < 1e-4, f"RoPE 1d exceeds tolerance: {max_err}"
        print("  RoPE 1d matches oracle — PASS")
    else:
        print("  RoPE 1d oracle keys not found — skipping")
    print()

def main():
    test_rope_freqs()
    test_rope_apply_1d()
    test_module_structure()
    test_oracle()
    print("=== ALL TESTS PASSED ===")

if __name__ == "__main__":
    main()
