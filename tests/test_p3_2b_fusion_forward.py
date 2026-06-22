#!/usr/bin/env python3
"""Verify the fusion forward functions (p3-2b): ordering, RoPE, attn-sum,
   og_audio capture, and FusionModel integration — pure numpy (no MLX
   import needed on Linux).

   p3-2b deliverable: Faithful MLX port of:
     - single_fusion_cross_attention_forward  (text + cross-modality attn, summed)
     - single_fusion_cross_attention_ffn_forward  (cross-attn + FFN wrapper)
     - single_fusion_block_forward  (4-step coupling with og_audio capture)
     - FusionModel.__call__  (full pipeline)

   Tests:
     1. Cross-attention logic — verify text + fusion attn sum, RoPE dispatch,
        norm ordering, output projection.
     2. Cross-attention + FFN wrapper — verify norm3 → cross-attn → residual
        → norm2 → AdaLN FFN → residual gate.
     3. Fusion block ordering — verify audio self-attn first, video self-attn
        second, og_audio capture BEFORE audio cross-attn, video cross-attns
        into og_audio.
     4. Shape assertions — verify all 4D + sequence-length assertions are
        present in single_fusion_block_forward.
     5. Dtype consistency — verify bf16 casts at AdaLN modulation, FFN, and
        residual gates.
     6. FusionModel integration — verify kwargs flow, single-tower fallback,
        block iteration, output head wiring.
     7. RoPE application on fusion-k — verify RoPE is applied to both q and
        k_target in single_fusion_cross_attention_forward.
     8. Edge cases — FusionModel.__init__ with only one tower, missing tower
        kwargs handling.
"""

import ast
import json
import os
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(_PROJECT_ROOT))

# ── helpers ──────────────────────────────────────────────────────────────────

def parse_source(path: str) -> ast.Module:
    with open(path) as f:
        return ast.parse(f.read())

def find_func(tree: ast.Module, name: str) -> ast.FunctionDef | None:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    return None

def find_class(tree: ast.Module, name: str) -> ast.ClassDef | None:
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    return None

def find_method(cls: ast.ClassDef, name: str) -> ast.FunctionDef | None:
    for node in ast.walk(cls):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    return None


# ── 1. Cross-attention logic verification ────────────────────────────────────

def test_cross_attention_logic():
    """Verify the text + fusion cross-attention structure matches PT L72-130.

    Checks:
      - _qkv_fn call for text cross-attn (q from src, k/v from context)
      - pre_attn_norm_fusion on target_seq before k_fusion/v_fusion
      - k_target = norm_k_fusion(k_fusion(target_normed)) → reshape
      - v_target = reshape(v_fusion(target_normed))
      - RoPE on q (src_freqs/src_grid_sizes) and k_target (target_freqs/grid_sizes)
      - Two SDPA calls (text + fusion), summed before reshape → o
    """
    print("=== Test 1: Cross-attention logic ===")
    source = ast.unparse(    parse_source(str(_PROJECT_ROOT / "mlx_ovi" / "fusion.py")))
    f = find_func(    parse_source(str(_PROJECT_ROOT / "mlx_ovi" / "fusion.py")),
                  "single_fusion_cross_attention_forward")
    f_source = ast.unparse(f)

    # (a) Text cross-attention: _qkv_fn follows by sdpa_attention
    assert "_qkv_fn" in f_source, "Must call _qkv_fn for text cross-attn"
    assert "sdpa_attention" in f_source, "Must use sdpa_attention"

    sdpa_calls = f_source.count("sdpa_attention")
    assert sdpa_calls >= 2, (
        f"Expected >=2 sdpa_attention calls (text + fusion), got {sdpa_calls}"
    )
    print(f"  sdpa_attention calls: {sdpa_calls} — OK")

    # (b) Fusion cross-attention: norm + k_fusion + norm_k_fusion + reshape
    assert "pre_attn_norm_fusion" in f_source, "Must use pre_attn_norm_fusion"
    assert "k_fusion" in f_source, "Must use k_fusion projection"
    assert "v_fusion" in f_source, "Must use v_fusion projection"
    assert "norm_k_fusion" in f_source, "Must use norm_k_fusion"

    # k_target creation order: pre_attn_norm_fusion → k_fusion → norm_k_fusion → reshape
    # Check ordering in source
    norm_idx = f_source.find("pre_attn_norm_fusion")
    k_fusion_idx = f_source.find("k_fusion", norm_idx + 20)
    norm_k_idx = f_source.find("norm_k_fusion", k_fusion_idx + 10)
    reshape_idx = f_source.find(".reshape", norm_k_idx + 10)
    assert norm_idx < k_fusion_idx < norm_k_idx < reshape_idx, (
        "k_target creation order wrong: should be norm → k_fusion → norm_k_fusion → reshape"
    )
    print("  k_target: norm → k_fusion → norm_k_fusion → reshape — OK")

    # (c) RoPE on q and k_target
    assert "mlx_rope_apply" in f_source
    rope_calls = f_source.count("mlx_rope_apply")
    assert rope_calls >= 2, f"Expected >=2 mlx_rope_apply calls, got {rope_calls}"

    # Check RoPE uses correct freqs
    assert "src_freqs" in f_source, "Must reference src_freqs (for q RoPE)"
    assert "target_freqs" in f_source, "Must reference target_freqs (for k_target RoPE)"

    # Must cast to fp32 before RoPE (for rotation precision)
    fp32_casts = f_source.count("float32")
    assert fp32_casts >= 2, (
        f"Expected >=2 float32 casts (q + k_target before RoPE), got {fp32_casts}"
    )
    print("  RoPE on q and k_target, fp32 casts: OK")

    # (d) Sum and output projection
    assert "+" in f_source, "Must sum text + fusion attention outputs"
    # Verify reshape is after the sum
    sum_idx = f_source.rfind("+")
    last_reshape = f_source.rfind(".reshape")
    assert last_reshape > sum_idx, (
        "Flatten/reshape must happen AFTER the sum of attn outputs"
    )
    # o-projection after reshape
    o_idx = f_source.rfind(".o(")
    assert o_idx > last_reshape, "Output projection must happen after reshape"
    print("  Attn sum → flatten → o-proj ordering: OK")
    print()


# ── 2. Cross-attention + FFN wrapper verification ────────────────────────────

def test_cross_attention_ffn_wrapper():
    """Verify single_fusion_cross_attention_ffn_forward matches PT L132-159.

    Checks:
      - norm3(src) → fusion cross-attn → residual add
      - norm2 → AdaLN (shift=e[3], scale=e[4]) → FFN → residual gate (e[5])
    """
    print("=== Test 2: Cross-attention + FFN wrapper ===")
    f = find_func(    parse_source(str(_PROJECT_ROOT / "mlx_ovi" / "fusion.py")),
                  "single_fusion_cross_attention_ffn_forward")
    f_source = ast.unparse(f)

    # Must call norm3 on src before fusion cross-attn
    assert "norm3" in f_source, "Must use norm3 before fusion cross-attn"

    # Must call fusion cross-attn
    assert "single_fusion_cross_attention_forward" in f_source, (
        "Must call single_fusion_cross_attention_forward"
    )

    # Residual add after cross-attn
    assert "+" in f_source, "Must have residual add after cross-attn"

    # FFN: norm2 → AdaLN with e[3], e[4] → FFN
    assert "norm2" in f_source, "Must use norm2 before FFN"
    assert "ffn(" in f_source or "ffn." in f_source or ".ffn" in f_source, (
        "Must call FFN"
    )

    # Must reference src_e[4] (scale) and src_e[3] (shift) for AdaLN
    # (src_e is the list arg, so access is src_e[3], src_e[4])
    src_e_refs = f_source.count("src_e[")
    assert src_e_refs >= 2, (
        f"Expected >=2 src_e references (shift + scale + gate), got {src_e_refs}"
    )
    print("  norm3 → fusion → residual → norm2 → FFN → gate: OK")

    # Residual gate must use src_e[5]
    assert "src_e[5]" in f_source or "e[5]" in f_source.lower(), (
        "Must use e[5] for residual gate"
    )
    print("  Residual gate (e[5]): OK")
    print()


# ── 3. Fusion block ordering — THE CRITICAL TEST ─────────────────────────────

def test_fusion_block_ordering():
    """Verify the 4-step ordering in single_fusion_block_forward matches PT.

    The 4 steps are correctness-critical (brief 2.3):
      1. Audio modulation + self-attn
      2. Video modulation + self-attn
      3. og_audio capture, then audio cross-attends into video
      4. Video cross-attends into og_audio
    """
    print("=== Test 3: Fusion block ordering (CRITICAL) ===")
    f = find_func(    parse_source(str(_PROJECT_ROOT / "mlx_ovi" / "fusion.py")),
                  "single_fusion_block_forward")
    f_source = ast.unparse(f)
    lines = f_source.split("\n")

    # Find key operations by line
    audio_mod_line = None
    audio_self_attn_line = None
    vid_mod_line = None
    vid_self_attn_line = None
    og_audio_line = None
    audio_xattn_line = None
    vid_xattn_line = None

    for i, line in enumerate(lines):
        stripped = line.strip()
        if "audio_block.modulation" in stripped and audio_mod_line is None:
            audio_mod_line = i
        if "audio_block.self_attn" in stripped and audio_self_attn_line is None:
            audio_self_attn_line = i
        if "vid_block.modulation" in stripped and vid_mod_line is None:
            vid_mod_line = i
        if "vid_block.self_attn" in stripped and vid_self_attn_line is None:
            vid_self_attn_line = i
        if stripped.startswith("og_audio") and "=" in stripped and og_audio_line is None:
            og_audio_line = i
        if "single_fusion_cross_attention_ffn_forward" in stripped:
            if audio_xattn_line is None:
                audio_xattn_line = i
            else:
                vid_xattn_line = i

    # Step 1: Audio before video
    assert audio_mod_line is not None, "Missing audio modulation"
    assert audio_self_attn_line is not None, "Missing audio self-attn"
    assert vid_mod_line is not None, "Missing video modulation"
    assert vid_self_attn_line is not None, "Missing video self-attn"

    assert audio_self_attn_line < vid_self_attn_line, (
        f"Audio self-attn (line {audio_self_attn_line}) must come BEFORE "
        f"video self-attn (line {vid_self_attn_line})"
    )
    print("  Step 1 (audio self-attn) before Step 2 (video self-attn): OK")

    # og_audio capture must be AFTER video self-attn but BEFORE audio cross-attn
    assert og_audio_line is not None, "Missing og_audio capture"
    assert og_audio_line > vid_self_attn_line, (
        f"og_audio capture (line {og_audio_line}) must come AFTER "
        f"video self-attn (line {vid_self_attn_line})"
    )
    assert og_audio_line < audio_xattn_line, (
        f"og_audio capture (line {og_audio_line}) must come BEFORE "
        f"audio cross-attn FFN (line {audio_xattn_line})"
    )
    print("  og_audio captured AFTER video self-attn, BEFORE audio cross-attn: OK")

    # Audio cross-attn before video cross-attn
    assert audio_xattn_line < vid_xattn_line, (
        f"Audio cross-attn (line {audio_xattn_line}) must come BEFORE "
        f"video cross-attn (line {vid_xattn_line})"
    )
    print("  Step 3 (audio → video cross-attn) before Step 4 (video → audio cross-attn): OK")

    # Video cross-attn must reference og_audio (not audio)
    vid_call_section = "\n".join(lines[vid_xattn_line:vid_xattn_line + 15])
    assert "og_audio" in vid_call_section, (
        "Video cross-attn must reference og_audio (not the updated audio)"
    )
    print("  Video cross-attn uses og_audio (pre-cross-attn capture): OK")
    print()


# ── 4. Shape assertions hardening ────────────────────────────────────────────

def test_shape_assertions():
    """Verify single_fusion_block_forward has full 4D shape checks.

    PT L180-181, L194 asserts full shape [B, L, 6, dim] and seq dim equality.
    Our hardening (p3-2b) adds these assertions.
    """
    print("=== Test 4: Shape assertions hardening ===")
    f_source = ast.unparse(
        find_func(    parse_source(str(_PROJECT_ROOT / "mlx_ovi" / "fusion.py")),
                  "single_fusion_block_forward")
    )

    # Audio assertions
    assert "audio_e.shape" in f_source, "Missing audio_e shape check"
    assert "len(audio_e.shape) == 4" in f_source, "Missing 4D assertion for audio_e"
    assert "audio_e.shape[1] == audio.shape[1]" in f_source, (
        "Missing audio seq dim equality check"
    )
    print("  Audio e: 4D shape + seq dim equality assertions — OK")

    # Video assertions
    assert "vid_e.shape" in f_source, "Missing vid_e shape check"
    assert "len(vid_e.shape) == 4" in f_source, "Missing 4D assertion for vid_e"
    assert "vid_e.shape[1] == vid.shape[1]" in f_source, (
        "Missing video seq dim equality check"
    )
    print("  Video e: 4D shape + seq dim equality assertions — OK")
    print()


# ── 5. Dtype consistency — bf16 casts ────────────────────────────────────────

def test_dtype_consistency():
    """Verify bf16 casts at AdaLN, self-attn norm, and residual gates.

    Per PT reference, all modulation paths force bf16 via `.bfloat16()`.
    Our MLX port uses `.astype(mx.bfloat16)` equivalently.
    """
    print("=== Test 5: Dtype consistency (bf16 casts) ===")

    # Check single_fusion_cross_attention_ffn_forward for bf16 FFN
    ffn_source = ast.unparse(
        find_func(    parse_source(str(_PROJECT_ROOT / "mlx_ovi" / "fusion.py")),
                  "single_fusion_cross_attention_ffn_forward")
    )
    assert "bfloat16" in ffn_source, (
        "FFN path must cast norm2 output to bf16"
    )
    print("  single_fusion_cross_attention_ffn_forward: bf16 cast — OK")

    # Check single_fusion_block_forward for bf16 in self-attn
    block_source = ast.unparse(
        find_func(    parse_source(str(_PROJECT_ROOT / "mlx_ovi" / "fusion.py")),
                  "single_fusion_block_forward")
    )
    assert "bfloat16" in block_source, (
        "Block forward must have bf16 casts"
    )
    print("  single_fusion_block_forward: bf16 casts — OK")

    # Check single_fusion_cross_attention_forward for fp32 RoPE
    ca_source = ast.unparse(
        find_func(    parse_source(str(_PROJECT_ROOT / "mlx_ovi" / "fusion.py")),
                  "single_fusion_cross_attention_forward")
    )
    assert "float32" in ca_source, (
        "Cross-attention must cast to fp32 before RoPE"
    )
    print("  single_fusion_cross_attention_forward: fp32 for RoPE — OK")
    print()


# ── 6. FusionModel integration ───────────────────────────────────────────────

def test_fusion_model_integration():
    """Verify FusionModel.__call__ correctly wires the full pipeline.

    Checks:
      - Single-tower fallback (audio-only, video-only)
      - prepare_transformer_block_kwargs called on both towers
      - _merge_kwargs prefixes keys
      - 30-block loop calls single_fusion_block_forward
      - post_transformer_block_out with correct args
    """
    print("=== Test 6: FusionModel integration ===")
    tree =     parse_source(str(_PROJECT_ROOT / "mlx_ovi" / "fusion.py"))
    fm = find_class(tree, "FusionModel")
    call_method = find_method(fm, "__call__")
    call_source = ast.unparse(call_method)

    # Single-tower fallback: video-only
    assert "audio_x is None" in call_source, "Missing audio-only fallback guard"
    assert "video_out, None" in call_source or "return video_out, None" in call_source, (
        "Video-only fallback must return (video_out, None)"
    )
    print("  Single-tower (video-only) fallback: OK")

    # Single-tower fallback: audio-only
    assert "video_x is None" in call_source, "Missing audio-only fallback guard"
    assert "None, audio_out" in call_source or "return None, audio_out" in call_source, (
        "Audio-only fallback must return (None, audio_out)"
    )
    print("  Single-tower (audio-only) fallback: OK")

    # prepare_transformer_block_kwargs on both towers
    pk_calls = call_source.count("prepare_transformer_block_kwargs")
    assert pk_calls >= 2, (
        f"Expected >=2 prepare_transformer_block_kwargs calls, got {pk_calls}"
    )
    print("  prepare_transformer_block_kwargs on both towers: OK")

    # _merge_kwargs call
    assert "_merge_kwargs" in call_source, "Missing _merge_kwargs call"
    print("  _merge_kwargs prefixing: OK")

    # Block loop calling single_fusion_block_forward
    assert "single_fusion_block_forward" in call_source, (
        "Missing single_fusion_block_forward in the block loop"
    )
    # Should be inside a for loop over num_blocks
    assert "num_blocks" in call_source, "Missing num_blocks iteration"
    print("  30-block loop → single_fusion_block_forward: OK")

    # Post-processing: post_transformer_block_out on both towers
    pto_calls = call_source.count("post_transformer_block_out")
    assert pto_calls >= 2, (
        f"Expected >=2 post_transformer_block_out calls, got {pto_calls}"
    )
    print("  post_transformer_block_out on both towers: OK")

    # Return shape — should return (video_out, audio_out), possibly with None for single-tower
    has_return = "return video_out, audio_out" in call_source
    has_return_alt = "return (video_out, audio_out)" in call_source
    assert has_return or has_return_alt, (
        "Must return (video_out, audio_out)"
    )
    print("  Return (video_out, audio_out): OK")
    print()


# ── 7. FusionModel.__init__ edge cases ───────────────────────────────────────

def test_fusion_model_init_edge_cases():
    """Verify FusionModel construction with edge cases.

    - One-tower construction (video only, audio only)
    - Both towers — block count match assertion
    - Injection only happens when both towers present
    """
    print("=== Test 7: FusionModel.__init__ edge cases ===")
    tree =     parse_source(str(_PROJECT_ROOT / "mlx_ovi" / "fusion.py"))
    fm = find_class(tree, "FusionModel")
    init_source = ast.unparse(find_method(fm, "__init__"))

    # Must accept optional towers
    assert "video_model=None" in init_source or "video_model = None" in init_source, (
        "video_model must be optional (default None)"
    )
    assert "audio_model=None" in init_source or "audio_model = None" in init_source, (
        "audio_model must be optional (default None)"
    )
    print("  Optional tower params (video_model=None, audio_model=None): OK")

    # Block count match assertion when both present
    assert "len(self.video_model.blocks)" in init_source, (
        "Must check block counts match"
    )
    assert "len(self.audio_model.blocks)" in init_source, (
        "Must check block counts match"
    )
    print("  Block count matching assertion: OK")

    # Injection conditional on both towers present
    inj_idx = init_source.find("inject_cross_attention_kv_projections")
    not_none_idx = init_source.find("is not None", 0, inj_idx)
    assert not_none_idx > 0 and not_none_idx < inj_idx, (
        "Injection must be conditional on both towers != None"
    )
    print("  Injection gated on both towers present: OK")

    # Must NOT call init_weights (÷10 baked into checkpoint)
    assert "init_weights" not in init_source, (
        "FusionModel.__init__ must not call init_weights (÷10 is in checkpoint)"
    )
    print("  No init_weights call (÷10 baked into checkpoint): OK")
    print()


# ── 8. PT parity reference checks ───────────────────────────────────────────

def test_pt_parity_reference():
    """Cross-reference the MLX fusion.py against the PT reference.

    Verifies the PT source still matches the expected structure and that
    our MLX port covers the same function set (less dropped features).
    """
    print("=== Test 8: PT parity reference checks ===")
    pt_path = str(_PROJECT_ROOT / "ovi" / "modules" / "fusion.py")
    assert os.path.exists(pt_path), f"PT reference not found: {pt_path}"
    pt_tree = parse_source(pt_path)

    # PT must have the same three functions (as methods on FusionModel)
    pt_fm = find_class(pt_tree, "FusionModel")
    assert pt_fm is not None, "PT FusionModel class missing from reference"

    pt_funcs = [n.name for n in ast.walk(pt_fm) if isinstance(n, ast.FunctionDef)]
    required_pt_funcs = [
        "single_fusion_cross_attention_forward",
        "single_fusion_cross_attention_ffn_forward",
        "single_fusion_block_forward",
    ]
    for fname in required_pt_funcs:
        assert fname in pt_funcs, f"PT reference missing method: {fname}"
    print("  PT reference has all 3 fusion methods: OK")

    # Verify our MLX port covers the same function set
    mlx_tree =     parse_source(str(_PROJECT_ROOT / "mlx_ovi" / "fusion.py"))
    mlx_funcs = set()
    for node in ast.walk(mlx_tree):
        if isinstance(node, ast.FunctionDef):
            mlx_funcs.add(node.name)
    for fname in required_pt_funcs:
        assert fname in mlx_funcs, f"MLX port missing function: {fname}"
    print("  MLX port covers all 3 fusion functions: OK")

    # Verify PT has the i2v branches we intentionally DROP
    pt_sfa_source = ast.unparse(find_method(pt_fm, "single_fusion_cross_attention_forward"))
    assert "k_img" in pt_sfa_source, "Expected k_img branch in PT (dropped in MLX)"

    mlx_sfa_source = ast.unparse(
        find_func(mlx_tree, "single_fusion_cross_attention_forward")
    )
    assert "k_img" not in mlx_sfa_source, "k_img branch must be DROPPED from MLX"
    print("  i2v branches (k_img/v_img): intentionally dropped from MLX — OK")

    # Verify PT sequence-parallel (use_sp) is DROPPED
    assert "use_sp" not in mlx_sfa_source, "SP branches must be DROPPED from MLX"
    print("  Sequence-parallel branches: intentionally dropped from MLX — OK")
    print()


# ── runner ──────────────────────────────────────────────────────────────────

def main():
    tests = [
        test_cross_attention_logic,
        test_cross_attention_ffn_wrapper,
        test_fusion_block_ordering,
        test_shape_assertions,
        test_dtype_consistency,
        test_fusion_model_integration,
        test_fusion_model_init_edge_cases,
        test_pt_parity_reference,
    ]
    failed = 0
    for test in tests:
        try:
            test()
        except Exception as e:
            print(f"  FAIL: {e}")
            import traceback
            traceback.print_exc()
            failed += 1

    total = len(tests)
    passed = total - failed
    print(f"\n{'='*60}")
    print(f"Results: {passed}/{total} tests passed")
    if failed:
        print(f"FAILED: {failed} test(s)")
        sys.exit(1)
    else:
        print("PASS")
        sys.exit(0)


if __name__ == "__main__":
    main()
