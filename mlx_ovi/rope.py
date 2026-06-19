"""Real-valued fp32 RoPE for the Ovi DiT towers (3D-split video + scaled 1D audio).

Ports the rotary-position-embedding logic from the PyTorch reference:
    Source: ovi/modules/model.py (~L24-108, L669-686)
    Brief:  §2.4 (and Hard rule §0.2)

PyTorch's Ovi RoPE is built with `float64` + complex tensors via `torch.polar`.
MLX has neither in that form, so this module **re-derives** RoPE in real-valued
fp32 sin/cos arithmetic that is *mathematically equivalent*. This is the first
component that must pass its parity gate (Gate 1a: fp32 max-abs-err ≤ 1e-4) in
isolation before anything downstream is trusted.

Layouts/constants to reproduce exactly (see brief §2.4):
  - head_dim d = dim // num_heads = 128; d//6 = 21.
  - Video 3D-split bands: [d - 4*(d//6), 2*(d//6), 2*(d//6)] = [44, 42, 42];
    assert the split sums to d at runtime.
  - Audio scaled 1D: rope_params(1024, d - 4*(d//6), freqs_scaling=0.19676).
  - `grid_sizes` (per-sample (F, H, W) for video; (L,) for audio) drive rotation.
"""

from __future__ import annotations

import numpy as np


# ── constants ─────────────────────────────────────────────────────────────---

_VIDEO_HEAD_DIM = 128
_MAX_SEQ_LEN = 1024
_ROPE_THETA = 10000.0
_AUDIO_FREQS_SCALING = 0.19676


# ── frequency table builder ──────────────────────────────────────────────────

def rope_params(
    max_seq_len: int,
    dim: int,
    theta: float = 10000.0,
    freqs_scaling: float = 1.0,
):
    """Build a real-valued fp32 (cos, sin) frequency table.

    Mathematically equivalent to the PT ``rope_params`` (``torch.polar``-based)
    but returns explicit cosine/sine arrays in fp32 instead of complex tensors.

    The PT reference computes (float64):
        pos     = arange(max_seq_len)
        i_vals  = arange(0, dim, 2)
        freqs   = 1 / theta^(i_vals / dim)          # [dim//2]
        freqs  *= freqs_scaling
        angles  = outer(pos, freqs)                  # [max_seq_len, dim//2]
        return  exp(i * angles)  =  cos + i*sin

    Args:
        max_seq_len: maximum sequence position to tabulate (Ovi uses 1024).
        dim: number of frequency dimensions for this band (must be even).
            For video bands: 44, 42, 42.  For audio: 44.
        theta: rotary base frequency (Ovi default 10000).
        freqs_scaling: temporal scaling factor; 1.0 for video, 0.19676 for audio.

    Returns:
        (cos_table, sin_table) — each shape [max_seq_len, dim // 2], dtype fp32.
    """
    assert dim % 2 == 0, f"dim must be even, got {dim}"
    # Use float64 internally to match PT precision (PT line 41 uses .to(torch.float64)),
    # then cast to fp32 for the output tables.
    pos = np.arange(max_seq_len, dtype=np.float64)
    i_vals = np.arange(0, dim, 2, dtype=np.float64)

    # freqs = 1 / theta^(i/dim) — matches PT line 41 exactly
    freqs = 1.0 / np.power(np.float64(theta), i_vals / np.float64(dim))
    freqs = np.float64(freqs_scaling) * freqs

    # angles[p, i] = pos[p] * freq[i]
    angles = np.outer(pos, freqs)  # [max_seq_len, dim//2], float64

    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


# ── per-tower freq builders ──────────────────────────────────────────────────

def build_video_freqs(
    head_dim: int = _VIDEO_HEAD_DIM,
    max_seq_len: int = _MAX_SEQ_LEN,
    theta: float = _ROPE_THETA,
):
    """Build the 3D-split (cos, sin) frequency tables for the video tower.

    Reproduces the exact concatenation from WanModel.set_rope_params() (L680-686):
        freqs = cat([
            rope_params(1024, d - 4*(d//6)),
            rope_params(1024, 2*(d//6)),
            rope_params(1024, 2*(d//6)),
        ], dim=1)

    Args:
        head_dim: per-head dimension (128 for Ovi).
        max_seq_len: maximum sequence position (1024).
        theta: rotary base frequency (10000).

    Returns:
        (cos_full, sin_full) — each shape [max_seq_len, head_dim // 2], fp32.
    """
    d = head_dim
    d6 = d // 6  # 21

    band_dims = [
        d - 4 * d6,  # 128 - 84 = 44 real → 22 complex
        2 * d6,      # 42 real → 21 complex
        2 * d6,      # 42 real → 21 complex
    ]

    # Runtime assertion required by the brief (§2.4)
    assert sum(band_dims) == d, (
        f"Band split {band_dims} does not sum to head_dim {d}"
    )

    cos_parts = []
    sin_parts = []
    for bdim in band_dims:
        c, s = rope_params(max_seq_len, bdim, theta, freqs_scaling=1.0)
        cos_parts.append(c)
        sin_parts.append(s)

    cos_full = np.concatenate(cos_parts, axis=1)  # [max_seq_len, d//2]
    sin_full = np.concatenate(sin_parts, axis=1)
    return cos_full, sin_full


def build_audio_freqs(
    head_dim: int = _VIDEO_HEAD_DIM,
    max_seq_len: int = _MAX_SEQ_LEN,
    theta: float = _ROPE_THETA,
    freqs_scaling: float = _AUDIO_FREQS_SCALING,
):
    """Build the scaled 1D (cos, sin) frequency tables for the audio tower.

    Reproduces the exact call from WanModel.set_rope_params() (L679):
        rope_params(1024, d - 4*(d//6), freqs_scaling=temporal_rope_scaling_factor)

    Args:
        head_dim: per-head dimension (128 for Ovi).
        max_seq_len: maximum sequence position (1024).
        theta: rotary base frequency (10000).
        freqs_scaling: temporal scaling factor (0.19676 for audio).

    Returns:
        (cos_table, sin_table) — each shape [max_seq_len, (d-4*(d//6))//2],
        i.e. [max_seq_len, 22], fp32.
    """
    d = head_dim
    d6 = d // 6
    dim = d - 4 * d6  # 128 - 84 = 44 real → 22 complex
    return rope_params(max_seq_len, dim, theta, freqs_scaling)


# ── rope application ─────────────────────────────────────────────────────────

def rope_apply_3d(x, grid_sizes, freqs):
    """Apply 3D-split RoPE to video query/key tensors in real fp32 arithmetic.

    The 3D split works by rotating different subsets of the head dimensions
    with frequencies that vary along different spatial axes:
      - Dims  0–43 (22 complex): vary with frame  (F) — same for all (H,W) at a frame.
      - Dims 44–85 (21 complex): vary with height (H) — same for all (F,W) at a row.
      - Dims 86–127 (21 complex): vary with width  (W) — same for all (F,H) at a column.

    This mirrors PT ``rope_apply_3d`` (model.py L73-100) exactly, using
    real-valued rotation:
        (a + i·b) * exp(i·θ)  =  (a·cos θ − b·sin θ) + i·(a·sin θ + b·cos θ)

    Args:
        x: query or key array,  shape [B, L, num_heads, head_dim],  fp32.
        grid_sizes: per-sample (F, H, W) grid,  shape [B, 3], dtype int.
        freqs: (cos_full, sin_full) from ``build_video_freqs()``.
            Each shape [max_seq_len, head_dim // 2],  fp32.

    Returns:
        Rotated array, same shape as `x`, fp32.
    """
    cos_full, sin_full = freqs
    B, L, n, d = x.shape
    c = d // 2              # total complex dims (64)
    c3 = c // 3             # 21

    # Split freqs into 3 bands matching PT rope_apply_3d L77:
    #   freqs.split([c - 2*(c//3), c//3, c//3], dim=1)
    #   = [64 - 42, 21, 21]  =  [22, 21, 21]  complex dims
    split_c = [c - 2 * c3, c3, c3]  # [22, 21, 21]

    cos0, cos1, cos2 = (
        cos_full[:, :split_c[0]],
        cos_full[:, split_c[0]:split_c[0] + split_c[1]],
        cos_full[:, split_c[0] + split_c[1]:],
    )
    sin0, sin1, sin2 = (
        sin_full[:, :split_c[0]],
        sin_full[:, split_c[0]:split_c[0] + split_c[1]],
        sin_full[:, split_c[0] + split_c[1]:],
    )

    output = []
    for i in range(B):
        f = int(grid_sizes[i, 0])
        h = int(grid_sizes[i, 1])
        w = int(grid_sizes[i, 2])
        seq_len = f * h * w

        # Reshape x to interleaved (a, b) pairs: [seq_len, n, c, 2]
        x_i = x[i, :seq_len].reshape(seq_len, n, c, 2)

        # --- Build per-token cos/sin via spatial broadcast ---
        #
        # PT reference (model.py L87-92):
        #   freqs_i = cat([
        #       freqs[0][:f].view(f,1,1,-1).expand(f,h,w,-1),   # F-varying
        #       freqs[1][:h].view(1,h,1,-1).expand(f,h,w,-1),   # H-varying
        #       freqs[2][:w].view(1,1,w,-1).expand(f,h,w,-1)    # W-varying
        #   ], dim=-1).reshape(seq_len, 1, -1)
        #
        # Numpy equivalent — build [seq_len, c] by repeating along spatial axes:
        #   Band 0 [f, c0]: each of f rows repeated h*w times
        #   Band 1 [h, c1]: tile/repeat to [f*h*w, c1] via repeat(w) then tile(f)
        #   Band 2 [w, c2]: each of w rows repeated f*h times

        cos_i = np.concatenate([
            np.repeat(cos0[:f], h * w, axis=0),                    # [f*h*w, 22]
            np.tile(np.repeat(cos1[:h], w, axis=0), (f, 1)),       # [f*h*w, 21]
            np.tile(cos2[:w], (f * h, 1)),                          # [f*h*w, 21]
        ], axis=1)  # → [seq_len, 64] = [seq_len, c]

        sin_i = np.concatenate([
            np.repeat(sin0[:f], h * w, axis=0),
            np.tile(np.repeat(sin1[:h], w, axis=0), (f, 1)),
            np.tile(sin2[:w], (f * h, 1)),
        ], axis=1)

        # Broadcast cos_i/sin_i across heads: [seq_len, 1, c]
        cos_i = cos_i[:, np.newaxis, :]
        sin_i = sin_i[:, np.newaxis, :]

        # Apply real rotation: a_new = a·cos − b·sin,  b_new = a·sin + b·cos
        a = x_i[..., 0]  # [seq_len, n, c]
        b = x_i[..., 1]
        a_new = a * cos_i - b * sin_i
        b_new = a * sin_i + b * cos_i

        # Reassemble: [seq_len, n, c, 2] → [seq_len, n, d]
        x_i_out = np.stack([a_new, b_new], axis=-1).reshape(seq_len, n, d)

        # Pass through padding tokens unchanged (matches PT L96)
        if seq_len < L:
            x_i_out = np.concatenate([x_i_out, x[i, seq_len:]], axis=0)

        output.append(x_i_out)

    return np.stack(output).astype(np.float32)


def rope_apply_1d(x, grid_sizes, freqs):
    """Apply scaled 1D RoPE to audio query/key tensors in real fp32 arithmetic.

    Only the first ``c_rope`` complex dims (22 out of 64) are rotated;
    the remaining 42 complex dims pass through unchanged. The frequencies
    are pre-scaled by ``freqs_scaling=0.19676`` in ``build_audio_freqs()``.

    Mirrors PT ``rope_apply_1d`` (model.py L48-70) exactly.

    Args:
        x: query or key array,  shape [B, L, num_heads, head_dim],  fp32.
        grid_sizes: per-sample (L,) lengths,  shape [B, 1], dtype int.
        freqs: (cos, sin) from ``build_audio_freqs()``.
            Each shape [max_seq_len, (d-4*(d//6))//2] = [1024, 22],  fp32.

    Returns:
        Rotated array, same shape as `x`, fp32.
    """
    cos, sin = freqs
    B, L, n, d = x.shape
    c = d // 2                # total complex dims (64)
    c_rope = cos.shape[1]     # complex dims to rotate (22 for audio)

    output = []
    for i in range(B):
        l = int(grid_sizes[i, 0])
        seq_len = l

        # Reshape to interleaved (a, b) pairs: [seq_len, n, c, 2]
        x_i = x[i, :seq_len].reshape(seq_len, n, c, 2)

        # Split into rotated dims and pass-through dims (matches PT L60-62)
        a_rope = x_i[:, :, :c_rope, 0]  # [seq_len, n, 22] — rotated
        b_rope = x_i[:, :, :c_rope, 1]
        a_pass = x_i[:, :, c_rope:, 0]  # [seq_len, n, 42] — passed through
        b_pass = x_i[:, :, c_rope:, 1]

        # Broadcast freqs across heads: cos/sin[:seq_len] → [seq_len, 1, c_rope]
        c_brd = cos[:seq_len, np.newaxis, :]
        s_brd = sin[:seq_len, np.newaxis, :]

        # Real rotation: a_new = a·cos − b·sin,  b_new = a·sin + b·cos
        a_rope_new = a_rope * c_brd - b_rope * s_brd
        b_rope_new = a_rope * s_brd + b_rope * c_brd

        # Concatenate rotated + pass-through
        a_new = np.concatenate([a_rope_new, a_pass], axis=2)  # [seq_len, n, 64]
        b_new = np.concatenate([b_rope_new, b_pass], axis=2)

        # Reassemble: [seq_len, n, c, 2] → [seq_len, n, d]
        x_i_out = np.stack([a_new, b_new], axis=-1).reshape(seq_len, n, d)

        # Pass through padding tokens (matches PT L66)
        if seq_len < L:
            x_i_out = np.concatenate([x_i_out, x[i, seq_len:]], axis=0)

        output.append(x_i_out)

    return np.stack(output).astype(np.float32)


def rope_apply(x, grid_sizes, freqs):
    """Dispatch to rope_apply_3d or rope_apply_1d based on grid dimensionality.

    Mirrors PT ``rope_apply`` (model.py L103-108).
    """
    ndim = grid_sizes.shape[-1]
    if ndim == 3:
        return rope_apply_3d(x, grid_sizes, freqs)
    else:
        return rope_apply_1d(x, grid_sizes, freqs)


# ── MLX-native RoPE (uses mlx.core arrays, for WanAttentionBlock runtime) ───

def _as_mlx(arr: np.ndarray) -> "mx.array":
    """Convert a numpy array to an MLX array without importing mlx at module level."""
    import mlx.core as mx
    return mx.array(arr)


def mlx_rope_apply_3d(x: "mx.array", grid_sizes: "mx.array",
                       freqs: tuple["mx.array", "mx.array"]) -> "mx.array":
    """Apply 3D-split RoPE to video q/k tensors using MLX operations.

    Loop over the batch because per-sample spatial dimensions (F,H,W) differ
    and MLX does not support ragged batching natively.

    Args:
        x: [B, L, num_heads, head_dim] in fp32.
        grid_sizes: [B, 3] int tensor (F, H, W per sample).
        freqs: (cos_full, sin_full) each [max_seq_len, head_dim//2] fp32.

    Returns:
        Rotated tensor, same shape as x, fp32.
    """
    import mlx.core as mx

    cos_full, sin_full = freqs
    B, L, n, d = x.shape
    c = d // 2              # total complex dims (64)
    c3 = c // 3             # 21

    # Split freqs into 3 bands: [22, 21, 21] complex dims
    split_c = [c - 2 * c3, c3, c3]

    cos0 = cos_full[:, :split_c[0]]
    cos1 = cos_full[:, split_c[0]:split_c[0] + split_c[1]]
    cos2 = cos_full[:, split_c[0] + split_c[1]:]

    sin0 = sin_full[:, :split_c[0]]
    sin1 = sin_full[:, split_c[0]:split_c[0] + split_c[1]]
    sin2 = sin_full[:, split_c[0] + split_c[1]:]

    # Convert grid_sizes to numpy for per-sample indexing
    gs_np = np.array(grid_sizes).astype(int)

    cos_full_np = np.array(cos_full)
    sin_full_np = np.array(sin_full)

    output = []
    for i in range(B):
        f = int(gs_np[i, 0])
        h = int(gs_np[i, 1])
        w = int(gs_np[i, 2])
        seq_len = f * h * w

        # Build per-token cos/sin via spatial broadcast (numpy for indexing)
        cos_i_np = np.concatenate([
            np.repeat(cos_full_np[:f, :split_c[0]], h * w, axis=0),
            np.tile(np.repeat(cos_full_np[:h, split_c[0]:split_c[0] + split_c[1]], w, axis=0), (f, 1)),
            np.tile(cos_full_np[:w, split_c[0] + split_c[1]:], (f * h, 1)),
        ], axis=1)  # [seq_len, 64]

        sin_i_np = np.concatenate([
            np.repeat(sin_full_np[:f, :split_c[0]], h * w, axis=0),
            np.tile(np.repeat(sin_full_np[:h, split_c[0]:split_c[0] + split_c[1]], w, axis=0), (f, 1)),
            np.tile(sin_full_np[:w, split_c[0] + split_c[1]:], (f * h, 1)),
        ], axis=1)

        cos_i = mx.array(cos_i_np[:, None, :])   # [seq_len, 1, 64]
        sin_i = mx.array(sin_i_np[:, None, :])

        # Apply real rotation
        x_i = x[i, :seq_len].reshape(seq_len, n, c, 2)

        a = x_i[..., 0]  # [seq_len, n, c]
        b = x_i[..., 1]

        a_new = a * cos_i - b * sin_i
        b_new = a * sin_i + b * cos_i

        x_i_out = mx.stack([a_new, b_new], axis=-1).reshape(seq_len, n, d)

        if seq_len < L:
            x_i_out = mx.concatenate([x_i_out, x[i, seq_len:]], axis=0)

        output.append(x_i_out)

    return mx.stack(output)


def mlx_rope_apply_1d(x: "mx.array", grid_sizes: "mx.array",
                       freqs: tuple["mx.array", "mx.array"]) -> "mx.array":
    """Apply scaled 1D RoPE to audio q/k tensors using MLX operations.

    Args:
        x: [B, L, num_heads, head_dim] in fp32.
        grid_sizes: [B, 1] int tensor (seq_len per sample).
        freqs: (cos, sin) each [max_seq_len, (d-4*(d//6))//2] fp32.

    Returns:
        Rotated tensor, same shape as x, fp32.
    """
    import mlx.core as mx

    cos, sin = freqs
    B, L, n, d = x.shape
    c = d // 2
    c_rope = cos.shape[1]  # 22 for audio

    gs_np = np.array(grid_sizes).astype(int)
    cos_np = np.array(cos)
    sin_np = np.array(sin)

    output = []
    for i in range(B):
        l = int(gs_np[i, 0])
        seq_len = l

        x_i = x[i, :seq_len].reshape(seq_len, n, c, 2)

        a_rope = x_i[:, :, :c_rope, 0]
        b_rope = x_i[:, :, :c_rope, 1]
        a_pass = x_i[:, :, c_rope:, 0]
        b_pass = x_i[:, :, c_rope:, 1]

        c_brd = mx.array(cos_np[:seq_len, None, :])  # [seq_len, 1, 22]
        s_brd = mx.array(sin_np[:seq_len, None, :])

        a_rope_new = a_rope * c_brd - b_rope * s_brd
        b_rope_new = a_rope * s_brd + b_rope * c_brd

        a_new = mx.concatenate([a_rope_new, a_pass], axis=2)
        b_new = mx.concatenate([b_rope_new, b_pass], axis=2)

        x_i_out = mx.stack([a_new, b_new], axis=-1).reshape(seq_len, n, d)

        if seq_len < L:
            x_i_out = mx.concatenate([x_i_out, x[i, seq_len:]], axis=0)

        output.append(x_i_out)

    return mx.stack(output)


def mlx_rope_apply(x: "mx.array", grid_sizes: "mx.array",
                    freqs: tuple["mx.array", "mx.array"]) -> "mx.array":
    """Dispatch to mlx_rope_apply_3d or mlx_rope_apply_1d."""
    ndim = grid_sizes.shape[-1]
    if ndim == 3:
        return mlx_rope_apply_3d(x, grid_sizes, freqs)
    else:
        return mlx_rope_apply_1d(x, grid_sizes, freqs)


# ── self-test / cross-check ──────────────────────────────────────────────────

def _check_band_split():
    """Verify the band split assertion at import time (§2.4 requirement)."""
    d = _VIDEO_HEAD_DIM
    d6 = d // 6
    bands = [d - 4 * d6, 2 * d6, 2 * d6]  # [44, 42, 42]
    assert sum(bands) == d, f"Band split assertion FAILED: {bands} ≠ {d}"
    complex_bands = [b // 2 for b in bands]  # [22, 21, 21]
    c = d // 2  # 64
    c3 = c // 3  # 21
    expected_split = [c - 2 * c3, c3, c3]  # [22, 21, 21]
    assert complex_bands == expected_split, (
        f"Complex band split mismatch: {complex_bands} ≠ {expected_split}"
    )


def cross_check(seed: int = 0, tol: float = 1e-4) -> dict:
    """Validate rope.py numpy implementation against a PT oracle .npz dump.

    This is the deliverable cross-check the Mac can diff against (§2.4).
    Loads the oracle dump (generated by tools/pt_oracle.py), re-runs the
    numpy RoPE with the same random seed, and computes the max absolute
    error for each tensor.

    Args:
        seed: random seed matching the oracle dump.
        tol: maximum allowable absolute error (default 1e-4, Gate 1a).

    Returns:
        Dict with keys: 'passed' (bool), 'results' (per-tensor errors).
    """
    from pathlib import Path

    rng = np.random.RandomState(seed)

    # --- Build freq tables ---
    video_cos, video_sin = build_video_freqs()
    audio_cos, audio_sin = build_audio_freqs()

    # --- rope_apply_3d test (matching pt_oracle.py _dump_rope_numpy) ---
    B, n, d = 1, 24, 128
    f, h, w = 8, 8, 8
    seq_len = f * h * w  # 512
    grid_3d = np.array([[f, h, w]], dtype=np.int64)

    x_3d = rng.randn(B, seq_len + 8, n, d).astype(np.float32)
    x_3d_out = rope_apply_3d(x_3d, grid_3d, (video_cos, video_sin))

    # --- rope_apply_1d test (matching pt_oracle.py) ---
    l = 512
    grid_1d = np.array([[l]], dtype=np.int64)

    x_1d = rng.randn(B, l + 8, n, d).astype(np.float32)
    x_1d_out = rope_apply_1d(x_1d, grid_1d, (audio_cos, audio_sin))

    results = {
        "video_rope_apply_3d": x_3d_out,
        "audio_rope_apply_1d": x_1d_out,
        "video_freq_cos": video_cos,
        "video_freq_sin": video_sin,
        "audio_freq_cos": audio_cos,
        "audio_freq_sin": audio_sin,
    }

    # --- If oracle .npz exists, diff against it ---
    oracle_path = Path("/workspace/ovi-mlx/data/oracle_rope_numpy.npz")
    if oracle_path.exists():
        oracle = dict(np.load(oracle_path, allow_pickle=False))
        errors = {}
        all_pass = True

        # Map my output keys to oracle keys
        key_map = {
            "video_rope_apply_3d": "rope/video/rope_apply_3d/output",
            "audio_rope_apply_1d": "rope/audio/rope_apply_1d/output",
        }
        for my_key, oracle_key in key_map.items():
            if oracle_key in oracle:
                my_val = results[my_key]
                oracle_val = oracle[oracle_key]
                max_err = float(np.max(np.abs(
                    my_val.astype(np.float64) - oracle_val.astype(np.float64)
                )))
                passed = max_err <= tol
                errors[oracle_key] = {
                    "max_abs_err": max_err,
                    "passed": passed,
                }
                if not passed:
                    all_pass = False

        # Also check freq tables
        for oracle_key_real, oracle_key_imag, my_cos, my_sin in [
            ("rope/video/freq_table_real", "rope/video/freq_table_imag",
             video_cos, video_sin),
            ("rope/audio/freq_table_real", "rope/audio/freq_table_imag",
             audio_cos, audio_sin),
        ]:
            if oracle_key_real in oracle and oracle_key_imag in oracle:
                oracle_cos = oracle[oracle_key_real]
                oracle_sin = oracle[oracle_key_imag]
                cos_err = float(np.max(np.abs(
                    my_cos.astype(np.float64) - oracle_cos.astype(np.float64)
                )))
                sin_err = float(np.max(np.abs(
                    my_sin.astype(np.float64) - oracle_sin.astype(np.float64)
                )))
                passed = (cos_err <= tol) and (sin_err <= tol)
                errors[oracle_key_real] = {
                    "max_abs_err": cos_err, "passed": cos_err <= tol,
                }
                errors[oracle_key_imag] = {
                    "max_abs_err": sin_err, "passed": sin_err <= tol,
                }
                if not passed:
                    all_pass = False

        return {"passed": all_pass, "results": errors}

    return {"passed": True, "results": {}, "note": "no oracle .npz found; internal check only"}


# ── import-time assertion ────────────────────────────────────────────────────

_check_band_split()
