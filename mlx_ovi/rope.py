"""Real-valued fp32 RoPE for the Ovi DiT towers (3D-split video + scaled 1D audio).

Ports the rotary-position-embedding logic from the PyTorch reference:
    Source: ovi/modules/model.py (~L24-108)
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


def rope_params(max_seq_len, dim, theta: float = 10000.0, freqs_scaling: float = 1.0):
    """Build a real-valued fp32 (cos, sin) frequency table.

    Equivalent to the PT `rope_params` (`torch.polar`-based) but returns explicit
    cosine/sine tables in fp32 instead of complex tensors.

    Args:
        max_seq_len: maximum sequence position to tabulate (Ovi uses 1024).
        dim: number of frequency dimensions for this band (must be even).
        theta: rotary base frequency (Ovi default 10000).
        freqs_scaling: temporal scaling factor; 1.0 for video, 0.19676 for audio.

    Returns:
        A (cos, sin) pair of fp32 arrays of shape [max_seq_len, dim // 2] (TBD).
    """
    # TODO(brief §2.4): build fp32 freq table; replace torch.polar/complex path.
    raise NotImplementedError("rope_params: see brief §2.4")


def rope_apply_3d(x, grid_sizes, freqs):
    """Apply 3D-split RoPE to video query/key tensors.

    Splits the per-head dim into (F, H, W) bands [44, 42, 42] for d=128 and
    rotates each band according to the per-sample grid. Mirrors PT `rope_apply`
    for the video tower.

    Args:
        x: query or key array, shape [B, L, num_heads, head_dim].
        grid_sizes: per-sample (F, H, W) grid sizes driving the rotation.
        freqs: concatenated (cos, sin) bands from `rope_params` for video.

    Returns:
        The rotated array, same shape as `x`, in fp32.
    """
    # TODO(brief §2.4): real-valued 3D-split rotation; assert band split == d.
    raise NotImplementedError("rope_apply_3d: see brief §2.4")


def rope_apply_1d(x, grid_sizes, freqs):
    """Apply scaled 1D RoPE to audio query/key tensors (freqs_scaling=0.19676).

    Mirrors PT `rope_apply` for the audio tower, where positions are scaled by
    `temporal_rope_scaling_factor=0.19676`.

    Args:
        x: query or key array, shape [B, L, num_heads, head_dim].
        grid_sizes: per-sample (L,) lengths driving the rotation.
        freqs: (cos, sin) table from `rope_params(..., freqs_scaling=0.19676)`.

    Returns:
        The rotated array, same shape as `x`, in fp32.
    """
    # TODO(brief §2.4): real-valued scaled 1D rotation (audio factor 0.19676).
    raise NotImplementedError("rope_apply_1d: see brief §2.4")
