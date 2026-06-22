"""SDPA wrapper replacing flash_attn for the Ovi DiT towers.

    Source: ovi/modules/attention.py (flash / SDPA attention)
    Brief:  §4 (MLX capability map) and Hard rule §0.4 (drop flash_attn/CUDA)

The PyTorch reference dispatches to ``flash_attn`` /
``torch.nn.functional.scaled_dot_product_attention``. On a single Mac there is
no CUDA and no flash_attn, so this thin wrapper routes all attention through
``mx.fast.scaled_dot_product_attention``, matching Ovi's masking/scale semantics.

Layout note: PT flash_attn uses [B, L, N, C]; MLX SDPA uses [B, N, L, C].
This module handles the transpose lazily at the SDPA call site.

Masking: Ovi uses ``k_lens`` (variable-length key sequences) for self-attention
padding.  We build an additive mask that sets padded positions to -inf.
"""

from __future__ import annotations

import math

import mlx.core as mx


def sdpa_attention(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    *,
    scale: float | None = None,
    k_lens: mx.array | None = None,
    q_lens: mx.array | None = None,
    causal: bool = False,
) -> mx.array:
    """Scaled-dot-product attention via ``mx.fast.scaled_dot_product_attention``.

    Replaces ``flash_attention`` from ovi/modules/attention.py. Accepts the same
    [B, L, N, C] tensor layout as the PT reference and handles the
    [B, L, N, C] → [B, N, L, C] transpose internally.

    Args:
        q: query  tensor, shape [B, Lq, num_heads, head_dim].
        k: key    tensor, shape [B, Lk, num_heads, head_dim].
        v: value  tensor, shape [B, Lk, num_heads, head_dim].
        scale: softmax scale; defaults to head_dim ** -0.5 when None.
        k_lens: optional [B] int array — actual key lengths (beyond which
                positions are padding and should be masked).
        q_lens: optional [B] int array — actual query lengths (padding mask).
        causal: whether to apply a causal mask (Ovi towers are non-causal).

    Returns:
        Attention output, shape [B, Lq, num_heads, head_dim].
    """
    if scale is None:
        scale = q.shape[-1] ** -0.5

    # Save input dtype for casting back
    in_dtype = q.dtype

    # MLX SDPA expects bfloat16 or float32; bf16 is fine for Ovi
    q = q.astype(mx.bfloat16)
    k = k.astype(mx.bfloat16)
    v = v.astype(mx.bfloat16)

    # Build mask from k_lens / q_lens
    mask = _build_var_len_mask(q.shape[1], k.shape[1], k_lens, q_lens)
    if mask is not None:
        mask = mask.astype(q.dtype)

    # Transpose from PT layout [B, L, N, C] → MLX layout [B, N, L, C]
    q = mx.transpose(q, (0, 2, 1, 3))
    k = mx.transpose(k, (0, 2, 1, 3))
    v = mx.transpose(v, (0, 2, 1, 3))

    out = mx.fast.scaled_dot_product_attention(
        q, k, v,
        scale=scale,
        mask=mask,
    )

    # Transpose back: [B, N, L, C] → [B, L, N, C]
    out = mx.transpose(out, (0, 2, 1, 3))
    return out.astype(in_dtype)


def _build_var_len_mask(
    Lq: int,
    Lk: int,
    k_lens: mx.array | None,
    q_lens: mx.array | None,
) -> mx.array | None:
    """Build an additive mask (0 for valid, -inf for padding) for SDPA.

    When neither ``k_lens`` nor ``q_lens`` is provided, returns None (no mask).
    """
    if k_lens is None and q_lens is None:
        return None

    lens = k_lens if k_lens is not None else q_lens
    assert lens is not None  # both can't be None (guarded above)
    B = lens.shape[0]

    # Build [B, N, Lq, Lk] mask — squeeze the N dim to 1 so it broadcasts
    mask = mx.zeros((B, 1, Lq, Lk), dtype=mx.float32)

    if k_lens is not None:
        # Mask key positions beyond k_lens
        k_indices = mx.arange(Lk, dtype=mx.int32)  # [Lk]
        k_len_expanded = k_lens[:, None]             # [B, 1]
        k_mask = k_indices[None, :] >= k_len_expanded  # [B, Lk]
        mask = mask + mx.where(
            k_mask[:, None, None, :],   # [B, 1, 1, Lk]
            mx.array(float("-inf"), dtype=mx.float32),
            mx.array(0.0, dtype=mx.float32),
        )

    if q_lens is not None:
        q_indices = mx.arange(Lq, dtype=mx.int32)
        q_len_expanded = q_lens[:, None]
        q_mask = q_indices[None, :] >= q_len_expanded
        mask = mask + mx.where(
            q_mask[:, None, :, None],
            mx.array(float("-inf"), dtype=mx.float32),
            mx.array(0.0, dtype=mx.float32),
        )

    return mask
