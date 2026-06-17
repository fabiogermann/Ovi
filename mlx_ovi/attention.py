"""SDPA wrapper replacing flash_attn for the Ovi towers.

    Source: ovi/modules/attention.py (flash / SDPA attention)
    Brief:  §4 (MLX capability map) and Hard rule §0.4 (drop flash_attn/CUDA)

The PyTorch reference dispatches to `flash_attn`/`torch.nn.functional.
scaled_dot_product_attention`. On a single Mac there is no CUDA and no
flash_attn, so this thin wrapper routes all attention through
`mx.fast.scaled_dot_product_attention`, matching Ovi's masking/scale semantics.
"""

from __future__ import annotations


def attention(q, k, v, *, scale=None, mask=None, causal: bool = False):
    """Scaled-dot-product attention over MLX arrays (flash_attn replacement).

    Args:
        q: query array, shape [B, num_heads, Lq, head_dim].
        k: key array,   shape [B, num_heads, Lk, head_dim].
        v: value array, shape [B, num_heads, Lk, head_dim].
        scale: softmax scale; defaults to head_dim ** -0.5 when None.
        mask: optional additive/boolean attention mask.
        causal: whether to apply a causal mask (Ovi towers are non-causal).

    Returns:
        Attention output array, shape [B, num_heads, Lq, head_dim].
    """
    # TODO(brief §4): wrap mx.fast.scaled_dot_product_attention; match PT scale,
    # mask, and (B, heads, L, dim) layout used by ovi/modules/attention.py.
    raise NotImplementedError("attention: see brief §4")
