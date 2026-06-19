"""umT5-xxl text encoder — MLX feed format & loader spec.

This module documents the exact interface the MLX DiT expects for text
conditioning. The umT5-xxl encoder is FROZEN and run as a PT oracle (Phase-2
shortcut from Ovi_MLX_port_plan.md §6). The MLX DiT consumes precomputed
embeddings, not raw text. Porting T5 to MLX is deferred.

=== Feed format (what the MLX DiT expects) ===

The MLX DiT's text_embedding path receives tensors of shape:

    [batch, text_len=512, dim=3072]

This is the output of the DiT's own text_embedding MLP:

    Linear(4096 → 3072, bias=True)   # text_embedding.0
    GELU(approximate='tanh')         # activation
    Linear(3072 → 3072, bias=True)   # text_embedding.2

applied to the raw umT5 encoder output [B, 512, 4096].

=== Cached embedding files ===

Produced by `tools/pt_oracle.py text_embedding` and stored in
`data/oracle_text_embed.npz`. The .npz contains:

    text_embed/token_ids        [B, 512]  int32    — tokenizer IDs (padded)
    text_embed/attention_mask   [B, 512]  bool     — 1=valid, 0=pad
    text_embed/t5_output        [B, 512, 4096] fp32 — raw T5 encoder output
    text_embed/text_embedding   [B, 512, 3072] fp32 — after DiT text_embedding (if model.safetensors available)
    text_embed/prompts          [B]       bytes    — original prompt strings
    text_embed/meta/text_len    scalar    int32    — 512
    text_embed/meta/t5_dim      scalar    int32    — 4096
    text_embed/meta/dit_dim     scalar    int32    — 3072
    text_embed/meta/has_dit_embedding  scalar bool — whether text_embedding key is present

=== MLX loader pseudocode ===

    import numpy as np
    import mlx.core as mx

    # Load cached embeddings
    data = np.load("data/oracle_text_embed.npz", allow_pickle=True)
    t5_output = mx.array(data["text_embed/t5_output"])          # [B, 512, 4096]
    mask = mx.array(data["text_embed/attention_mask"])          # [B, 512]

    if data["text_embed/meta/has_dit_embedding"]:
        # Embeddings already processed through DiT text_embedding
        text_context = mx.array(data["text_embed/text_embedding"])  # [B, 512, 3072]
    else:
        # Need to run through MLX DiT's text_embedding layer
        # text_context = mlx_dit.text_embedding(t5_output.astype(mx.bfloat16))
        raise NotImplementedError("DiT text_embedding weights not pre-applied")

    # Feed into DiT: text_context has shape [B, 512, 3072], dtype bf16

=== Weight keys (from model.safetensors manifest) ===

Both video and audio towers have identical text_embedding weights:

    video_model.text_embedding.0.weight    [3072, 4096]  BF16
    video_model.text_embedding.0.bias      [3072]        BF16
    video_model.text_embedding.2.weight    [3072, 3072]  BF16
    video_model.text_embedding.2.bias      [3072]        BF16
    audio_model.text_embedding.0.weight    [3072, 4096]  BF16  (identical to video)
    audio_model.text_embedding.0.bias      [3072]        BF16
    audio_model.text_embedding.2.weight    [3072, 3072]  BF16
    audio_model.text_embedding.2.bias      [3072]        BF16

=== umT5-xxl architecture (for reference) ===

    vocab_size:   256384
    dim:           4096
    dim_attn:      4096
    dim_ffn:       10240
    num_heads:       64
    num_layers:      24
    num_buckets:     32
    shared_pos:    False (per-layer relative position bias)

    T5 v1.1 family:
      - T5LayerNorm: RMS-style, no bias, no mean-subtraction
      - Gated-GELU FF: fc1 * gelu(gate)
      - Relative position bias (T5RelativeEmbedding) — NOT RoPE
      - Encoder-only is used; decoder is discarded
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np


def load_cached_embeddings(npz_path: str) -> dict:
    """Load precomputed umT5 embeddings from .npz file.

    Returns a dict with mx.array values ready for the MLX DiT.
    """
    data = np.load(npz_path, allow_pickle=True)
    result = {
        "token_ids": mx.array(data["text_embed/token_ids"]),
        "attention_mask": mx.array(data["text_embed/attention_mask"]),
        "t5_output": mx.array(data["text_embed/t5_output"]),
        "text_len": int(data["text_embed/meta/text_len"]),
        "t5_dim": int(data["text_embed/meta/t5_dim"]),
        "dit_dim": int(data["text_embed/meta/dit_dim"]),
    }
    if data["text_embed/meta/has_dit_embedding"]:
        result["text_embedding"] = mx.array(data["text_embed/text_embedding"])
    return result


# ── Stubs for future full-MLX port (not on critical path) ────────────────────


class T5LayerNorm(nn.Module):
    """RMS-style LayerNorm (no bias, no mean-subtraction) used throughout umT5."""

    def __init__(self, dim, eps: float = 1e-6):
        super().__init__()
        # TODO(brief §2.8): RMS-style norm.
        raise NotImplementedError("T5LayerNorm.__init__: see brief §2.8")

    def __call__(self, x):
        raise NotImplementedError("T5LayerNorm.__call__: see brief §2.8")


class T5RelativeEmbedding(nn.Module):
    """Relative position bias (NOT RoPE) added to attention logits."""

    def __init__(self, num_buckets: int, num_heads: int, bidirectional: bool = True):
        super().__init__()
        raise NotImplementedError("T5RelativeEmbedding.__init__: see brief §2.8")

    def __call__(self, q_len, k_len):
        raise NotImplementedError("T5RelativeEmbedding.__call__: see brief §2.8")


class umT5Encoder(nn.Module):
    """umT5-xxl encoder-only stack producing the text context for the DiT.

    Phase-2 uses a PT-precomputed cache instead (brief §6); this is the later
    full-MLX port adapted from mlx-examples/t5 + relative-position-bias.
    """

    def __init__(self, vocab_size: int, dim: int, num_layers: int, num_heads: int):
        super().__init__()
        raise NotImplementedError("umT5Encoder.__init__: see brief §2.8/§6")

    def __call__(self, input_ids, mask=None):
        """Token ids → text context [B, text_len=512, dim]."""
        raise NotImplementedError("umT5Encoder.__call__: see brief §2.8")