"""umT5-xxl text encoder in MLX (relative-position-bias T5; encoder-only).

    Source: ovi/modules/t5.py (umT5-xxl encoder)
    Brief:  §2.8, §6

NOTE: NOT on the validation critical path. The recommended Phase-2 shortcut
(brief §6) is to PRECOMPUTE umT5-xxl embeddings in PyTorch on CPU, cache to
disk, and feed them into the MLX DiT text_embedding path. The encoder is
frozen — no quality loss from running it in PT for validation. This module is
the LATER full-MLX port (adapt `mlx-examples/t5`, add relative-position-bias).

T5 v1.1 family details to reproduce (brief §2.8):
  - T5LayerNorm: RMS-style, no bias, no mean-subtract.
  - Gated-GELU FF (T5FeedForward).
  - Relative position bias (T5RelativeEmbedding) — NOT RoPE.
  - Tokenizer: google/umt5-xxl (SentencePiece). text_len=512.

SCAFFOLD ONLY: stubs with docstrings. No module bodies — see brief §2.8 / §6.
"""

from __future__ import annotations

import mlx.nn as nn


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
        # TODO(brief §2.8): bucketed relative-position bias table.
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
        # TODO(brief §2.8/§6): embedding + N× (rel-bias self-attn + gated-GELU FF).
        raise NotImplementedError("umT5Encoder.__init__: see brief §2.8/§6")

    def __call__(self, input_ids, mask=None):
        """Token ids → text context [B, text_len=512, dim]."""
        # TODO(brief §2.8): encoder forward.
        raise NotImplementedError("umT5Encoder.__call__: see brief §2.8")
