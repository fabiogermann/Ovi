"""WanModel DiT tower (one of the twin backbones) in MLX.

    Source: ovi/modules/model.py (WanModel, blocks, attention, embeddings, I/O)
    Brief:  §2.1, §2.2, §2.5

A single tower has hyperparameters (video.json / audio.json, brief §2.1):
    dim=3072  ffn_dim=14336  num_heads=24  head_dim=128  num_layers=30
    freq_dim=256  text_len=512  qk_norm=True  cross_attn_norm=True  eps=1e-6
    video: in_dim=out_dim=48, patch_size=(1,2,2), 3D RoPE
    audio: in_dim=out_dim=20, patch_size=(1,),  1D RoPE, scaling=0.19676

Norms are forced/computed in bf16 (brief §2.2). Two instances of WanModel are
coupled by mlx_ovi.fusion at every cross-attn layer.

SCAFFOLD ONLY: stubs with docstrings. No module bodies — see brief §2.2 / §2.5.
"""

from __future__ import annotations

import mlx.nn as nn


def sinusoidal_embedding_1d(dim, position):
    """Sinusoidal timestep embedding of width `dim` (freq_dim=256 in Ovi)."""
    # TODO(brief §2.5): port sinusoidal_embedding_1d from model.py.
    raise NotImplementedError("sinusoidal_embedding_1d: see brief §2.5")


def unpatchify(x, grid_sizes, patch_size, out_dim):
    """Invert video patch embedding via einsum('fhwpqrc->cfphqwr') reshape.

    Ports the exact einsum/reshape from model.py `unpatchify` (brief §2.5).
    """
    # TODO(brief §2.5): port the einsum precisely (video unpatchify).
    raise NotImplementedError("unpatchify: see brief §2.5")


class WanRMSNorm(nn.Module):
    """RMSNorm computed in bf16, scaled by a learned weight (qk-norm & blocks)."""

    def __init__(self, dim, eps: float = 1e-6):
        super().__init__()
        # TODO(brief §2.2): init weight; compute in bf16, scale by weight.
        raise NotImplementedError("WanRMSNorm.__init__: see brief §2.2")

    def __call__(self, x):
        # TODO(brief §2.2): RMSNorm in bf16.
        raise NotImplementedError("WanRMSNorm.__call__: see brief §2.2")


class WanLayerNorm(nn.Module):
    """LayerNorm computed in bf16, optionally affine (forced-bf16 norm1/norm2)."""

    def __init__(self, dim, eps: float = 1e-6, elementwise_affine: bool = False):
        super().__init__()
        # TODO(brief §2.2): optional affine params; compute in bf16.
        raise NotImplementedError("WanLayerNorm.__init__: see brief §2.2")

    def __call__(self, x):
        # TODO(brief §2.2): LayerNorm in bf16.
        raise NotImplementedError("WanLayerNorm.__call__: see brief §2.2")


class ModulationAdd(nn.Module):
    """Splits the timestep embed `e` into 6 chunks (shift/scale/gate ×2).

    Forced bf16 (brief §2.2 step 1). Used for AdaLN-style affine modulation of
    self-attn, cross-attn, and FFN sublayers plus their residual gates.
    """

    def __init__(self, dim):
        super().__init__()
        # TODO(brief §2.2): learned modulation table → 6×dim chunks.
        raise NotImplementedError("ModulationAdd.__init__: see brief §2.2")

    def __call__(self, e):
        # TODO(brief §2.2): split e into (shift1, scale1, gate1, shift2, scale2, gate2).
        raise NotImplementedError("ModulationAdd.__call__: see brief §2.2")


class VideoPatchEmbed(nn.Module):
    """Video patch embed: Conv3d(in=48, out=3072, kernel=stride=(1,2,2))."""

    def __init__(self, in_dim: int = 48, dim: int = 3072, patch_size=(1, 2, 2)):
        super().__init__()
        # TODO(brief §2.5): nn.Conv3d patch embed → flatten to [B, F*H'*W', C].
        raise NotImplementedError("VideoPatchEmbed.__init__: see brief §2.5")

    def __call__(self, x):
        raise NotImplementedError("VideoPatchEmbed.__call__: see brief §2.5")


class AudioPatchEmbed(nn.Module):
    """Audio patch embed: ChannelLastConv1d(20→3072,k7,p3) → SiLU → ConvMLP."""

    def __init__(self, in_dim: int = 20, dim: int = 3072):
        super().__init__()
        # TODO(brief §2.5): ChannelLastConv1d + SiLU + ConvMLP(3072, 3072*4, k7,p3).
        raise NotImplementedError("AudioPatchEmbed.__init__: see brief §2.5")

    def __call__(self, x):
        raise NotImplementedError("AudioPatchEmbed.__call__: see brief §2.5")


class TextEmbed(nn.Module):
    """Text embed: Linear(text_dim→3072) → GELU(tanh) → Linear(3072→3072)."""

    def __init__(self, text_dim, dim: int = 3072):
        super().__init__()
        # TODO(brief §2.5): two-layer MLP over umT5 context (padded to text_len=512).
        raise NotImplementedError("TextEmbed.__init__: see brief §2.5")

    def __call__(self, context):
        raise NotImplementedError("TextEmbed.__call__: see brief §2.5")


class TimeEmbed(nn.Module):
    """Time embed: sinusoidal(256, t) → Linear→SiLU→Linear, then time_projection→6×dim.

    `first_frame_is_clean` (i2v) zeroes the timestep on first-frame tokens —
    must be reproduced exactly (brief §2.5).
    """

    def __init__(self, freq_dim: int = 256, dim: int = 3072):
        super().__init__()
        # TODO(brief §2.5): time MLP + time_projection (→ 6×dim modulation).
        raise NotImplementedError("TimeEmbed.__init__: see brief §2.5")

    def __call__(self, t, first_frame_is_clean: bool = False):
        raise NotImplementedError("TimeEmbed.__call__: see brief §2.5")


class WanAttentionBlock(nn.Module):
    """One per-tower transformer block (self-attn + cross-attn + FFN, modulated).

    Order per layer (brief §2.2):
      1. ModulationAdd splits e into 6 chunks (forced bf16).
      2. Self-attn: norm1 → affine-modulate → QKV → RMSNorm(q,k) → RoPE(q,k)
         → SDPA → out proj `o`; residual gated by e[2].
      3. Cross-attn (in fusion mode this is the fusion cross-attn, see fusion.py)
         → residual.
      4. FFN: norm2 → affine-modulate → Linear→GELU(tanh)→Linear; gated by e[5].
    """

    def __init__(self, dim: int = 3072, ffn_dim: int = 14336, num_heads: int = 24,
                 qk_norm: bool = True, cross_attn_norm: bool = True, eps: float = 1e-6):
        super().__init__()
        # TODO(brief §2.2): norm1/norm2 (WanLayerNorm), QKV/o Linears, q/k WanRMSNorm,
        # cross-attn projections, FFN (Linear→GELU(tanh)→Linear), ModulationAdd.
        raise NotImplementedError("WanAttentionBlock.__init__: see brief §2.2")

    def __call__(self, x, e, grid_sizes, freqs, context):
        # TODO(brief §2.2): self-attn → cross-attn → FFN with AdaLN modulation.
        raise NotImplementedError("WanAttentionBlock.__call__: see brief §2.2")


class Head(nn.Module):
    """Output head: WanLayerNorm → modulate(2-way) → Linear(dim→prod(patch)*out_dim)."""

    def __init__(self, dim: int = 3072, out_dim: int = 48, patch_size=(1, 2, 2)):
        super().__init__()
        # TODO(brief §2.5): final norm + 2-way modulation + projection.
        raise NotImplementedError("Head.__init__: see brief §2.5")

    def __call__(self, x, e):
        raise NotImplementedError("Head.__call__: see brief §2.5")


class WanModel(nn.Module):
    """A single Ovi DiT tower (video or audio). Two instances form the fusion DiT.

    Provides `prepare_transformer_block_kwargs` / block stack /
    `post_transformer_block_out` equivalents (brief §2.5). In fusion mode the
    block stack is driven externally by mlx_ovi.fusion.
    """

    def __init__(self, modality: str = "video", dim: int = 3072, ffn_dim: int = 14336,
                 num_heads: int = 24, num_layers: int = 30, freq_dim: int = 256,
                 in_dim: int = 48, out_dim: int = 48, text_len: int = 512,
                 patch_size=(1, 2, 2), qk_norm: bool = True,
                 cross_attn_norm: bool = True, eps: float = 1e-6):
        super().__init__()
        # TODO(brief §2.1/§2.2/§2.5): patch/text/time embeds, 30× WanAttentionBlock,
        # head; modality selects video (3D RoPE) vs audio (scaled 1D RoPE) config.
        raise NotImplementedError("WanModel.__init__: see brief §2.1/§2.2")

    def __call__(self, x, t, context, grid_sizes, first_frame_is_clean: bool = False):
        # TODO(brief §2.5): embed → block stack → head → unpatchify.
        raise NotImplementedError("WanModel.__call__: see brief §2.2/§2.5")
