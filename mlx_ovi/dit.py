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
"""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn


# ════════════════════════════════════════════════════════════════════════════
#  Sinusoidal embedding (standalone function)
# ════════════════════════════════════════════════════════════════════════════

def sinusoidal_embedding_1d(dim: int, position: mx.array) -> mx.array:
    """1-D sinusoidal timestep embedding of width `dim` (freq_dim=256 in Ovi).

    Ports model.py:24-34. Uses fp32 arithmetic (PT uses float64 internally
    but the small dim=256 means fp32 vs fp64 difference is negligible; anyway,
    the embedding is fed through Linear layers so exact-bit matching of the
    raw sinusoid is less critical than matching the PT output-after-Linear).

    Args:
        dim: embedding width (must be even; Ovi uses freq_dim=256).
        position: 1-D array of positions [N].

    Returns:
        Array of shape [N, dim] with concatenated sin/cos values.
    """
    assert dim % 2 == 0, f"dim must be even, got {dim}"
    half = dim // 2
    # PT computes in float64; we use float32 for MLX portability.
    position = position.astype(mx.float32)

    # Build frequency exponents: torch.pow(10000, -arange(half) / half)
    # → exp(-arange(half) * log(10000) / half) = 10000^(-i/half)
    i_vals = mx.arange(half, dtype=mx.float32)
    freq = mx.power(10000.0, -i_vals / half)  # [half]

    # Outer product: position[:,None] * freq[None,:] → [N, half]
    sinusoid = position[:, None] * freq[None, :]   # [N, half]

    # cat([cos(sinusoid), sin(sinusoid)], axis=1) → [N, dim]
    x = mx.concatenate([mx.cos(sinusoid), mx.sin(sinusoid)], axis=1)
    return x


# ════════════════════════════════════════════════════════════════════════════
#  ChannelLastConv1d & ConvMLP helpers
# ════════════════════════════════════════════════════════════════════════════

class ChannelLastConv1d(nn.Module):
    """Conv1d that transposes from channels-last to channels-first and back.

    PT equivalent: model.py ~L110-116.  PT uses permute(0,2,1) around a
    standard torch.nn.Conv1d.  MLX Conv1d also expects [N, C, L], so we
    apply the same transpose sandwich.

    Input:  [B, L, C]  (channels-last, matching Ovi audio layout)
    Output: [B, L_out, C_out]  (also channels-last)
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 bias: bool = True, padding: int = 0):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size,
                              padding=padding, bias=bias)

    def __call__(self, x: mx.array) -> mx.array:
        # [B, L, C] → [B, C, L]
        x = mx.transpose(x, (0, 2, 1))
        x = self.conv(x)                     # [B, C, L] → [B, C_out, L_out]
        x = mx.transpose(x, (0, 2, 1))       # [B, C_out, L_out] → [B, L_out, C_out]
        return x


class ConvMLP(nn.Module):
    """Gated Conv1d MLP: x → w2(silu(w1(x)) * w3(x)).

    PT equivalent: model.py ~L119-164. Three ChannelLastConv1d layers with a
    gated-SiLU nonlinearity. All weights are bias-free (bias=False).

    For Ovi audio: dim=3072, hidden_dim=3072*4=12288, mult_of=256
    → hidden_dim = int(2*12288/3) = 8192, rounded to mult 256 → 8192.
    kernel_size=7, padding=3.
    """

    def __init__(self, dim: int, hidden_dim: int, multiple_of: int = 256,
                 kernel_size: int = 3, padding: int = 1):
        super().__init__()
        hidden_dim = int(2 * hidden_dim / 3)
        hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)

        self.w1 = ChannelLastConv1d(dim, hidden_dim, bias=False,
                                     kernel_size=kernel_size, padding=padding)
        self.w2 = ChannelLastConv1d(hidden_dim, dim, bias=False,
                                     kernel_size=kernel_size, padding=padding)
        self.w3 = ChannelLastConv1d(dim, hidden_dim, bias=False,
                                     kernel_size=kernel_size, padding=padding)

    def __call__(self, x: mx.array) -> mx.array:
        # x: [B, L, dim]  →  [B, L_out, dim]
        return self.w2(nn.silu(self.w1(x)) * self.w3(x))


# ════════════════════════════════════════════════════════════════════════════
#  GELU with tanh approximation (matches PyTorch GELU(approximate='tanh'))
# ════════════════════════════════════════════════════════════════════════════

def gelu_tanh(x: mx.array) -> mx.array:
    """GELU activation with tanh approximation.

    Matches PyTorch nn.GELU(approximate='tanh'). Formula:
      GELU(x) = 0.5 * x * (1 + tanh(√(2/π) * (x + 0.044715 * x³)))

    Args:
        x: input array of any shape.
    Returns:
        Array of same shape as x.
    """
    inner = math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)
    return 0.5 * x * (1.0 + mx.tanh(inner))


# ════════════════════════════════════════════════════════════════════════════
#  Norms (forced bf16 — brief §2.2)
# ════════════════════════════════════════════════════════════════════════════

class WanRMSNorm(nn.Module):
    """RMSNorm computed in bf16, scaled by a learned weight.

    PT: model.py L166-183. Computes rms norm in bf16 then casts back.

    Args:
        dim: feature dimension.
        eps: small constant for numerical stability (default 1e-6).
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = mx.ones(dim)  # learned parameter

    def __call__(self, x: mx.array) -> mx.array:
        # Force bf16 arithmetic. RMSNorm: x / sqrt(mean(x^2)+eps).
        # FIX (p1-3b review t_0f634167): was x*rsqrt(sqrt(mean(x^2)+eps)) which
        # divides by the FOURTH root; PT ref (model.py L179-182) is rsqrt(mean+eps).
        x_bf16 = x.astype(mx.bfloat16)
        var = mx.mean(x_bf16 * x_bf16, axis=-1, keepdims=True)
        x_norm = x_bf16 * mx.rsqrt(var + self.eps)
        out = x_norm.astype(x.dtype) * self.weight.astype(mx.bfloat16)
        return out


class WanLayerNorm(nn.Module):
    """LayerNorm computed in bf16, optionally affine.

    PT: model.py L185-195. LayerNorm in bf16 then cast back to input dtype.

    Args:
        dim: feature dimension.
        eps: small constant (default 1e-6).
        elementwise_affine: if True, learn weight+bias params.
    """

    def __init__(self, dim: int, eps: float = 1e-6, elementwise_affine: bool = False):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        if elementwise_affine:
            self.weight = mx.ones(dim)
            self.bias = mx.zeros(dim)

    def __call__(self, x: mx.array) -> mx.array:
        # Force bf16 arithmetic
        x_bf16 = x.astype(mx.bfloat16)
        mean = mx.mean(x_bf16, axis=-1, keepdims=True)
        var = mx.mean((x_bf16 - mean) * (x_bf16 - mean), axis=-1, keepdims=True)
        x_norm = (x_bf16 - mean) * mx.rsqrt(var + self.eps)
        out = x_norm.astype(x.dtype)
        if self.elementwise_affine:
            out = out * self.weight.astype(mx.bfloat16) + self.bias.astype(mx.bfloat16)
        return out


class ModulationAdd(nn.Module):
    """Learned modulation bias added to the timestep projection.

    PT: model.py L368-374.  Forced bf16. The number of modulation channels
    (``num``) is 6 for the block-level AdaLN and 2 for the output head.
    Splitting/chunking happens at the call site, not inside this module.

    Args:
        dim: feature dimension (3072).
        num: number of modulation channels (6 for blocks, 2 for head).
    """

    def __init__(self, dim: int, num: int):
        super().__init__()
        self.num = num
        scale = dim ** 0.5
        self.modulation = mx.random.normal((1, num, dim)) / scale

    def __call__(self, e: mx.array) -> mx.array:
        """Add learned modulation to the time-projection tensor.

        Args:
            e: time projection, shape [B, L, num, dim].

        Returns:
            Modulated tensor, same shape [B, L, num, dim], computed in bf16.
        """
        return self.modulation.astype(mx.bfloat16) + e.astype(mx.bfloat16)


# ════════════════════════════════════════════════════════════════════════════
#  Patch / text / time embeddings (§2.5)
# ════════════════════════════════════════════════════════════════════════════

class VideoPatchEmbed(nn.Module):
    """Video patch embed: Conv3d(in=48, out=3072, kernel=stride=(1,2,2)).

    Weight manifest: video_model.patch_embedding.weight [3072, 48, 1, 2, 2] PT
    → MLX permute to [3072, 1, 2, 2, 48] at weight-load time.
    nn.Conv3d(48, 3072, (1,2,2), stride=(1,2,2)) creates weight [3072, 1, 2, 2, 48].

    Forward: [B, 48, F, H, W] → [B, 3072, F, H/2, W/2]
    """

    def __init__(self, in_dim: int = 48, dim: int = 3072, patch_size=(1, 2, 2)):
        super().__init__()
        self.conv = nn.Conv3d(in_dim, dim, kernel_size=patch_size, stride=patch_size)

    def __call__(self, x: mx.array) -> mx.array:
        """x: [B, C_in, F, H, W] → [B, C, F_patches, H_patches, W_patches]."""
        # MLX conv3d is channel-last (NDHWC): [B,F,H,W,C]
        x = mx.transpose(x, (0, 2, 3, 4, 1))   # [B,C,F,H,W] → [B,F,H,W,C]
        x = self.conv(x)                          # [B,F',H',W',C_out]
        x = mx.transpose(x, (0, 4, 1, 2, 3))   # [B,F',H',W',C_out] → [B,C_out,F',H',W']
        return x


class AudioPatchEmbed(nn.Module):
    """Audio patch embed: ChannelLastConv1d(20→3072,k7,p3) → SiLU → ConvMLP.

    Weight manifest:
      audio_model.patch_embedding.0 (CLConv1d): weight [3072, 20, 7] PT
        → MLX [3072, 7, 20]; bias [3072].
      audio_model.patch_embedding.2 (ConvMLP):
        w1 weight [8192, 3072, 7] PT → MLX [8192, 7, 3072]
        w2 weight [3072, 8192, 7] PT → MLX [3072, 7, 8192]
        w3 weight [8192, 3072, 7] PT → MLX [8192, 7, 3072]

    Forward: [B, L, 20] → [B, L_out, 3072]
    """

    def __init__(self, in_dim: int = 20, dim: int = 3072):
        super().__init__()
        self.conv_in = ChannelLastConv1d(in_dim, dim, kernel_size=7, padding=3)
        self.mlp = ConvMLP(dim, dim * 4, kernel_size=7, padding=3)

    def __call__(self, x: mx.array) -> mx.array:
        """x: [B, L, C_in] → [B, L_out, dim]."""
        x = self.conv_in(x)         # [B, L, 20] → [B, L_out, 3072]
        x = nn.silu(x)
        x = self.mlp(x)             # [B, L_out, 3072] → [B, L_out', 3072]
        return x


class TextEmbed(nn.Module):
    """Text embed: Linear(text_dim→3072) → GELU(tanh) → Linear(3072→3072).

    Weight manifest:
      text_embedding.0: weight [3072, 4096], bias [3072]
      text_embedding.2: weight [3072, 3072], bias [3072]

    Forward: [B, text_len, 4096] → [B, text_len, 3072]
    """

    def __init__(self, text_dim: int = 4096, dim: int = 3072):
        super().__init__()
        self.fc1 = nn.Linear(text_dim, dim)  # weight [3072, 4096]
        self.fc2 = nn.Linear(dim, dim)        # weight [3072, 3072]

    def __call__(self, context: mx.array) -> mx.array:
        """context: [B, text_len, text_dim] → [B, text_len, dim]."""
        x = self.fc1(context)    # [B, L, 4096] → [B, L, 3072]
        x = gelu_tanh(x)
        x = self.fc2(x)           # [B, L, 3072] → [B, L, 3072]
        return x


class TimeEmbed(nn.Module):
    """Time embed: sinusoidal(256, t) → Linear→SiLU→Linear, then time_projection→6×dim.

    Weight manifest:
      time_embedding.0: weight [3072, 256], bias [3072]
      time_embedding.2: weight [3072, 3072], bias [3072]
      time_projection.1: weight [18432, 3072], bias [18432]

    The ``first_frame_is_clean`` i2v timestep zeroing is handled by
    ``expand_timestep`` (called before TimeEmbed). This class operates on the
    already-expanded, already-sinusoidal-embedded timestep ``sin_t`` of shape
    [B, seq_len, freq_dim].
    """

    def __init__(self, freq_dim: int = 256, dim: int = 3072):
        super().__init__()
        self.freq_dim = freq_dim
        self.dim = dim
        # time MLP: freq_dim → dim → dim
        self.time_mlp = nn.Sequential(
            nn.Linear(freq_dim, dim),   # weight [3072, 256]
            nn.SiLU(),
            nn.Linear(dim, dim),         # weight [3072, 3072]
        )
        # time_projection: dim → dim*6 (6 channels for AdaLN modulation)
        self.time_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, dim * 6),    # weight [18432, 3072]
        )

    def __call__(self, sin_t: mx.array) -> tuple[mx.array, mx.array]:
        """Embed and project timestep.

        Args:
            sin_t: sinusoidal embedding of t, shape [B, seq_len, freq_dim]
                   (already bf16-cast by the caller per PT reference).

        Returns:
            e:   time embedding, shape [B, seq_len, dim]
            e0:  time projection, shape [B, seq_len, 6, dim]
        """
        e = self.time_mlp(sin_t)                    # [B, L, 256] → [B, L, 3072]
        e0 = self.time_proj(e)                       # [B, L, 3072] → [B, L, 18432]
        e0 = e0.reshape(e0.shape[0], e0.shape[1], 6, self.dim)  # [B, L, 6, dim]
        return e, e0


# ════════════════════════════════════════════════════════════════════════════
#  Timestep expansion for first_frame_is_clean (i2v)
# ════════════════════════════════════════════════════════════════════════════

def expand_timestep(t: mx.array, seq_len: int, grid_sizes: mx.array,
                    first_frame_is_clean: bool = False) -> mx.array:
    """Expand scalar timestep to per-token, handling first_frame_is_clean.

    Reproduces the logic from ``prepare_transformer_block_kwargs`` in model.py
    (L734-742).  For i2v, the first frame's tokens receive timestep=0 so the
    model treats them as clean/no-noise.

    Args:
        t:                  scalar timesteps, shape [B].
        seq_len:            total sequence length (including zero-padding).
        grid_sizes:         per-sample grid sizes.
                            Video: [B, 3]  (F, H, W)
                            Audio: [B, 1]  (L)
        first_frame_is_clean: if True, zero out timestep for first-image tokens.

    Returns:
        Expanded timestep of shape [B, seq_len].
    """
    B = t.shape[0]
    t_base = mx.broadcast_to(t[:, None], (B, seq_len))  # [B] → [B, seq_len]

    if first_frame_is_clean:
        # For video, first_images_seq_len = H * W per sample (grid_sizes[:, 1:])
        # For audio, this path never triggers in practice (see fusion.py L281).
        if grid_sizes.shape[1] == 3:
            first_images_seq_len = mx.prod(grid_sizes[:, 1:], axis=-1)  # [B]
            # Vectorized mask: positions < first_images_seq_len[i] → zero
            positions = mx.arange(seq_len, dtype=mx.int32)               # [seq_len]
            mask = positions[None, :] < first_images_seq_len[:, None]    # [B, seq_len]
            t_expanded = mx.where(mask, mx.zeros_like(t_base), t_base)
        else:
            t_expanded = t_base
    else:
        t_expanded = t_base
    return t_expanded


# ════════════════════════════════════════════════════════════════════════════
#  Output Head (§2.5)
# ════════════════════════════════════════════════════════════════════════════

class Head(nn.Module):
    """Output head: WanLayerNorm → modulate(2-way) → Linear(dim→prod(patch)*out_dim).

    PT: model.py L474-501.  Final projection: dim → out_dim * prod(patch_size).
    For video (patch=(1,2,2)): dim=3072 → 48*4=192.
    For audio (patch=(1,)): dim=3072 → 20*1=20.
    """

    def __init__(self, dim: int = 3072, out_dim: int = 48, patch_size=(1, 2, 2)):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.patch_size = patch_size
        out_prod = math.prod(patch_size) * out_dim
        self.norm = WanLayerNorm(dim, eps=1e-6)
        self.head = nn.Linear(dim, out_prod)
        # Learned 2-way modulation
        scale = dim ** 0.5
        self.modulation = mx.random.normal((1, 2, dim)) / scale

    def __call__(self, x: mx.array, e: mx.array) -> mx.array:
        """Apply output head with 2-way AdaLN modulation.

        Args:
            x: hidden states, shape [B, L, dim].
            e: time embedding, shape [B, L, dim] (singleton, NOT the 6-way e0).
        Returns:
            Projected tensor, shape [B, L, out_prod].
        """
        e_bf16 = e.astype(mx.bfloat16)
        mod = self.modulation.astype(mx.bfloat16)  # [1, 2, dim]

        # e: [B, L, dim] → unsqueeze → [B, L, 1, dim] so broadcast with mod works
        e_exp = e_bf16[:, :, None, :]                # [B, L, 1, dim]
        mod_exp = mod[None, :, :, :]                  # [1, 1, 2, dim]
        combined = mod_exp + e_exp                     # [B, L, 2, dim]
        shift, scale = combined[..., 0, :], combined[..., 1, :]  # both [B, L, dim]

        x_norm = self.norm(x)                         # [B, L, dim]
        x_mod = x_norm * (1.0 + scale) + shift        # [B, L, dim] 2-way modulation
        x_out = self.head(x_mod)                      # [B, L, out_prod]
        return x_out


# ════════════════════════════════════════════════════════════════════════════
#  WanModel (single tower) — embedding path only
# ════════════════════════════════════════════════════════════════════════════

class WanModel(nn.Module):
    """A single Ovi DiT tower (video or audio). Two instances form the fusion DiT.

    Provides ``prepare_transformer_block_kwargs`` / block stack /
    ``post_transformer_block_out`` equivalents (brief §2.5). In fusion mode the
    block stack is driven externally by ``mlx_ovi.fusion``.

    Note: This is a partial implementation — the block stack and attention are
    stubs. This module covers the embedding I/O path (patch, text, time embeds,
    head, unpatchify) as specified in task p1-3a.
    """

    def __init__(self, modality: str = "video", dim: int = 3072, ffn_dim: int = 14336,
                 num_heads: int = 24, num_layers: int = 30, freq_dim: int = 256,
                 in_dim: int = 48, out_dim: int = 48, text_len: int = 512,
                 patch_size=(1, 2, 2), qk_norm: bool = True,
                 cross_attn_norm: bool = True, eps: float = 1e-6):
        super().__init__()
        self.modality = modality
        self.is_audio_type = modality == "audio"
        self.is_video_type = modality == "video"
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.freq_dim = freq_dim
        self.text_len = text_len
        self.out_dim = out_dim
        self.patch_size = patch_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        # Patch embedding
        if self.is_audio_type:
            self.patch_embedding = AudioPatchEmbed(in_dim, dim)
        else:
            self.patch_embedding = VideoPatchEmbed(in_dim, dim, patch_size)

        # Text embedding (shared architecture, separate weights per tower)
        self.text_embedding = TextEmbed()

        # Time embedding + projection
        self.time_embedding = TimeEmbed(freq_dim, dim)

        # Head
        self.head = Head(dim, out_dim, patch_size)

        # Block stack — 30 WanAttentionBlock layers (§2.2)
        self.blocks = [
            WanAttentionBlock(dim, ffn_dim, num_heads, qk_norm, cross_attn_norm, eps)
            for _ in range(num_layers)
        ]

        # Precompute RoPE frequency tables
        self.set_rope_params()

    def prepare_transformer_block_kwargs(
        self,
        x: list[mx.array],
        t: mx.array,
        context: list[mx.array],
        seq_len: int,
        first_frame_is_clean: bool = False,
        y: list[mx.array] | None = None,
    ) -> tuple[mx.array, mx.array, dict]:
        """Embed inputs for the transformer block stack.

        Reproduces model.py:692-804, dropping CUDA-specific autocast, sequence-
        parallel, and clip/image-embedding paths (not needed for the MLX port).

        Args:
            x: list of per-sample inputs.
               Video: each [C_in, F, H, W]  (C_in=48)
               Audio: each [L, C_in]         (C_in=20)
            t: diffusion timesteps [B].
            context: list of per-sample umT5 hidden states [L_text, text_dim].
            seq_len: total sequence length (padding inclusive).
            first_frame_is_clean: i2v flag.

        Returns:
            x:        embedded latents, shape [B, seq_len, dim].
            e:        time embedding, shape [B, seq_len, dim].
            kwargs:   dict with e0, seq_lens, grid_sizes, freqs, context, context_lens.
        """
        # ── i2v conditional input (CFG batch concat) ──
        if y is not None:
            x = [mx.concatenate([u, v], axis=0) for u, v in zip(x, y)]

        # ── patch embedding ──
        # x is list of [C, F, H, W] (video) or [L, C] (audio)
        x_patches = []

        for u in x:
            u = mx.expand_dims(u, axis=0)  # [...,] → [1, ...]
            u = self.patch_embedding(u)    # video: [1, 48, F, H, W] → [1, 3072, F', H', W']
                                           # audio: [1, L, 20] → [1, L_out, 3072]
            x_patches.append(u)

        # grid_sizes: per-sample spatial dims
        if self.is_audio_type:
            # Audio: grid_sizes = [L', 1] per sample
            grid_sizes = mx.stack(
                [mx.array(u.shape[1:2], dtype=mx.int64) for u in x_patches]
            )
        else:
            # Video: grid_sizes = [F, H', W'] per sample
            grid_sizes = mx.stack(
                [mx.array(u.shape[2:], dtype=mx.int64) for u in x_patches]
            )
            # [B, 3072, F, H, W] → flatten(H,W) → [B, 3072, F*H*W] → transpose → [B, L, 3072]
            x_patches = [
                mx.transpose(
                    u.reshape(u.shape[0], u.shape[1], -1), (0, 2, 1)
                )
                for u in x_patches
            ]

        # seq_lens: actual token count per sample (before padding)
        seq_lens = mx.array([u.shape[1] for u in x_patches], dtype=mx.int64)
        assert mx.max(seq_lens) <= seq_len, \
            f"Sequence length {mx.max(seq_lens)} exceeds maximum {seq_len}."

        # Pad each to seq_len and concatenate into single [B, seq_len, dim]
        x_padded = []
        for u in x_patches:
            pad_len = seq_len - u.shape[1]
            pad = mx.zeros((u.shape[0], pad_len, u.shape[2]), dtype=u.dtype)
            x_padded.append(mx.concatenate([u, pad], axis=1))
        x_stacked = mx.concatenate(x_padded, axis=0)  # [B, seq_len, dim]

        # ── time embedding ──
        B = t.shape[0]
        # Expand timestep, handling first_frame_is_clean
        t_expanded = expand_timestep(t, seq_len, grid_sizes, first_frame_is_clean)
        # Flatten for sinusoidal embedding
        t_flat = t_expanded.reshape(-1)  # [B * seq_len]
        sin_t = sinusoidal_embedding_1d(self.freq_dim, t_flat)  # [B*seq_len, 256]
        sin_t = sin_t.reshape(B, seq_len, self.freq_dim)        # [B, seq_len, 256]
        sin_t_bf16 = sin_t.astype(mx.bfloat16)

        e, e0 = self.time_embedding(sin_t_bf16)  # e: [B,L,dim], e0: [B,L,6,dim]

        # ── context / text embedding ──
        # context is list of [L_text, text_dim]; pad to text_len and stack
        context_padded = []
        for u in context:
            pad_len = self.text_len - u.shape[0]
            pad = mx.zeros((pad_len, u.shape[1]), dtype=u.dtype)
            context_padded.append(mx.concatenate([u, pad], axis=0))
        context_stacked = mx.stack(context_padded)  # [B, text_len, text_dim]
        context_emb = self.text_embedding(context_stacked)  # [B, text_len, dim]

        # ── kwargs for the block stack ──
        kwargs = dict(
            e=e0,               # [B, L, 6, dim] — per-layer modulation
            seq_lens=seq_lens,  # actual lengths per sample
            grid_sizes=grid_sizes,  # spatial grid
            freqs=self.freqs,   # (cos, sin) mx arrays for RoPE
            context=context_emb,    # text conditioning
            context_lens=None,     # to be populated by higher-level orchestration
        )

        return x_stacked, e, kwargs

    def set_rope_params(self):
        """Precompute RoPE frequency tables as MLX arrays, stored on ``self.freqs``.

        Mirrors PT ``WanModel.set_rope_params()`` (model.py L669-686).

        Video: 3D-split freqs — cat of three bands [44, 42, 42].
        Audio: scaled 1D freqs — 44 real dims at freqs_scaling=0.19676.
        """
        from .rope import build_audio_freqs, build_video_freqs
        import mlx.core as mx

        if self.is_audio_type:
            cos, sin = build_audio_freqs(freqs_scaling=0.19676)
        else:
            cos, sin = build_video_freqs()
        self.freqs = (mx.array(cos), mx.array(sin))

    def forward(self, x, t, context, seq_len, y=None, first_frame_is_clean=False,
                no_seq_mask=False):
        """Full tower forward: embed → all blocks → head + unpatchify.

        Mirrors PT ``WanModel.forward()`` (model.py L825-878), dropping
        gradient checkpointing and sequence-parallel paths (not needed on
        a single M1 Pro).

        Args:
            x: list of per-sample inputs.
               Video: each [C_in, F, H, W]  (C_in=48).
               Audio: each [L, C_in]         (C_in=20).
            t: diffusion timesteps [B].
            context: list of per-sample umT5 hidden states [L_text, text_dim].
            seq_len: max sequence length (with padding).
            y: optional list of conditional inputs (i2v — stubbed for now).
            first_frame_is_clean: i2v flag.
            no_seq_mask: if True, set seq_lens=None in kwargs so self-attention
                        runs without padding mask. Matches PT CPU fallback
                        (torch.nn.SDPA with attn_mask=None when FlashAttn absent).

        Returns:
            List of per-sample output tensors (video or audio).
        """
        x_emb, e, kwargs = self.prepare_transformer_block_kwargs(
            x=x, t=t, context=context, seq_len=seq_len,
            y=y, first_frame_is_clean=first_frame_is_clean,
        )
        if no_seq_mask:
            kwargs["seq_lens"] = None
        for block in self.blocks:
            x_emb = block(x_emb, **kwargs)
        return self.post_transformer_block_out(x_emb, kwargs["grid_sizes"], e)

    def unpatchify(self, x: mx.array, grid_sizes: mx.array) -> list[mx.array]:
        """Invert patch embedding: [B, L, prod(patch)*out] → list of [out, F, H, W].

        Ports the einsum('fhwpqrc->cfphqwr') reshape from model.py.
        For video with patch_size=(1,2,2), out_dim=48: output_dim=48*4=192.
        """
        out_prod = math.prod(self.patch_size)
        # x: [B, L, out_prod * out_dim]
        B = x.shape[0]
        results = []
        for i in range(B):
            f_val, h_val, w_val = int(grid_sizes[i, 0]), int(grid_sizes[i, 1]), int(grid_sizes[i, 2])
            seq_len_i = f_val * h_val * w_val
            # Take non-padded tokens
            xi = x[i, :seq_len_i]  # [L, out_prod * out_dim]
            # Reshape: einsum('fhwpqrc->cfphqwr')
            # L = f*p*q*r = F * H/2 * W/2 * prod(patch)
            # → (F, H/2, W/2, p, q, r, C_out)
            # → transpose to (C_out, F, p, H/2, q, W/2, r)
            # → reshape to (C_out, F*p, H/2*q, W/2*r)
            p = self.patch_size  # (1, 2, 2) for video
            xi = xi.reshape(f_val, h_val, w_val, p[0], p[1], p[2], self.out_dim)
            # (f, h, w, pt, ph, pw, c) → (c, f, pt, h, ph, w, pw)
            xi = mx.transpose(xi, (6, 0, 3, 1, 4, 2, 5))
            # Reshape: (c, f*pt, h*ph, w*pw)
            xi = xi.reshape(self.out_dim, f_val * p[0], h_val * p[1], w_val * p[2])
            results.append(xi)
        return results

    def post_transformer_block_out(self, x: mx.array, grid_sizes: mx.array,
                                    e: mx.array) -> list[mx.array]:
        """Head + unpatchify.

        Args:
            x: hidden states [B, L, dim].
            grid_sizes: per-sample grid.
            e: time embedding [B, L, dim] (singleton, from time_embedding).
        Returns:
            List of per-sample tensors.
        """
        x = self.head(x, e)
        if self.is_audio_type:
            # Audio: strip padding, return as-is (no unpatchify needed)
            results = []
            for i in range(x.shape[0]):
                gs = int(grid_sizes[i, 0])  # L'
                results.append(x[i, :gs])
        else:
            results = self.unpatchify(x, grid_sizes)
        return [u.astype(mx.bfloat16) for u in results]


# ════════════════════════════════════════════════════════════════════════════
#  WanAttentionBlock — self-attn, cross-attn, FFN, modulation (§2.2)
# ════════════════════════════════════════════════════════════════════════════

class WanSelfAttention(nn.Module):
    """Self-attention with QK RMSNorm and RoPE for a single DiT block.

    PT: model.py L198-265.  Drops flash_attn and sequence-parallel paths;
    routes through ``mlx_ovi.attention.sdpa_attention`` instead.

    Args:
        dim: feature dimension (3072).
        num_heads: number of attention heads (24).
        qk_norm: if True, apply WanRMSNorm to q/k before reshaping.
        eps: norm epsilon (1e-6).
    """

    def __init__(self, dim: int, num_heads: int,
                 qk_norm: bool = True, eps: float = 1e-6):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qk_norm = qk_norm
        self.eps = eps

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)

        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def _qkv_fn(self, x: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        """Project x → q, k, v and reshape to [B, L, num_heads, head_dim]."""
        B, L, _ = x.shape[:3]
        n, d = self.num_heads, self.head_dim

        q = self.norm_q(self.q(x))   # [B, L, dim]
        q = q.reshape(B, L, n, d)
        k = self.norm_k(self.k(x))   # [B, L, dim]
        k = k.reshape(B, L, n, d)
        v = self.v(x)                 # [B, L, dim]
        v = v.reshape(B, L, n, d)
        return q, k, v

    def __call__(self, x: mx.array, seq_lens: mx.array,
                 grid_sizes: mx.array,
                 freqs: tuple[mx.array, mx.array]) -> mx.array:
        """Self-attention with RoPE via SDPA.

        Args:
            x: [B, L, dim] hidden states (already modulated).
            seq_lens: [B] int — actual sequence lengths per sample.
            grid_sizes: [B, 3] (video) or [B, 1] (audio).
            freqs: (cos, sin) mx arrays for RoPE.

        Returns:
            [B, L, dim] attention output.
        """
        from .rope import mlx_rope_apply

        q, k, v = self._qkv_fn(x)

        # Apply RoPE (q, k in fp32 for rotation precision)
        q = mlx_rope_apply(q.astype(mx.float32), grid_sizes, freqs)
        k = mlx_rope_apply(k.astype(mx.float32), grid_sizes, freqs)

        # SDPA (replaces flash_attention)
        from .attention import sdpa_attention
        out = sdpa_attention(q=q, k=k, v=v, k_lens=seq_lens)

        # Flatten heads and output projection
        out = out.reshape(out.shape[0], out.shape[1], -1)  # [B, L, dim]
        out = self.o(out)
        return out


class WanT2VCrossAttention(nn.Module):
    """Text-to-video cross-attention (q from latent, k/v from text context).

    PT: model.py L268-294.  No RoPE — the text context is not positional.

    Args:
        dim: feature dimension (3072).
        num_heads: number of attention heads (24).
        qk_norm: if True, apply WanRMSNorm to q/k.
        eps: norm epsilon (1e-6).
    """

    def __init__(self, dim: int, num_heads: int,
                 qk_norm: bool = True, eps: float = 1e-6):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qk_norm = qk_norm
        self.eps = eps

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)

        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def _qkv_fn(self, x: mx.array,
                context: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        """q from x, k/v from context."""
        B, Lq, _ = x.shape[:3]
        Lk = context.shape[1]
        n, d = self.num_heads, self.head_dim

        q = self.norm_q(self.q(x))
        q = q.reshape(B, Lq, n, d)
        k = self.norm_k(self.k(context))
        k = k.reshape(B, Lk, n, d)
        v = self.v(context)
        v = v.reshape(B, Lk, n, d)
        return q, k, v

    def __call__(self, x: mx.array, context: mx.array,
                 context_lens: mx.array) -> mx.array:
        """Cross-attention via SDPA.

        Args:
            x: [B, Lq, dim] query source (latent).
            context: [B, Lk, dim] key/value source (text context).
            context_lens: [B] int — actual context lengths.

        Returns:
            [B, Lq, dim] attention output.
        """
        from .attention import sdpa_attention

        q, k, v = self._qkv_fn(x, context)
        out = sdpa_attention(q=q, k=k, v=v, k_lens=context_lens)
        out = out.reshape(out.shape[0], out.shape[1], -1)
        out = self.o(out)
        return out


class WanAttentionBlock(nn.Module):
    """One per-tower transformer block (self-attn + cross-attn + FFN, AdaLN).

    Order per layer (brief §2.2, PT model.py L376-471):

      1. ``ModulationAdd`` splits the 6-channel timestep embed *e* into
         6 modulation chunks (forced bf16).
      2. **Self-attn**: norm1 → AdaLN (shift=e[0], scale=e[1])
         → QKV → RMSNorm(q,k) → RoPE(q,k) → SDPA → o.
         Residual gated by ``e[2]``.
      3. **Cross-attn**: norm3 → T2V cross-attn (q from latent, k/v from
         context) → residual.
      4. **FFN**: norm2 → AdaLN (shift=e[3], scale=e[4])
         → Linear → GELU-tanh → Linear.
         Residual gated by ``e[5]``.

    Args:
        dim:              feature dimension (3072).
        ffn_dim:          FFN hidden dimension (14336).
        num_heads:        attention heads (24).
        qk_norm:          enable QK RMSNorm (True).
        cross_attn_norm:  enable cross-attn pre-norm (True).
        eps:              norm epsilon (1e-6).
    """

    def __init__(self, dim: int = 3072, ffn_dim: int = 14336,
                 num_heads: int = 24,
                 qk_norm: bool = True, cross_attn_norm: bool = True,
                 eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.cross_attn_norm = cross_attn_norm

        # Norms
        self.norm1 = WanLayerNorm(dim, eps)
        self.norm2 = WanLayerNorm(dim, eps)
        self.norm3 = WanLayerNorm(
            dim, eps,
            elementwise_affine=True) if cross_attn_norm else nn.Identity()

        # Sub-modules
        self.self_attn = WanSelfAttention(dim, num_heads, qk_norm, eps)
        self.cross_attn = WanT2VCrossAttention(dim, num_heads, qk_norm, eps)

        # FFN: Linear → GELU(tanh) → Linear
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            lambda x: gelu_tanh(x),
            nn.Linear(ffn_dim, dim),
        )

        # 6-way AdaLN modulation
        self.modulation = ModulationAdd(dim, 6)

    def __call__(
        self,
        x: mx.array,
        e: mx.array,
        seq_lens: mx.array,
        grid_sizes: mx.array,
        freqs: tuple[mx.array, mx.array],
        context: mx.array,
        context_lens: mx.array,
    ) -> mx.array:
        """Forward pass matching PT ``WanAttentionBlock.forward`` exactly.

        Args:
            x:             hidden states, shape [B, L, dim].
            e:             timestep embedding, shape [B, L, 6, dim] in bf16.
            seq_lens:      [B] int — actual sequence lengths.
            grid_sizes:    [B, 3] (video) or [B, 1] (audio).
            freqs:         (cos, sin) mx arrays for RoPE.
            context:       text conditioning, shape [B, text_len, dim].
            context_lens:  [B] int — actual context lengths.

        Returns:
            Updated hidden states, shape [B, L, dim].
        """
        assert len(e.shape) == 4 and e.shape[2] == 6, \
            f"e must be [B, L, 6, dim], got {e.shape}"

        # ── Modulation: ModulationAdd + chunk into 6 ──
        e_mod = self.modulation(e)  # [B, L, 6, dim], bf16
        # Split along dim 2 into 6 tensors [B, L, 1, dim] each, then squeeze
        e0 = e_mod[:, :, 0:1, :]   # [B, L, 1, dim]
        e1 = e_mod[:, :, 1:2, :]
        e2 = e_mod[:, :, 2:3, :]
        e3 = e_mod[:, :, 3:4, :]
        e4 = e_mod[:, :, 4:5, :]
        e5 = e_mod[:, :, 5:6, :]

        # ── Self-attention ──
        # norm1(x) in bf16, AdaLN: * (1 + e1) + e0
        y = self.self_attn(
            self.norm1(x).astype(mx.bfloat16) * (1.0 + e1.squeeze(2)) + e0.squeeze(2),
            seq_lens, grid_sizes, freqs,
        )
        # Residual gate: x += y * e2.squeeze(2)  (bf16 multiply)
        x = x + y * e2.squeeze(2).astype(x.dtype)

        # ── Cross-attention ──
        x = x + self.cross_attn(
            self.norm3(x) if self.cross_attn_norm else x,
            context, context_lens,
        )

        # ── FFN ──
        # norm2(x) in bf16, AdaLN: * (1 + e4) + e3
        y_ffn = self.ffn(
            self.norm2(x).astype(mx.bfloat16) * (1.0 + e4.squeeze(2)) + e3.squeeze(2)
        )
        # Residual gate: x += y_ffn * e5.squeeze(2)
        x = x + y_ffn * e5.squeeze(2).astype(x.dtype)

        return x
