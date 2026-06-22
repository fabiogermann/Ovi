"""TOD VAE decode path in MLX — audio latent → mel spectrogram.

Implements the VAE Decoder1D (decode-only) from the TOD (Time-of-Day?)
autoencoder used in MMAudio. Takes the audio latent [B, 20, L] from the
DiT and decodes it to a mel spectrogram [B, 80, L'].

Architecture (16k mode):
    VAE(data_dim=80, embed_dim=20, hidden_dim=384)
    Decoder1D: ch_mult=(1,2,4), num_res_blocks=2, attn_layers=[3], down_layers=[0]

Building blocks ported from PT:
    - MPConv1D (magnitude-preserving Conv1d with weight normalization)
    - ResnetBlock1D (SiLU/0.596 with residual mp_sum)
    - AttnBlock1D (single-head SDPA with QKV from MPConv1D)
    - Upsample1D (nearest-exact interpolation + conv)
    - Decoder1D (full decode chain)

The model's remove_weight_norm() is always called before inference, so
weights are stored in normalized form. In MLX we use regular Conv1d with
the normalized weights.

Per-channel data normalization constants (DATA_MEAN_80D, DATA_STD_80D)
are applied after decode: unnormalize(x) = x * std + mean.
"""

from __future__ import annotations

import math
from typing import Optional

import mlx.core as mx
import mlx.nn as nn


# ═══════════════════════════════════════════════════════════════════════════════
# Constants: per-channel mel-band normalization (80-band, 16kHz mode)
# ═══════════════════════════════════════════════════════════════════════════════

DATA_MEAN_80D = [
    -1.6058, -1.3676, -1.2520, -1.2453, -1.2078, -1.2224, -1.2419, -1.2439,
    -1.2922, -1.2927, -1.3170, -1.3543, -1.3401, -1.3836, -1.3907, -1.3912,
    -1.4313, -1.4152, -1.4527, -1.4728, -1.4568, -1.5101, -1.5051, -1.5172,
    -1.5623, -1.5373, -1.5746, -1.5687, -1.6032, -1.6131, -1.6081, -1.6331,
    -1.6489, -1.6489, -1.6700, -1.6738, -1.6953, -1.6969, -1.7048, -1.7280,
    -1.7361, -1.7495, -1.7658, -1.7814, -1.7889, -1.8064, -1.8221, -1.8377,
    -1.8417, -1.8643, -1.8857, -1.8929, -1.9173, -1.9379, -1.9531, -1.9673,
    -1.9824, -2.0042, -2.0215, -2.0436, -2.0766, -2.1064, -2.1418, -2.1855,
    -2.2319, -2.2767, -2.3161, -2.3572, -2.3954, -2.4282, -2.4659, -2.5072,
    -2.5552, -2.6074, -2.6584, -2.7107, -2.7634, -2.8266, -2.8981, -2.9673,
]

DATA_STD_80D = [
    1.0291, 1.0411, 1.0043, 0.9820, 0.9677, 0.9543, 0.9450, 0.9392,
    0.9343, 0.9297, 0.9276, 0.9263, 0.9242, 0.9254, 0.9232, 0.9281,
    0.9263, 0.9315, 0.9274, 0.9247, 0.9277, 0.9199, 0.9188, 0.9194,
    0.9160, 0.9161, 0.9146, 0.9161, 0.9100, 0.9095, 0.9145, 0.9076,
    0.9066, 0.9095, 0.9032, 0.9043, 0.9038, 0.9011, 0.9019, 0.9010,
    0.8984, 0.8983, 0.8986, 0.8961, 0.8962, 0.8978, 0.8962, 0.8973,
    0.8993, 0.8976, 0.8995, 0.9016, 0.8982, 0.8972, 0.8974, 0.8949,
    0.8940, 0.8947, 0.8936, 0.8939, 0.8951, 0.8956, 0.9017, 0.9167,
    0.9436, 0.9690, 1.0003, 1.0225, 1.0381, 1.0491, 1.0545, 1.0604,
    1.0761, 1.0929, 1.1089, 1.1196, 1.1176, 1.1156, 1.1117, 1.1070,
]


# ═══════════════════════════════════════════════════════════════════════════════
# Normalize (pixel norm / group norm predecessor)
# ═══════════════════════════════════════════════════════════════════════════════

def normalize(x: mx.array, dim: int = 1, eps: float = 1e-4) -> mx.array:
    """Normalize x to unit magnitude (EDM2 magnitude-preserving norm).

    Matches ovi/modules/mmaudio/ext/autoencoder/edm2_utils.py:normalize().

    PT signature: normalize(x, dim=None, eps=1e-4)
      - dim=None → reduce over all non-batch dims (1, ..., ndim-1)
      - dim=1    → reduce over dim 1 only (channel axis, per-position)
      - dim=2    → reduce over dim 2 only (used in AttnBlock for QKV norm)

    In ResnetBlock forward, PT calls normalize(x, dim=1): normalizes each
    spatial position independently over the channel dimension. This gives
    norm shape (B, 1, L) — one scale factor per (batch, position).

    Formula:
        norm = vector_norm(x, dim=reduce_dims)  [L2 norm, keepdim=True]
        alpha = sqrt(norm.numel / x.numel)
        denom = eps + alpha * norm
        return x / denom
    """
    # Determine reduction axes
    reduce_axes = (dim,)  # normalize over the given single dimension

    # Per-(batch, other_dims) L2 norm: sum of squares over reduce_axes
    norm = mx.sqrt(mx.sum(mx.square(x.astype(mx.float32)), axis=reduce_axes, keepdims=True))

    # alpha = sqrt(norm.numel / x.numel)
    # norm has shape x.shape with reduce_axes collapsed to 1
    # norm.numel = x.numel / prod(x.shape[d] for d in reduce_axes)
    norm_numel = x.size // math.prod(x.shape[a] for a in reduce_axes)
    x_numel = x.size
    alpha = math.sqrt(norm_numel / x_numel)

    # Denominator = eps + alpha * norm  (matches torch.add(eps, norm, alpha=alpha))
    denom = eps + alpha * norm
    return x / denom.astype(x.dtype)


# ═══════════════════════════════════════════════════════════════════════════════
# MPConv1D — magnitude-preserving Conv1d (weight-normalised, same-padding)
# ═══════════════════════════════════════════════════════════════════════════════

class MPConv1D(nn.Module):
    """Magnitude-preserving Conv1d with optional gain.

    Mimics MPConv1D from edm2_utils.py after remove_weight_norm().
    Weights are stored in normalised form (already divided by sqrt(numel)).

    PT weight layout: (O, I, K). MLX weight layout: (O, K, I).
    The converter handles the permute.

    gain is multiplied into the weight at forward time. This supports
    the learnable_gain pattern on conv_out layers where gain = (1 + learnable_gain).
    For layers without gain, pass gain=1.0.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int):
        super().__init__()
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2
        # MLX Conv1d weight: (O, K, I)
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=1,
            padding=0,  # manual padding
            bias=False,
        )

    def __call__(self, x: mx.array, gain: float = 1.0) -> mx.array:
        """Forward with optional gain multiplier on weight.

        Input/output convention: (B, C, L) — PyTorch-style channel-first.
        Internally transposes to/from MLX's (B, L, C) for mx.conv1d.
        """
        w = self.conv.weight
        if gain != 1.0:
            w = w * mx.array(gain, dtype=w.dtype)

        # Manual same-padding on the length axis.
        # x is (B, C, L); pad axis 2 (L) before transposing.
        pad = self.padding
        if pad > 0:
            x = mx.pad(x, [(0, 0), (0, 0), (pad, pad)], mode="constant")

        # MLX conv1d expects (B, L, C); transpose from (B, C, L).
        x = mx.transpose(x, (0, 2, 1))  # (B, C, L+2pad) → (B, L+2pad, C)
        out = mx.conv1d(x, w, stride=1, padding=0, dilation=1, groups=1)
        # Transpose back to (B, C, L).
        return mx.transpose(out, (0, 2, 1))


# ═══════════════════════════════════════════════════════════════════════════════
# Activation helpers
# ═══════════════════════════════════════════════════════════════════════════════

def mp_silu(x: mx.array) -> mx.array:
    """Magnitude-preserving SiLU: silu(x) / 0.596 (Equation 81)."""
    return nn.silu(x) / 0.596


def mp_sum(a: mx.array, b: mx.array, t: float = 0.5) -> mx.array:
    """Magnitude-preserving sum: a.lerp(b, t) / sqrt((1-t)^2 + t^2) (Equation 88)."""
    # lerp: a + t * (b - a) = (1-t)*a + t*b
    # MLX doesn't have lerp, so compute directly
    result = (1.0 - t) * a + t * b
    return result / math.sqrt((1.0 - t) ** 2 + t**2)


# ═══════════════════════════════════════════════════════════════════════════════
# ResnetBlock1D — residual block with pixel norm and mp-sum residual
# ═══════════════════════════════════════════════════════════════════════════════

class ResnetBlock1D(nn.Module):
    """1D ResNet block used in the TOD VAE encoder/decoder.

    Forward:
        h = normalize(x, dim=1)
        h = mp_silu(h) → conv1 → mp_silu → conv2
        if in_dim != out_dim: x = shortcut(x)
        return mp_sum(x, h, t=0.3)
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        kernel_size: int = 3,
        use_norm: bool = True,
        conv_shortcut: bool = False,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.use_norm = use_norm
        self.use_conv_shortcut = conv_shortcut

        self.conv1 = MPConv1D(in_dim, out_dim, kernel_size)
        self.conv2 = MPConv1D(out_dim, out_dim, kernel_size)

        if in_dim != out_dim:
            if conv_shortcut:
                self.shortcut = MPConv1D(in_dim, out_dim, kernel_size)
            else:
                self.shortcut = MPConv1D(in_dim, out_dim, 1)
        else:
            self.shortcut = None

    def __call__(self, x: mx.array) -> mx.array:
        if self.use_norm:
            # PT: normalize(x, dim=1) replaces x; normalized x is used for
            # BOTH the conv path and the mp_sum residual.
            # dim=1 = normalize over the channel dimension only (per-position).
            x = normalize(x, dim=1)

        h = mp_silu(x)
        h = self.conv1(h)
        h = mp_silu(h)
        h = self.conv2(h)

        if self.shortcut is not None:
            x = self.shortcut(x)

        return mp_sum(x, h, t=0.3)


# ═══════════════════════════════════════════════════════════════════════════════
# AttnBlock1D — single-head self-attention
# ═══════════════════════════════════════════════════════════════════════════════

class AttnBlock1D(nn.Module):
    """Single-head self-attention block for TOD VAE.

    QKV computed via MPConv1D(kernel=1) → reshape to [B, num_heads, C_per_head, 3, L].
    q,k,v are normalised before SDPA. Residual via mp_sum(x, out, t=0.3).
    """

    def __init__(self, in_channels: int, num_heads: int = 1):
        super().__init__()
        self.in_channels = in_channels
        self.num_heads = num_heads
        self.qkv = MPConv1D(in_channels, in_channels * 3, 1)
        self.proj_out = MPConv1D(in_channels, in_channels, 1)

    def __call__(self, x: mx.array) -> mx.array:
        # x: [B, C, L]
        B, C, L = x.shape
        n = self.num_heads

        # QKV projection → [B, C*3, L]
        y = self.qkv(x)
        # Reshape to [B, n, (C//n), 3, L]
        c_per_head = C // n
        y = y.reshape(B, n, c_per_head, 3, L)

        # Split Q, K, V along dim=3
        q = y[..., 0, :]  # [B, n, c_per_head, L]
        k = y[..., 1, :]
        v = y[..., 2, :]

        # Normalize Q, K, V along channel dim
        q = normalize(q, dim=2)
        k = normalize(k, dim=2)
        v = normalize(v, dim=2)

        # SDPA: [B, n, L, c_per_head]
        q_t = q.transpose(0, 1, 3, 2)  # [B, n, L, c_per_head]
        k_t = k.transpose(0, 1, 3, 2)
        v_t = v.transpose(0, 1, 3, 2)

        h = mx.fast.scaled_dot_product_attention(q_t, k_t, v_t, scale=1.0 / math.sqrt(q_t.shape[-1]))
        # h: [B, n, L, c_per_head]

        # Merge heads back: [B, L, n * c_per_head] = [B, L, C]
        h = h.transpose(0, 2, 1, 3).reshape(B, L, C)
        # Back to [B, C, L]
        h = h.transpose(0, 2, 1)

        h = self.proj_out(h)
        return mp_sum(x, h, t=0.3)


# ═══════════════════════════════════════════════════════════════════════════════
# Upsample1D — nearest-exact interpolation + optional conv
# ═══════════════════════════════════════════════════════════════════════════════

class Upsample1D(nn.Module):
    """Nearest-exact 2x upsample with optional Conv1d refinement.

    Uses F.interpolate(scale_factor=2.0, mode='nearest-exact') then
    optionally a Conv1d(kernel_size=3).
    """

    def __init__(self, in_channels: int, with_conv: bool):
        super().__init__()
        self.with_conv = with_conv
        if with_conv:
            self.conv = MPConv1D(in_channels, in_channels, 3)

    def __call__(self, x: mx.array) -> mx.array:
        # x: [B, C, L]
        # Nearest-exact upsample by 2x
        # MLX doesn't have interpolate; use repeat + reshape
        B, C, L = x.shape
        # Repeat each sample: [B, C, L] → [B, C, L*2]
        x = mx.repeat(x, 2, axis=2)

        if self.with_conv:
            x = self.conv(x)
        return x


# ═══════════════════════════════════════════════════════════════════════════════
# Decoder1D — VAE decoder (latent → mel spectrogram)
# ═══════════════════════════════════════════════════════════════════════════════

class Decoder1D(nn.Module):
    """TOD VAE Decoder1D: latent z → mel spectrogram.

    Architecture (16k mode):
        conv_in (embed_dim → block_in)
        mid: ResnetBlock1D → AttnBlock1D → ResnetBlock1D (with clamp)
        up layers (reversed): ResnetBlocks (num_res_blocks+1 per level)
            + optional AttnBlock1D + optional Upsample1D
        mp_silu → conv_out (with learnable_gain)

    Config:
        dim=384, ch_mult=(1,2,4), num_res_blocks=2,
        attn_layers=[3], down_layers=[0], embed_dim=20, out_dim=80
    """

    def __init__(
        self,
        dim: int,
        out_dim: int,
        ch_mult: tuple = (1, 2, 4),
        num_res_blocks: int = 2,
        attn_layers: Optional[list] = None,
        down_layers: Optional[list] = None,
        kernel_size: int = 3,
        resamp_with_conv: bool = True,
        embed_dim: int = 20,
        clip_act: float = 256.0,
    ):
        super().__init__()
        if attn_layers is None:
            attn_layers = []
        if down_layers is None:
            down_layers = []

        self.num_layers = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.out_dim = out_dim
        self.clip_act = clip_act
        # down_layers from encoder become upsample_layers in decoder (shifted by 1)
        self.upsample_layers = [i + 1 for i in down_layers]

        # Starting channels (deepest level)
        block_in = dim * ch_mult[-1]

        # conv_in: embed_dim → block_in
        self.conv_in = MPConv1D(embed_dim, block_in, kernel_size)

        # Middle
        self.mid_block_1 = ResnetBlock1D(block_in, block_in, kernel_size)
        self.mid_attn_1 = AttnBlock1D(block_in)
        self.mid_block_2 = ResnetBlock1D(block_in, block_in, kernel_size)

        # Upsampling layers (reversed ch_mult)
        self.up_layers = []
        for i_level in reversed(range(self.num_layers)):
            block_out = dim * ch_mult[i_level]

            # num_res_blocks + 1 blocks per level
            blocks = []
            for _ in range(num_res_blocks + 1):
                blocks.append(
                    ResnetBlock1D(block_in, block_out, kernel_size)
                )
                block_in = block_out

            # Attention blocks
            attns = []
            if i_level in attn_layers:
                for _ in range(num_res_blocks + 1):
                    attns.append(AttnBlock1D(block_in))

            # Optional upsample
            upsample = None
            if i_level in self.upsample_layers:
                upsample = Upsample1D(block_in, resamp_with_conv)

            self.up_layers.append({
                "blocks": blocks,
                "attns": attns,
                "upsample": upsample,
            })

        # Output conv
        self.conv_out = MPConv1D(block_in, out_dim, kernel_size)
        self.learnable_gain = mx.zeros(())

    def __call__(self, z: mx.array) -> mx.array:
        """Decode latent z to mel spectrogram.

        Args:
            z: Audio latent, shape (B, embed_dim, L_latent).

        Returns:
            Mel spectrogram, shape (B, out_dim, L_mel).
        """
        # z → block_in
        h = self.conv_in(z)

        # Middle
        h = self.mid_block_1(h)
        h = self.mid_attn_1(h)
        h = self.mid_block_2(h)
        h = mx.clip(h, -self.clip_act, self.clip_act)

        # Upsampling (reversed)
        for layer in self.up_layers:
            for i_block in range(self.num_res_blocks + 1):
                h = layer["blocks"][i_block](h)
                if i_block < len(layer["attns"]):
                    h = layer["attns"][i_block](h)
                h = mx.clip(h, -self.clip_act, self.clip_act)
            if layer["upsample"] is not None:
                h = layer["upsample"](h)

        # Final
        h = mp_silu(h)
        # conv_out with learnable_gain
        gain = 1.0 + self.learnable_gain
        h = self.conv_out(h, gain=float(gain))
        return h


# ═══════════════════════════════════════════════════════════════════════════════
# VAE — full autoencoder wrapper (decode-only for our use case)
# ═══════════════════════════════════════════════════════════════════════════════

class VAE(nn.Module):
    """TOD VAE wrapper with per-channel mel-band normalization.

    For 16k mode: data_dim=80, embed_dim=20, hidden_dim=384.

    Decode path: z → Decoder1D → unnormalize → mel spectrogram.
    """

    def __init__(
        self,
        data_dim: int = 80,
        embed_dim: int = 20,
        hidden_dim: int = 384,
    ):
        super().__init__()
        self.data_dim = data_dim
        self.embed_dim = embed_dim

        # Per-channel normalization constants
        if data_dim == 80:
            self.data_mean = mx.array(DATA_MEAN_80D, dtype=mx.float32).reshape(1, -1, 1)
            self.data_std = mx.array(DATA_STD_80D, dtype=mx.float32).reshape(1, -1, 1)
        else:
            raise ValueError(f"Unsupported data_dim={data_dim}, expected 80 for 16k mode")

        self.decoder = Decoder1D(
            dim=hidden_dim,
            out_dim=data_dim,
            ch_mult=(1, 2, 4),
            num_res_blocks=2,
            attn_layers=[3],
            down_layers=[0],
            embed_dim=embed_dim,
        )

    def decode(self, z: mx.array, unnormalize: bool = True) -> mx.array:
        """Decode latent to mel spectrogram.

        Args:
            z: Latent vector, shape (B, embed_dim, L_latent).
            unnormalize: If True, apply per-channel unnormalization.

        Returns:
            Mel spectrogram, shape (B, data_dim, L_mel).
        """
        dec = self.decoder(z)
        if unnormalize:
            dec = self.unnormalize(dec)
        return dec

    def unnormalize(self, x: mx.array) -> mx.array:
        """Reverse per-channel normalization: x * std + mean."""
        return x * self.data_std + self.data_mean

    def __call__(self, z: mx.array, unnormalize: bool = True) -> mx.array:
        return self.decode(z, unnormalize=unnormalize)


# ═══════════════════════════════════════════════════════════════════════════════
# Convenience: VAE_16k factory
# ═══════════════════════════════════════════════════════════════════════════════

def VAE_16k() -> VAE:
    """Build the 16kHz TOD VAE model (data_dim=80, embed_dim=20, hidden_dim=384)."""
    return VAE(data_dim=80, embed_dim=20, hidden_dim=384)


# ═══════════════════════════════════════════════════════════════════════════════
# End-to-end wrapped_decode: latent → VAE decode → BigVGAN vocode → waveform
# ═══════════════════════════════════════════════════════════════════════════════

def wrapped_decode(
    z: mx.array,
    vae: VAE,
    bigvgan,  #: BigVGAN
) -> mx.array:
    """Full audio decode chain: latent → mel → waveform.

    Mirrors FeaturesUtils.wrapped_decode() from the PyTorch source:

        mel_decoded = vae.decode(z)          # [B, 80, L_mel]
        audio = bigvgan(mel_decoded)          # [B, 1, T_wav]

    No STFT is involved — the VAE decode produces mel spectrograms directly,
    and BigVGAN converts mel to waveform in a single forward pass (§2.7).

    Args:
        z: Audio latent, shape (B, 20, L_latent) or (1, 20, L_latent).
        vae: TOD VAE model (decode-only).
        bigvgan: BigVGAN vocoder model.

    Returns:
        Waveform, shape (B, 1, T_wav). Sample rate: 16 kHz.
    """
    mel = vae.decode(z, unnormalize=True)
    audio = bigvgan(mel)
    return audio
