"""Wan 2.2 video VAE decode in MLX — faithful port of vae2_2.py WanVAE_.

Architecture: WanVAE_(z_dim=48, dec_dim=256, dim_mult=[1,2,4,4],
              num_res_blocks=2, temperal_upsample=[False,True,True])

Decodes latent (B, 48, T, H, W) → video (B, 3, T*4, H*8, W*8).

Weight layout in ckpts/mlx/video_vae.mlx.safetensors:
  - Conv3d weights are in PyTorch format: (O, I, kT, kH, kW)
  - Conv2d weights are in PyTorch format: (O, I, kH, kW)
  - We permute at load time in _load_weights().

Tensor convention in this module: channel-first (B, C, T, H, W),
matching the PyTorch source. Transpositions happen inside conv helpers.
"""

from __future__ import annotations

import math
from typing import Optional

import mlx.core as mx
import mlx.nn as nn

# ─────────────────────────────────────────────────────────────────────────────
# Per-channel latent normalization constants — copied verbatim from vae2_2.py
# ─────────────────────────────────────────────────────────────────────────────

LATENT_MEAN: list[float] = [
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557,
    -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825,
    -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
    -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230,
    -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748,
    0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
]

LATENT_STD: list[float] = [
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
    0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
    0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
    0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
    0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
]

# scale = 1.0 / std  (matches vae2_2.py Wan2_2_VAE self.scale=[mean, 1/std])
LATENT_SCALE: list[float] = [1.0 / s for s in LATENT_STD]

# Cache temporal window — matches PyTorch CACHE_T=2
CACHE_T = 2


# ─────────────────────────────────────────────────────────────────────────────
# Low-level conv helpers (channel-first layout)
# ─────────────────────────────────────────────────────────────────────────────

def _conv3d(x: mx.array, w: mx.array, b: Optional[mx.array],
            stride=(1, 1, 1), padding=(0, 0, 0)) -> mx.array:
    """Conv3d in channel-first layout (B, C, T, H, W).

    w: (C_out, kT, kH, kW, C_in) — MLX weight layout
    """
    # MLX conv3d expects NDHWC
    x_nhwc = mx.transpose(x, (0, 2, 3, 4, 1))
    out = mx.conv3d(x_nhwc, w, stride=stride, padding=padding)
    if b is not None:
        out = out + b
    return mx.transpose(out, (0, 4, 1, 2, 3))


def _conv2d_chfirst(x: mx.array, w: mx.array, b: Optional[mx.array],
                    stride=(1, 1), padding=(0, 0)) -> mx.array:
    """Conv2d in channel-first layout (..., C, H, W).

    w: (C_out, kH, kW, C_in) — MLX weight layout
    """
    *leading, C_in, H, W = x.shape
    N = math.prod(leading)
    x_nhwc = mx.transpose(x.reshape(N, C_in, H, W), (0, 2, 3, 1))
    out = mx.conv2d(x_nhwc, w, stride=stride, padding=padding)
    if b is not None:
        out = out + b
    out = mx.transpose(out, (0, 3, 1, 2))
    return out.reshape(*leading, out.shape[1], out.shape[2], out.shape[3])


# ─────────────────────────────────────────────────────────────────────────────
# RMS_norm
# ─────────────────────────────────────────────────────────────────────────────

class RMS_norm(nn.Module):
    """Channel-first RMSNorm matching vae2_2.py RMS_norm.

    Uses F.normalize(x, dim=1) * sqrt(C) * gamma.
    images=False → gamma shape (C, 1, 1, 1) for 5D tensors.
    images=True  → gamma shape (C, 1, 1)   for 4D tensors.
    """

    def __init__(self, dim: int, images: bool = True):
        super().__init__()
        self.dim = dim
        self.scale = dim ** 0.5
        if not images:
            self.gamma = mx.ones((dim, 1, 1, 1))
        else:
            self.gamma = mx.ones((dim, 1, 1))

    def __call__(self, x: mx.array) -> mx.array:
        # Normalize along channel axis (dim=1)
        norm = mx.sqrt(
            mx.sum(mx.square(x.astype(mx.float32)), axis=1, keepdims=True) + 1e-12
        ).astype(x.dtype)
        return (x / norm) * (self.scale * self.gamma)


# ─────────────────────────────────────────────────────────────────────────────
# CausalConv3d
# ─────────────────────────────────────────────────────────────────────────────

class CausalConv3d(nn.Module):
    """Causal 3D convolution with asymmetric temporal padding.

    Padding: 2*(kT//2) zeros prepended before T-axis, 0 after.
    Spatial: symmetric padding = kH//2 = kW//2.

    For 1×1×1 kernels, no temporal padding is applied.
    """

    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size, padding=0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size, kernel_size)
        if isinstance(padding, int):
            padding = (padding, padding, padding)

        self.kernel_size = tuple(kernel_size)
        # vae2_2.py: _padding[4] = 2*padding[0] (temporal, applied before T)
        self.t_pad = 2 * padding[0]
        self.h_pad = padding[1]
        self.w_pad = padding[2]

        # Weights: MLX layout (O, kT, kH, kW, I)
        kT, kH, kW = kernel_size
        self.weight = mx.zeros((out_channels, kT, kH, kW, in_channels))
        self.bias = mx.zeros((out_channels,))

    def __call__(self, x: mx.array,
                 cache_x: Optional[mx.array] = None) -> mx.array:
        """Forward. x: (B, C, T, H, W) channel-first."""
        # Temporal causal padding
        if self.t_pad > 0:
            if cache_x is not None:
                cache_t = cache_x.shape[2]
                remaining = max(0, self.t_pad - cache_t)
                x = mx.concatenate([cache_x, x], axis=2)
                if remaining > 0:
                    z = mx.zeros(
                        (x.shape[0], x.shape[1], remaining, x.shape[3], x.shape[4]),
                        dtype=x.dtype)
                    x = mx.concatenate([z, x], axis=2)
            else:
                z = mx.zeros(
                    (x.shape[0], x.shape[1], self.t_pad, x.shape[3], x.shape[4]),
                    dtype=x.dtype)
                x = mx.concatenate([z, x], axis=2)

        # Spatial padding
        if self.h_pad > 0 or self.w_pad > 0:
            pads = [(0, 0), (0, 0), (0, 0),
                    (self.h_pad, self.h_pad), (self.w_pad, self.w_pad)]
            x = mx.pad(x, pads)

        return _conv3d(x, self.weight, self.bias)


# ─────────────────────────────────────────────────────────────────────────────
# Cache helper
# ─────────────────────────────────────────────────────────────────────────────

def _make_cache_x(x: mx.array, prev_cache) -> mx.array:
    """Build the next cache entry from last CACHE_T frames of x.

    Mirrors vae2_2.py ResidualBlock / Decoder3d cache logic.
    """
    cache_x = x[:, :, -CACHE_T:, :, :]
    if cache_x.shape[2] < 2 and prev_cache is not None:
        cache_x = mx.concatenate(
            [prev_cache[:, :, -1:, :, :], cache_x], axis=2)
    return cache_x


# ─────────────────────────────────────────────────────────────────────────────
# ResidualBlock
# ─────────────────────────────────────────────────────────────────────────────

class ResidualBlock(nn.Module):
    """Residual block: norm→silu→conv→norm→silu→conv + identity/conv shortcut.

    Weight keys in safetensors (matching PT nn.Sequential indices):
        residual.0.gamma        → norm1 (RMS_norm, images=False)
        residual.2.weight/bias  → conv1 (CausalConv3d in, out, 3)
        residual.3.gamma        → norm2 (RMS_norm, images=False)
        residual.6.weight/bias  → conv2 (CausalConv3d out, out, 3)
        shortcut.weight/bias    → shortcut conv (if in_dim != out_dim)
    """

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        # Named to match safetensors key paths after our remapping
        self.norm1 = RMS_norm(in_dim, images=False)
        self.conv1 = CausalConv3d(in_dim, out_dim, 3, padding=1)
        self.norm2 = RMS_norm(out_dim, images=False)
        self.conv2 = CausalConv3d(out_dim, out_dim, 3, padding=1)
        if in_dim != out_dim:
            self.shortcut = CausalConv3d(in_dim, out_dim, 1)
        else:
            self.shortcut = None

    def __call__(self, x: mx.array,
                 feat_cache: Optional[list] = None,
                 feat_idx: Optional[list] = None) -> mx.array:
        # Shortcut
        h_skip = self.shortcut(x) if self.shortcut is not None else x

        # Residual path
        h = self.norm1(x)
        h = nn.silu(h)

        # conv1 with cache
        if feat_cache is not None:
            idx = feat_idx[0]
            new_cache = _make_cache_x(h, feat_cache[idx])
            h = self.conv1(h, feat_cache[idx])
            feat_cache[idx] = new_cache
            feat_idx[0] += 1
        else:
            h = self.conv1(h)

        h = self.norm2(h)
        h = nn.silu(h)

        # conv2 with cache
        if feat_cache is not None:
            idx = feat_idx[0]
            new_cache = _make_cache_x(h, feat_cache[idx])
            h = self.conv2(h, feat_cache[idx])
            feat_cache[idx] = new_cache
            feat_idx[0] += 1
        else:
            h = self.conv2(h)

        return h + h_skip


# ─────────────────────────────────────────────────────────────────────────────
# AttentionBlock
# ─────────────────────────────────────────────────────────────────────────────

class AttentionBlock(nn.Module):
    """Single-head spatial self-attention, applied per-frame.

    Weight keys:
        norm.gamma          → RMS_norm(dim, images=True)
        to_qkv.weight/bias  → Conv2d(dim, dim*3, 1)
        proj.weight/bias    → Conv2d(dim, dim, 1)
    """

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.norm = RMS_norm(dim, images=True)
        # Conv2d stored as weight/bias in MLX layout (O, kH, kW, I)
        self.to_qkv = _Conv2dParams(dim, dim * 3, 1)
        self.proj = _Conv2dParams(dim, dim, 1)

    def __call__(self, x: mx.array) -> mx.array:
        identity = x
        B, C, T, H, W = x.shape

        # Merge B and T: (B*T, C, H, W)
        x_bt = x.transpose(0, 2, 1, 3, 4).reshape(B * T, C, H, W)

        # Norm
        x_bt = self.norm(x_bt)

        # QKV: (B*T, C*3, H, W)
        qkv = _conv2d_chfirst(x_bt, self.to_qkv.weight, self.to_qkv.bias)
        BT = B * T

        # Split and reshape for SDPA: (BT, 1, H*W, C)
        q = qkv[:, :C, :, :].reshape(BT, C, H * W).transpose(0, 2, 1).reshape(BT, 1, H * W, C)
        k = qkv[:, C:2*C, :, :].reshape(BT, C, H * W).transpose(0, 2, 1).reshape(BT, 1, H * W, C)
        v = qkv[:, 2*C:, :, :].reshape(BT, C, H * W).transpose(0, 2, 1).reshape(BT, 1, H * W, C)

        # SDPA
        scale = 1.0 / math.sqrt(C)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)

        # Back to (BT, C, H, W)
        out = out.reshape(BT, H * W, C).transpose(0, 2, 1).reshape(BT, C, H, W)

        # Proj
        out = _conv2d_chfirst(out, self.proj.weight, self.proj.bias)

        # Back to (B, C, T, H, W)
        out = out.reshape(B, T, C, H, W).transpose(0, 2, 1, 3, 4)
        return out + identity


class _Conv2dParams(nn.Module):
    """Thin wrapper to hold Conv2d weight + bias as module attributes."""

    def __init__(self, in_ch: int, out_ch: int, k: int):
        super().__init__()
        self.weight = mx.zeros((out_ch, k, k, in_ch))
        self.bias = mx.zeros((out_ch,))


# ─────────────────────────────────────────────────────────────────────────────
# DupUp3D — shortcut upsample (no learnable params)
# ─────────────────────────────────────────────────────────────────────────────

class DupUp3D:
    """Duplicate-upsample shortcut — pure duplication, no parameters."""

    def __init__(self, in_channels: int, out_channels: int,
                 factor_t: int, factor_s: int = 1):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = factor_t * factor_s * factor_s
        assert out_channels * self.factor % in_channels == 0
        self.repeats = out_channels * self.factor // in_channels

    def __call__(self, x: mx.array, first_chunk: bool = False) -> mx.array:
        B, C, T, H, W = x.shape
        ft, fs = self.factor_t, self.factor_s

        # Channel repeat: (B, C*repeats, T, H, W)
        x = mx.repeat(x, self.repeats, axis=1)

        # Reshape to separate factor dims: (B, out_channels, ft, fs, fs, T, H, W)
        x = x.reshape(B, self.out_channels, ft, fs, fs, T, H, W)
        # Interleave: (B, out_channels, T, ft, H, fs, W, fs)
        x = x.transpose(0, 1, 5, 2, 6, 3, 7, 4)
        # Collapse: (B, out_channels, T*ft, H*fs, W*fs)
        x = x.reshape(B, self.out_channels, T * ft, H * fs, W * fs)

        if first_chunk:
            x = x[:, :, ft - 1:, :, :]
        return x


# ─────────────────────────────────────────────────────────────────────────────
# Resample
# ─────────────────────────────────────────────────────────────────────────────

class Resample(nn.Module):
    """Spatial/temporal upsample.

    upsample2d: nearest 2× spatial + Conv2d(dim, dim, 3, padding=1)
    upsample3d: CausalConv3d(dim, dim*2, (3,1,1)) temporal expand
                + same 2× spatial + Conv2d

    Weight keys:
        resample.1.weight/bias  → Conv2d (both modes)
        time_conv.weight/bias   → CausalConv3d (upsample3d only)
    """

    def __init__(self, dim: int, mode: str):
        super().__init__()
        assert mode in ("upsample2d", "upsample3d")
        self.dim = dim
        self.mode = mode

        # spatial conv (resample.1)
        self.resample_conv = _Conv2dParams(dim, dim, 3)

        if mode == "upsample3d":
            # time_conv: CausalConv3d(dim, dim*2, (3,1,1), padding=(1,0,0))
            self.time_conv = CausalConv3d(dim, dim * 2, (3, 1, 1), padding=(1, 0, 0))

    def __call__(self, x: mx.array,
                 feat_cache: Optional[list] = None,
                 feat_idx: Optional[list] = None) -> mx.array:
        B, C, T, H, W = x.shape

        if self.mode == "upsample3d":
            if feat_cache is not None:
                idx = feat_idx[0]
                if feat_cache[idx] is None:
                    # First call — skip time_conv, mark as "Rep"
                    feat_cache[idx] = "Rep"
                    feat_idx[0] += 1
                    # x unchanged; fall through to spatial upsample
                else:
                    # Build next cache
                    cache_x = x[:, :, -CACHE_T:, :, :]
                    if cache_x.shape[2] < 2:
                        if feat_cache[idx] != "Rep":
                            cache_x = mx.concatenate(
                                [feat_cache[idx][:, :, -1:, :, :], cache_x], axis=2)
                        else:
                            cache_x = mx.concatenate(
                                [mx.zeros_like(cache_x), cache_x], axis=2)

                    if feat_cache[idx] == "Rep":
                        x_tc = self.time_conv(x)
                    else:
                        x_tc = self.time_conv(x, feat_cache[idx])

                    feat_cache[idx] = cache_x
                    feat_idx[0] += 1

                    # Temporal interleave: (B, 2, C, T, H, W) → (B, C, T*2, H, W)
                    x_tc = x_tc.reshape(B, 2, C, T, H, W)
                    x0 = x_tc[:, 0, :, :, :, :]
                    x1 = x_tc[:, 1, :, :, :, :]
                    x = mx.stack([x0, x1], axis=3).reshape(B, C, T * 2, H, W)
                    T = T * 2
            else:
                # No cache path
                x_tc = self.time_conv(x)
                x_tc = x_tc.reshape(B, 2, C, T, H, W)
                x0 = x_tc[:, 0, :, :, :, :]
                x1 = x_tc[:, 1, :, :, :, :]
                x = mx.stack([x0, x1], axis=3).reshape(B, C, T * 2, H, W)
                T = T * 2

        # Nearest 2× spatial upsample
        x = mx.repeat(x, 2, axis=3)  # H*2
        x = mx.repeat(x, 2, axis=4)  # W*2

        # Conv2d per frame
        H2, W2 = x.shape[3], x.shape[4]
        x_flat = x.reshape(B * T, C, H2, W2)
        x_flat = _conv2d_chfirst(
            x_flat, self.resample_conv.weight, self.resample_conv.bias,
            padding=(1, 1))
        x = x_flat.reshape(B, T, C, H2, W2).transpose(0, 2, 1, 3, 4)

        return x


# ─────────────────────────────────────────────────────────────────────────────
# Up_ResidualBlock
# ─────────────────────────────────────────────────────────────────────────────

class Up_ResidualBlock(nn.Module):
    """Upsample residual block: (num_res_blocks+1) ResBlocks + optional Resample.

    Shortcut: DupUp3D if up_flag, else identity.
    """

    def __init__(self, in_dim: int, out_dim: int,
                 mult: int,
                 temperal_upsample: bool = False,
                 up_flag: bool = False):
        super().__init__()
        self.up_flag = up_flag

        # Residual blocks stored as list attribute
        blocks = []
        cur = in_dim
        for _ in range(mult):
            blocks.append(ResidualBlock(cur, out_dim))
            cur = out_dim
        self.upsamples = blocks  # list — MLX indexes as upsamples.0, upsamples.1, ...

        if up_flag:
            mode = "upsample3d" if temperal_upsample else "upsample2d"
            self.resample_layer = Resample(out_dim, mode=mode)
            self._dup_shortcut = DupUp3D(
                in_dim, out_dim,
                factor_t=2 if temperal_upsample else 1,
                factor_s=2,
            )
        else:
            self.resample_layer = None
            self._dup_shortcut = None

    def __call__(self, x: mx.array,
                 feat_cache: Optional[list] = None,
                 feat_idx: Optional[list] = None,
                 first_chunk: bool = False) -> mx.array:
        x_main = x

        for block in self.upsamples:
            if feat_cache is not None:
                x_main = block(x_main, feat_cache, feat_idx)
            else:
                x_main = block(x_main)

        if self.resample_layer is not None:
            if feat_cache is not None:
                x_main = self.resample_layer(x_main, feat_cache, feat_idx)
            else:
                x_main = self.resample_layer(x_main)

        if self._dup_shortcut is not None:
            x_skip = self._dup_shortcut(x, first_chunk)
            return x_main + x_skip
        else:
            return x_main


# ─────────────────────────────────────────────────────────────────────────────
# Decoder3d
# ─────────────────────────────────────────────────────────────────────────────

class Decoder3d(nn.Module):
    """Wan 2.2 VAE Decoder.

    For z_dim=48, dec_dim=256, dim_mult=[1,2,4,4]:
        dims = [1024, 1024, 1024, 512, 256]
    temperal_upsample=[False, True, True] (derived from [False,True,True][::-1]=[True,True,False])
    Wait — from WanVAE_: temperal_upsample = temperal_downsample[::-1]
    With temperal_downsample=[False,True,True]: temperal_upsample=[True,True,False]
    But we use temperal_upsample directly as passed.
    """

    def __init__(
        self,
        dim: int = 256,
        z_dim: int = 48,
        dim_mult=(1, 2, 4, 4),
        num_res_blocks: int = 2,
        temperal_upsample=(True, True, False),
    ):
        super().__init__()
        mults = [dim_mult[-1]] + list(reversed(dim_mult))
        dims = [dim * m for m in mults]
        # dims = [1024, 1024, 1024, 512, 256]

        self.conv1 = CausalConv3d(z_dim, dims[0], 3, padding=1)

        # Middle: ResBlock, AttentionBlock, ResBlock
        self.middle = [
            ResidualBlock(dims[0], dims[0]),
            AttentionBlock(dims[0]),
            ResidualBlock(dims[0], dims[0]),
        ]

        # Upsamples
        mult = num_res_blocks + 1
        ups = []
        for i, (in_d, out_d) in enumerate(zip(dims[:-1], dims[1:])):
            t_up = temperal_upsample[i] if i < len(temperal_upsample) else False
            up_flag = (i != len(dim_mult) - 1)
            ups.append(Up_ResidualBlock(in_d, out_d, mult=mult,
                                        temperal_upsample=t_up, up_flag=up_flag))
        self.upsamples = ups

        # Head: RMS_norm → silu → CausalConv3d(dims[-1], 12, 3)
        self.head_norm = RMS_norm(dims[-1], images=False)
        self.head_conv = CausalConv3d(dims[-1], 12, 3, padding=1)

    def __call__(self, x: mx.array,
                 feat_cache: Optional[list] = None,
                 feat_idx: Optional[list] = None,
                 first_chunk: bool = False) -> mx.array:
        # conv1
        if feat_cache is not None:
            idx = feat_idx[0]
            new_cache = _make_cache_x(x, feat_cache[idx])
            x = self.conv1(x, feat_cache[idx])
            feat_cache[idx] = new_cache
            feat_idx[0] += 1
        else:
            x = self.conv1(x)

        # Middle
        if feat_cache is not None:
            x = self.middle[0](x, feat_cache, feat_idx)
        else:
            x = self.middle[0](x)
        x = self.middle[1](x)  # AttentionBlock — no cache
        if feat_cache is not None:
            x = self.middle[2](x, feat_cache, feat_idx)
        else:
            x = self.middle[2](x)

        # Upsamples
        for layer in self.upsamples:
            if feat_cache is not None:
                x = layer(x, feat_cache, feat_idx, first_chunk)
            else:
                x = layer(x)

        # Head
        x = self.head_norm(x)
        x = nn.silu(x)
        if feat_cache is not None:
            idx = feat_idx[0]
            new_cache = _make_cache_x(x, feat_cache[idx])
            x = self.head_conv(x, feat_cache[idx])
            feat_cache[idx] = new_cache
            feat_idx[0] += 1
        else:
            x = self.head_conv(x)

        return x


# ─────────────────────────────────────────────────────────────────────────────
# unpatchify
# ─────────────────────────────────────────────────────────────────────────────

def unpatchify(x: mx.array, patch_size: int = 2) -> mx.array:
    """Reverse pixel-shuffle for 5D tensors.

    Input:  (B, C*r*q, T, H, W) where r=q=patch_size
    Output: (B, C, T, H*patch_size, W*patch_size)

    Mirrors vae2_2.py unpatchify (5D branch):
        x = rearrange(x, "b (c r q) f h w -> b c f (h q) (w r)", q=p, r=p)
    """
    if patch_size == 1:
        return x
    B, Cpq, T, H, W = x.shape
    p = patch_size
    C = Cpq // (p * p)
    # (B, C, r, q, T, H, W)  where r=q=p
    x = x.reshape(B, C, p, p, T, H, W)
    # rearrange "b c r q f h w -> b c f (h q) (w r)"
    # = (B, C, T, H*q, W*r) via transpose then reshape
    # Target order: (B, C, T, H, q, W, r) → reshape to (B, C, T, H*q, W*r)
    x = x.transpose(0, 1, 4, 5, 3, 6, 2)  # (B, C, T, H, q, W, r)
    x = x.reshape(B, C, T, H * p, W * p)
    return x


# ─────────────────────────────────────────────────────────────────────────────
# Count CausalConv3d in Decoder3d for cache sizing
# ─────────────────────────────────────────────────────────────────────────────

def _count_decoder_convs(dec: Decoder3d) -> int:
    """Count CausalConv3d instances in the decoder (for feat_map size)."""
    count = 0
    count += 1  # dec.conv1

    # Middle: 2 ResidualBlocks × 2 convs each (shortcut only if dims differ, but same dims here)
    for mod in [dec.middle[0], dec.middle[2]]:
        count += 2  # conv1, conv2
        if mod.shortcut is not None:
            count += 1

    # Upsamples
    for up_block in dec.upsamples:
        for res_block in up_block.upsamples:
            count += 2  # conv1, conv2
            if res_block.shortcut is not None:
                count += 1
        if up_block.resample_layer is not None:
            if up_block.resample_layer.mode == "upsample3d":
                count += 1  # time_conv

    count += 1  # head_conv
    return count


# ─────────────────────────────────────────────────────────────────────────────
# WanVAE_
# ─────────────────────────────────────────────────────────────────────────────

class WanVAE_(nn.Module):
    """Wan 2.2 VAE (decode path only)."""

    def __init__(
        self,
        z_dim: int = 48,
        dec_dim: int = 256,
        dim_mult=(1, 2, 4, 4),
        num_res_blocks: int = 2,
        temperal_upsample=(True, True, False),
    ):
        super().__init__()
        self.z_dim = z_dim
        self.conv2 = CausalConv3d(z_dim, z_dim, 1)
        self.decoder = Decoder3d(
            dim=dec_dim, z_dim=z_dim,
            dim_mult=list(dim_mult), num_res_blocks=num_res_blocks,
            temperal_upsample=list(temperal_upsample),
        )

    def decode(self, z: mx.array, scale) -> mx.array:
        """Decode z → video.

        z: (B, z_dim, T, H, W)
        scale: [mean (z_dim,), inv_std (z_dim,)]
        """
        mean_v, scale_v = scale
        mean_v = mean_v.reshape(1, self.z_dim, 1, 1, 1)
        scale_v = scale_v.reshape(1, self.z_dim, 1, 1, 1)

        # Denormalize: z = z / scale + mean
        z = z / scale_v + mean_v

        # Bottleneck (1×1×1 — no causal padding)
        x = self.conv2(z)

        # Streaming decode
        num_convs = _count_decoder_convs(self.decoder)
        feat_map = [None] * num_convs
        T = x.shape[2]

        out = None
        for i in range(T):
            feat_idx = [0]
            chunk = x[:, :, i:i + 1, :, :]
            if i == 0:
                out_i = self.decoder(chunk, feat_map, feat_idx, first_chunk=True)
                out = out_i
            else:
                out_i = self.decoder(chunk, feat_map, feat_idx, first_chunk=False)
                out = mx.concatenate([out, out_i], axis=2)

        return unpatchify(out, patch_size=2)


# ─────────────────────────────────────────────────────────────────────────────
# Weight loading
# ─────────────────────────────────────────────────────────────────────────────

def _build_weight_remap() -> dict[str, str]:
    """Build mapping: safetensors key → model attribute path.

    The safetensors keys use PT's nn.Sequential numbering for residual blocks:
        residual.0.gamma  → norm1.gamma
        residual.2.*      → conv1.*
        residual.3.gamma  → norm2.gamma
        residual.6.*      → conv2.*

    And for Resample:
        resample.1.*      → resample_conv.*
        time_conv.*       → time_conv.*  (unchanged)

    And for AttentionBlock:
        norm.*            → norm.*  (unchanged)
        to_qkv.*          → to_qkv.*  (unchanged)
        proj.*            → proj.*  (unchanged)

    And for Up_ResidualBlock:
        upsamples.N.*     → upsamples.N.*  (when N is a ResidualBlock idx)
        upsamples.K.*     → resample_layer.*  (when K = mult = last entry = Resample)

    We need to rename:
      - residual.0.gamma → norm1.gamma
      - residual.2.*     → conv1.*
      - residual.3.gamma → norm2.gamma
      - residual.6.*     → conv2.*
      - upsamples.{mult}.resample.1.* → resample_layer.resample_conv.*
      - upsamples.{mult}.time_conv.*  → resample_layer.time_conv.*
      - decoder.head.0.gamma → decoder.head_norm.gamma
      - decoder.head.2.*    → decoder.head_conv.*

    mult = num_res_blocks + 1 = 3, so upsamples.3 is the Resample layer.
    """
    remap = {}
    # We'll apply these as suffix substitutions
    # Key: pattern to match (suffix after the last residual block)
    # Value: replacement suffix
    return remap  # handled inline in _apply_remap


def _apply_key_remap(key: str, mult: int = 3) -> str:
    """Remap a safetensors key to our model's attribute path.

    mult = num_res_blocks + 1 = 3 (so resample is at index {mult}).
    """
    # Skip encoder and conv1 (encode-side)
    if key.startswith("encoder.") or key.startswith("conv1."):
        return None

    # conv2 → conv2
    # decoder.* → decoder.*

    # ResidualBlock residual.N. remapping
    key = key.replace(".residual.0.gamma", ".norm1.gamma")
    key = key.replace(".residual.2.weight", ".conv1.weight")
    key = key.replace(".residual.2.bias", ".conv1.bias")
    key = key.replace(".residual.3.gamma", ".norm2.gamma")
    key = key.replace(".residual.6.weight", ".conv2.weight")
    key = key.replace(".residual.6.bias", ".conv2.bias")

    # Decoder head remapping
    key = key.replace("decoder.head.0.gamma", "decoder.head_norm.gamma")
    key = key.replace("decoder.head.2.weight", "decoder.head_conv.weight")
    key = key.replace("decoder.head.2.bias", "decoder.head_conv.bias")

    # AttentionBlock: middle.1 norm/to_qkv/proj
    # norm.gamma stays as-is; to_qkv, proj need sub-attribute rename
    # to_qkv.weight → to_qkv.weight (but our _Conv2dParams stores as .weight not .conv.weight)
    # Already correct since _Conv2dParams has .weight and .bias

    # Up_ResidualBlock Resample: upsamples.{mult} → resample_layer
    # The resample block is at index `mult` in the upsamples list
    for i in range(4):  # 4 Up_ResidualBlock levels
        pfx = f"decoder.upsamples.{i}.upsamples.{mult}."
        if key.startswith(pfx):
            rest = key[len(pfx):]
            # resample.1.* → resample_conv.*
            rest = rest.replace("resample.1.weight", "resample_conv.weight")
            rest = rest.replace("resample.1.bias", "resample_conv.bias")
            key = f"decoder.upsamples.{i}.resample_layer.{rest}"
            break

    return key


def _load_weights_into(model: WanVAE_, path: str):
    """Load safetensors weights into model, permuting conv layouts."""
    raw = mx.load(path)

    for st_key, val in raw.items():
        # Map key
        model_key = _apply_key_remap(st_key)
        if model_key is None:
            continue  # skip encoder / conv1

        # Permute conv weights from PT → MLX layout
        ndim = len(val.shape)
        if ndim == 5:
            # Conv3d: PT (O, I, kT, kH, kW) → MLX (O, kT, kH, kW, I)
            val = mx.transpose(val, (0, 2, 3, 4, 1))
        elif ndim == 4:
            # Conv2d: PT (O, I, kH, kW) → MLX (O, kH, kW, I)
            val = mx.transpose(val, (0, 2, 3, 1))

        # Navigate to the target attribute and assign
        _set_nested_attr(model, model_key, val)


def _set_nested_attr(obj, key: str, val: mx.array):
    """Set a nested attribute via dot-separated key, supporting list indices."""
    parts = key.split(".")
    for part in parts[:-1]:
        if part.isdigit():
            obj = obj[int(part)]
        else:
            obj = getattr(obj, part)
    last = parts[-1]
    if last.isdigit():
        obj[int(last)] = val
    else:
        setattr(obj, last, val)


# ─────────────────────────────────────────────────────────────────────────────
# VideoVAE — public interface
# ─────────────────────────────────────────────────────────────────────────────

class VideoVAE:
    """MLX VideoVAE — loads weights and decodes latents.

    Usage:
        vae = VideoVAE('ckpts/mlx/video_vae.mlx.safetensors')
        out = vae.decode(z)   # z: (B, 48, T, H, W)

    temperal_upsample derives from temperal_downsample[::-1].
    With temperal_downsample=[False,True,True] → temperal_upsample=[True,True,False].
    """

    def __init__(self, weights_path: str,
                 z_dim: int = 48, dec_dim: int = 256,
                 dim_mult=(1, 2, 4, 4),
                 temperal_downsample=(False, True, True)):
        self.z_dim = z_dim
        # Reverse temperal_downsample to get upsample order (matches WanVAE_)
        temperal_upsample = list(reversed(temperal_downsample))

        self.model = WanVAE_(
            z_dim=z_dim, dec_dim=dec_dim,
            dim_mult=dim_mult, temperal_upsample=temperal_upsample,
        )

        mean_arr = mx.array(LATENT_MEAN, dtype=mx.float32)
        std_arr = mx.array(LATENT_STD, dtype=mx.float32)
        self.scale = [mean_arr, 1.0 / std_arr]

        _load_weights_into(self.model, weights_path)
        mx.eval(self.model.parameters())

    def decode(self, z: mx.array) -> mx.array:
        """Decode latent → video frames, clamped to [-1, 1]."""
        out = self.model.decode(z, self.scale)
        return mx.clip(out, -1.0, 1.0)

    def wrapped_decode(self, zs: mx.array) -> mx.array:
        return self.decode(zs)


# ─────────────────────────────────────────────────────────────────────────────
# Wan2_2_VAE — compatibility alias
# ─────────────────────────────────────────────────────────────────────────────

class Wan2_2_VAE(nn.Module):
    """Wan2_2_VAE compatibility wrapper — delegates to VideoVAE."""

    def __init__(self, z_dim: int = 48, c_dim: int = 160,
                 dim_mult=(1, 2, 4, 4), temperal_downsample=(False, True, True)):
        super().__init__()
        # Store for reference; actual model built at weight-load time
        self._z_dim = z_dim
        self._dim_mult = dim_mult
        self._temperal_upsample = list(reversed(temperal_downsample))
        self._vae: Optional[VideoVAE] = None

    def load_weights(self, path: str):
        self._vae = VideoVAE(
            path, z_dim=self._z_dim, dim_mult=self._dim_mult,
            temperal_upsample=self._temperal_upsample)

    def wrapped_decode(self, zs: mx.array) -> mx.array:
        assert self._vae is not None, "Call load_weights() first"
        return self._vae.decode(zs)

    def wrapped_encode(self, video: mx.array) -> mx.array:
        raise NotImplementedError("Encoder not implemented in MLX port")
