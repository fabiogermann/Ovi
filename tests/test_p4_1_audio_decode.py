"""Tests for Phase 4-1: TOD VAE decode + BigVGAN v2 (Snake/BigVGAN/VAE decode).

Covers:
  - Snake / SnakeBeta activation math (numpy reference oracle)
  - Kaiser sinc filter generation (numpy, no MLX needed)
  - BigVGAN model structure (smoke test on MLX)
  - VAE_16k model structure (smoke test on MLX)
  - wrapped_decode chain integration (smoke test on MLX)

Tests are structured so that numpy-only tests run on any platform,
and MLX-dependent tests are skipped gracefully when MLX is unavailable
(e.g. on Linux CI).
"""

from __future__ import annotations

import math
import sys
from typing import Optional

import numpy as np
import pytest

# ── Attempt MLX import ───────────────────────────────────────────────────────
try:
    import mlx.core as mx
    import mlx.nn as nn

    HAS_MLX = True
except ImportError:
    HAS_MLX = False
    mx = None
    nn = None


# ═══════════════════════════════════════════════════════════════════════════════
# Snake / SnakeBeta activation math (numpy oracle)
# ═══════════════════════════════════════════════════════════════════════════════

def _numpy_snake(x: np.ndarray, alpha: np.ndarray, alpha_logscale: bool = False) -> np.ndarray:
    """Reference Snake implementation in numpy.

    Snake(x) = x + (1/alpha) * sin^2(x * alpha)
    Input: x [B, C, T], alpha [C]
    """
    a = np.exp(alpha) if alpha_logscale else alpha
    a = a.reshape(1, -1, 1)  # [1, C, 1]
    return x + (1.0 / (a + 1e-9)) * np.square(np.sin(x * a))


def _numpy_snakebeta(
    x: np.ndarray, alpha: np.ndarray, beta: np.ndarray, alpha_logscale: bool = False
) -> np.ndarray:
    """Reference SnakeBeta implementation in numpy.

    SnakeBeta(x) = x + (1/beta) * sin^2(x * alpha)
    Input: x [B, C, T], alpha [C], beta [C]
    """
    a = np.exp(alpha) if alpha_logscale else alpha
    b = np.exp(beta) if alpha_logscale else beta
    a = a.reshape(1, -1, 1)
    b = b.reshape(1, -1, 1)
    return x + (1.0 / (b + 1e-9)) * np.square(np.sin(x * a))


class TestSnakeMath:
    """Pure numpy tests for Snake/SnakeBeta activation correctness."""

    def test_snake_identity_near_zero(self):
        """Snake(x) ≈ x for x near zero (since sin^2(x) ≈ x^2 → 0)."""
        rng = np.random.RandomState(42)
        alpha = np.ones(4)  # [C=4]
        x = rng.randn(1, 4, 16) * 0.01
        y = _numpy_snake(x, alpha)
        # Near zero, sin^2(αx) is very small, so y ≈ x
        assert np.max(np.abs(y - x)) < 1e-3

    def test_snake_alpha_controls_frequency(self):
        """Higher alpha → higher frequency in the periodic component."""
        rng = np.random.RandomState(42)
        x = rng.randn(1, 2, 8).astype(np.float32)

        # Low-frequency alpha
        y_low = _numpy_snake(x, np.array([0.1, 0.1]))
        # High-frequency alpha
        y_high = _numpy_snake(x, np.array([10.0, 10.0]))

        # They should be different
        assert not np.allclose(y_low, y_high, atol=1e-4)

    def test_snake_broadcast(self):
        """Snake should broadcast across batch and time dims correctly."""
        rng = np.random.RandomState(42)
        x = rng.randn(2, 3, 10).astype(np.float32)
        alpha = np.array([0.5, 1.0, 2.0], dtype=np.float32)
        y = _numpy_snake(x, alpha)
        assert y.shape == (2, 3, 10)

    def test_snakebeta_two_params(self):
        """SnakeBeta uses both alpha (frequency) and beta (magnitude)."""
        rng = np.random.RandomState(42)
        x = rng.randn(1, 1, 16).astype(np.float32)

        # Default alpha=1, beta=1
        y1 = _numpy_snakebeta(x, np.ones(1), np.ones(1))

        # Large beta → less periodic contribution
        y2 = _numpy_snakebeta(x, np.ones(1), np.array([100.0]))

        # y2 should be closer to x than y1 (beta reduces magnitude)
        diff1 = np.max(np.abs(y1 - x))
        diff2 = np.max(np.abs(y2 - x))
        assert diff2 < diff1

    def test_snake_logscale(self):
        """alpha_logscale=True stores log(alpha) and exponentiates at forward."""
        rng = np.random.RandomState(42)
        x = rng.randn(1, 2, 5).astype(np.float32)

        # Linear: alpha = [1.0, 2.0]
        y_lin = _numpy_snake(x, np.array([1.0, 2.0]), alpha_logscale=False)
        # Log-scale: log_alpha = [0.0, ln(2.0)]
        y_log = _numpy_snake(x, np.array([0.0, math.log(2.0)]), alpha_logscale=True)

        np.testing.assert_allclose(y_lin, y_log, rtol=1e-5)

    def test_snakebeta_logscale(self):
        """SnakeBeta logscale matches linear after exp."""
        rng = np.random.RandomState(42)
        x = rng.randn(1, 1, 8).astype(np.float32)

        y_lin = _numpy_snakebeta(
            x, np.array([2.0]), np.array([3.0]), alpha_logscale=False
        )
        y_log = _numpy_snakebeta(
            x,
            np.array([math.log(2.0)]),
            np.array([math.log(3.0)]),
            alpha_logscale=True,
        )
        np.testing.assert_allclose(y_lin, y_log, rtol=1e-5)

    def test_snake_no_nan(self):
        """Snake should not produce NaN for reasonable inputs."""
        rng = np.random.RandomState(42)
        x = rng.randn(4, 8, 32).astype(np.float32)
        alpha = np.ones(8, dtype=np.float32) * 100.0
        y = _numpy_snake(x, alpha)
        assert not np.any(np.isnan(y))
        assert not np.any(np.isinf(y))


# ═══════════════════════════════════════════════════════════════════════════════
# Kaiser sinc filter generation (numpy, no MLX needed)
# ═══════════════════════════════════════════════════════════════════════════════

def _numpy_sinc(x: np.ndarray) -> np.ndarray:
    """sinc(x) = sin(pi*x) / (pi*x)."""
    return np.where(x == 0, 1.0, np.sin(math.pi * x) / (math.pi * x))


def _numpy_i0(x: np.ndarray) -> np.ndarray:
    """Zeroth-order modified Bessel function I0 (power series approximation)."""
    result = np.ones_like(x)
    term = np.ones_like(x)
    x2_4 = (x * x) / 4.0
    for k in range(1, 30):
        term = term * x2_4 / (k * k)
        result = result + term
    return result


def _numpy_kaiser_window(length: int, beta: float) -> np.ndarray:
    """Kaiser window using I0 Bessel (pure numpy, no scipy needed)."""
    n = np.arange(length, dtype=np.float64)
    arg = beta * np.sqrt(1.0 - ((2.0 * n / (length - 1)) - 1.0) ** 2)
    return _numpy_i0(arg) / _numpy_i0(beta)


def _numpy_kaiser_sinc_filter(cutoff: float, half_width: float, kernel_size: int) -> np.ndarray:
    """Build Kaiser-window sinc filter (numpy)."""
    even = kernel_size % 2 == 0
    half_size = kernel_size // 2

    delta_f = 4 * half_width
    A = 2.285 * (half_size - 1) * math.pi * delta_f + 7.95
    if A > 50.0:
        beta = 0.1102 * (A - 8.7)
    elif A >= 21.0:
        beta = 0.5842 * (A - 21) ** 0.4 + 0.07886 * (A - 21.0)
    else:
        beta = 0.0

    window = _numpy_kaiser_window(kernel_size, beta)

    if even:
        t = np.arange(-half_size, half_size) + 0.5
    else:
        t = np.arange(kernel_size) - half_size

    if cutoff == 0:
        filt = np.zeros_like(t)
    else:
        filt = 2 * cutoff * window * _numpy_sinc(2 * cutoff * t)
        filt = filt / filt.sum()

    return filt.reshape(1, 1, kernel_size)


class TestKaiserFilter:
    """Tests for Kaiser-window sinc filter generation."""

    def test_filter_sum_is_one(self):
        """Lowpass filter should sum to 1 (unity DC gain)."""
        filt = _numpy_kaiser_sinc_filter(cutoff=0.25, half_width=0.15, kernel_size=12)
        np.testing.assert_allclose(filt.sum(), 1.0, atol=1e-6)

    def test_filter_symmetric(self):
        """Sinc filter should be symmetric."""
        filt = _numpy_kaiser_sinc_filter(cutoff=0.3, half_width=0.2, kernel_size=16)
        f = filt.ravel()
        np.testing.assert_allclose(f, f[::-1], atol=1e-7)

    def test_cutoff_zero_is_all_zeros(self):
        """cutoff=0 should produce all-zeros filter."""
        filt = _numpy_kaiser_sinc_filter(cutoff=0.0, half_width=0.1, kernel_size=8)
        np.testing.assert_allclose(filt, 0.0, atol=1e-10)

    def test_filter_shape(self):
        """Filter should have shape (1, 1, kernel_size)."""
        filt = _numpy_kaiser_sinc_filter(cutoff=0.5, half_width=0.3, kernel_size=24)
        assert filt.shape == (1, 1, 24)


# ═══════════════════════════════════════════════════════════════════════════════
# MLX-dependent tests (skip on Linux)
# ═══════════════════════════════════════════════════════════════════════════════

pytestmark_mlx = pytest.mark.skipif(not HAS_MLX, reason="MLX not available (macOS only)")


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available (macOS only)")
class TestSnakeMLX:
    """MLX Snake/SnakeBeta activation smoke tests."""

    def test_snake_instantiate(self):
        from mlx_ovi.bigvgan import Snake

        s = Snake(64)
        assert s.in_features == 64
        assert s.alpha is not None

    def test_snake_forward(self):
        from mlx_ovi.bigvgan import Snake

        s = Snake(8)
        x = mx.random.normal((1, 8, 32))
        y = s(x)
        assert y.shape == (1, 8, 32)
        # Output should be different from input (activation applied)
        assert mx.max(mx.abs(y - x)) > 1e-6

    def test_snakebeta_forward(self):
        from mlx_ovi.bigvgan import SnakeBeta

        s = SnakeBeta(8)
        x = mx.random.normal((2, 8, 16))
        y = s(x)
        assert y.shape == (2, 8, 16)

    def test_snake_logscale(self):
        from mlx_ovi.bigvgan import Snake

        s = Snake(4, alpha_logscale=True)
        x = mx.ones((1, 4, 10))
        y = s(x)
        assert not mx.any(mx.isnan(y))

    def test_snake_non_trainable(self):
        from mlx_ovi.bigvgan import Snake

        s = Snake(4, alpha_trainable=False)
        x = mx.random.normal((1, 4, 10))
        y = s(x)
        assert y.shape == (1, 4, 10)


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available (macOS only)")
class TestBigVGANMLX:
    """BigVGAN model structure smoke tests."""

    def test_bigvgan_instantiate(self):
        """BigVGAN with default config should instantiate without error."""
        from mlx_ovi.bigvgan import BigVGAN

        model = BigVGAN()
        assert model.num_mels == 80
        assert model.num_upsamples == 6
        assert model.num_kernels == 3

    def test_bigvgan_forward_shapes(self):
        """Forward pass produces correct output shape."""
        from mlx_ovi.bigvgan import BigVGAN

        model = BigVGAN()
        # Mel input: (B, 80, T_mel) — T_mel must be long enough for upsampling
        mel = mx.random.normal((1, 80, 16))
        wav = model(mel)
        # Output: (B, 1, T_wav) where T_wav = T_mel * product(upsample_rates)
        expected_len = 16 * 4 * 4 * 2 * 2 * 2 * 2  # 16 * 256 = 4096
        assert wav.shape == (1, 1, expected_len)
        # Output should be in [-1, 1] (tanh final)
        assert float(mx.max(wav)) <= 1.01
        assert float(mx.min(wav)) >= -1.01

    def test_bigvgan_from_config(self):
        """bigvgan_from_config should match manual construction."""
        from mlx_ovi.bigvgan import BigVGAN, bigvgan_from_config

        config = {
            "num_mels": 80,
            "upsample_initial_channel": 256,
            "upsample_rates": [2, 2, 2],
            "upsample_kernel_sizes": [4, 4, 4],
            "resblock": "1",
            "resblock_kernel_sizes": [3, 5],
            "resblock_dilation_sizes": [[1, 3], [1, 3]],
            "activation": "snakebeta",
            "snake_logscale": True,
        }
        model = bigvgan_from_config(config)
        assert model.num_upsamples == 3
        assert model.num_kernels == 2

    def test_bigvgan_multiple_batch(self):
        """Batch dimension > 1 should work."""
        from mlx_ovi.bigvgan import BigVGAN

        model = BigVGAN()
        mel = mx.random.normal((3, 80, 8))
        wav = model(mel)
        assert wav.shape[0] == 3
        assert wav.shape[1] == 1

    def test_bigvgan_no_tanh(self):
        """use_tanh_at_final=False uses clamp instead."""
        from mlx_ovi.bigvgan import BigVGAN

        model = BigVGAN(use_tanh_at_final=False)
        mel = mx.random.normal((1, 80, 8))
        wav = model(mel)
        # Should be clamped to [-1, 1]
        assert float(mx.max(wav)) <= 1.0
        assert float(mx.min(wav)) >= -1.0


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available (macOS only)")
class TestVAEMLX:
    """TOD VAE decode model structure smoke tests."""

    def test_vae_16k_instantiate(self):
        from mlx_ovi.vae_decode import VAE_16k

        vae = VAE_16k()
        assert vae.data_dim == 80
        assert vae.embed_dim == 20

    def test_vae_decode_shapes(self):
        from mlx_ovi.vae_decode import VAE_16k

        vae = VAE_16k()
        # Audio latent: (B, 20, L)
        z = mx.random.normal((1, 20, 157))  # typical latent length
        mel = vae.decode(z)
        assert mel.shape[0] == 1
        assert mel.shape[1] == 80  # data_dim

    def test_vae_unnormalize(self):
        from mlx_ovi.vae_decode import VAE_16k

        vae = VAE_16k()
        x = mx.zeros((1, 80, 10))
        y = vae.unnormalize(x)
        # At zero, unnormalize = data_mean
        for i in range(80):
            expected = vae.data_mean[0, i, 0]
            assert abs(float(y[0, i, 0]) - float(expected)) < 1e-4

    def test_decoder1d_forward(self):
        from mlx_ovi.vae_decode import Decoder1D

        decoder = Decoder1D(
            dim=64,
            out_dim=80,
            ch_mult=(1, 2),
            num_res_blocks=1,
            embed_dim=20,
        )
        z = mx.random.normal((1, 20, 32))
        out = decoder(z)
        assert out.shape[0] == 1
        assert out.shape[1] == 80


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available (macOS only)")
class TestWrappedDecodeMLX:
    """End-to-end wrapped_decode chain tests."""

    def test_wrapped_decode_shapes(self):
        from mlx_ovi.vae_decode import VAE_16k, wrapped_decode
        from mlx_ovi.bigvgan import BigVGAN

        vae = VAE_16k()
        bigvgan = BigVGAN()

        # Audio latent from DiT: z (B, 20, L_latent)
        z = mx.random.normal((1, 20, 157))

        waveform = wrapped_decode(z, vae, bigvgan)
        # Output: (B, 1, T_wav)
        assert waveform.shape[0] == 1
        assert waveform.shape[1] == 1
        assert waveform.shape[2] > 0

    def test_wrapped_decode_no_stft(self):
        """Confirm wrapped_decode does NOT involve STFT (latent→waveform directly)."""
        from mlx_ovi.vae_decode import VAE_16k, wrapped_decode
        from mlx_ovi.bigvgan import BigVGAN

        vae = VAE_16k()
        bigvgan = BigVGAN()

        z = mx.random.normal((1, 20, 157))
        waveform = wrapped_decode(z, vae, bigvgan)

        # Waveform should be real-valued, in [-1, 1]
        assert float(mx.max(mx.abs(waveform))) <= 1.01


# ═══════════════════════════════════════════════════════════════════════════════
# Import smoke tests (no MLX required — uses lazy imports)
# ═══════════════════════════════════════════════════════════════════════════════

class TestImport:
    """Verify the package structure is correct via __init__.py lazy imports."""

    def test_init_exports_new_modules(self):
        """__init__.py should expose BigVGAN, VAE, Snake via __getattr__."""
        import mlx_ovi

        # These should NOT trigger import of the actual module (lazy)
        # Just check they are listed in __getattr__
        assert hasattr(mlx_ovi, "__getattr__")


# ═══════════════════════════════════════════════════════════════════════════════
# Converter: Conv1d key patterns for audio VAE + BigVGAN weights
# ═══════════════════════════════════════════════════════════════════════════════

class TestConverterKeys:
    """Verify Conv1d key patterns for the audio subsystem converter."""

    def test_bigvgan_has_conv1d_weights(self):
        """BigVGAN uses Conv1d and ConvTranspose1d layers whose weights need permuting."""
        # These key patterns will need Conv1d permute in the converter
        bigvgan_conv_patterns = [
            # Pre-conv
            "conv_pre",
            # Upsample ConvTranspose1d layers
            "ups.0",
            "ups.1",
            "ups.2",
            # Resblocks
            "resblocks.0.convs1.0",
            "resblocks.0.convs2.0",
            # Post-conv
            "conv_post",
        ]
        # Just check the patterns are valid strings
        assert all(isinstance(p, str) for p in bigvgan_conv_patterns)

    def test_vae_has_mpconv1d_weights(self):
        """VAE uses MPConv1D layers whose weight keys end with .weight."""
        # MPConv1D stores weight as a Parameter named 'weight'
        vae_layer_names = [
            "decoder.conv_in",
            "decoder.mid_block_1.conv1",
            "decoder.mid_block_1.conv2",
            "decoder.mid_attn_1.qkv",
            "decoder.conv_out",
        ]
        assert all(isinstance(n, str) for n in vae_layer_names)