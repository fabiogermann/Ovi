"""BigVGAN vocoder in MLX — Conv1d stack + Snake/SnakeBeta activations.

Port of NVIDIA BigVGAN (models.py) with use_cuda_kernel=False path.
Implements: Snake, SnakeBeta, kaiser_sinc_filter, Upsample1d, Downsample1d,
Activation1d (anti-aliased), AMPBlock1, BigVGAN.

Conv1d weight layout: MLX expects (O, K, I); PT stores (O, I, K).
The converter (tools/convert_ovi_to_mlx.py) handles the permute.

Config reference: bigvgan_vocoder.yml
  num_mels=80, upsample_initial_channel=1536
  upsample_rates=[4,4,2,2,2,2], upsample_kernel_sizes=[8,8,4,4,4,4]
  resblock=1, resblock_kernel_sizes=[3,7,11]
  resblock_dilation_sizes=[[1,3,5],[1,3,5],[1,3,5]]
  activation=snakebeta, snake_logscale=true
"""

from __future__ import annotations

import math
from typing import Optional

import mlx.core as mx
import mlx.nn as nn


# ═══════════════════════════════════════════════════════════════════════════════
# Snake / SnakeBeta activations (elementwise)
# ═══════════════════════════════════════════════════════════════════════════════

class Snake(nn.Module):
    """Sine-based periodic activation: Snake(x) = x + (1/alpha) * sin^2(x * alpha).

    Input:  (B, C, T)
    Output: (B, C, T), same shape.

    alpha is a per-channel trainable parameter. When alpha_logscale=True,
    alpha is stored in log-space and exp()'d at forward time.
    """

    def __init__(
        self,
        in_features: int,
        alpha: float = 1.0,
        alpha_trainable: bool = True,
        alpha_logscale: bool = False,
    ):
        super().__init__()
        self.in_features = in_features
        self.alpha_logscale = alpha_logscale

        if alpha_logscale:
            init_val = mx.zeros((in_features,)) * alpha
        else:
            init_val = mx.ones((in_features,)) * alpha

        self.alpha = mx.array(init_val) if alpha_trainable else None
        self._alpha_value = init_val if not alpha_trainable else None
        self.no_div_by_zero = 1e-9

    def _get_alpha(self):
        if self.alpha is not None:
            a = self.alpha
        else:
            a = self._alpha_value
        if self.alpha_logscale:
            a = mx.exp(a)
        # Reshape to [1, C, 1] for broadcasting over [B, C, T]
        return a.reshape(1, -1, 1)

    def __call__(self, x: mx.array) -> mx.array:
        alpha = self._get_alpha()
        # Snake: x + (1/alpha) * sin^2(x * alpha)
        return x + (1.0 / (alpha + self.no_div_by_zero)) * mx.square(mx.sin(x * alpha))


class SnakeBeta(nn.Module):
    """Modified Snake with separate frequency (alpha) and magnitude (beta) params.

    SnakeBeta(x) = x + (1/beta) * sin^2(x * alpha).

    Input:  (B, C, T)
    Output: (B, C, T), same shape.
    """

    def __init__(
        self,
        in_features: int,
        alpha: float = 1.0,
        alpha_trainable: bool = True,
        alpha_logscale: bool = False,
    ):
        super().__init__()
        self.in_features = in_features
        self.alpha_logscale = alpha_logscale

        if alpha_logscale:
            init_val = mx.zeros((in_features,)) * alpha
        else:
            init_val = mx.ones((in_features,)) * alpha

        self.alpha = mx.array(init_val) if alpha_trainable else None
        self.beta = mx.array(init_val) if alpha_trainable else None
        self._alpha_value = init_val if not alpha_trainable else None
        self._beta_value = init_val if not alpha_trainable else None
        self.no_div_by_zero = 1e-9

    def _get_params(self):
        if self.alpha is not None:
            a, b = self.alpha, self.beta
        else:
            a, b = self._alpha_value, self._beta_value
        if self.alpha_logscale:
            a = mx.exp(a)
            b = mx.exp(b)
        return a.reshape(1, -1, 1), b.reshape(1, -1, 1)

    def __call__(self, x: mx.array) -> mx.array:
        alpha, beta = self._get_params()
        return x + (1.0 / (beta + self.no_div_by_zero)) * mx.square(mx.sin(x * alpha))


# ═══════════════════════════════════════════════════════════════════════════════
# Kaiser-window sinc filter (for anti-aliasing up/downsample)
# ═══════════════════════════════════════════════════════════════════════════════

def _sinc(x: mx.array) -> mx.array:
    """sinc(x) = sin(pi*x) / (pi*x), with x=0 → 1."""
    # Use where to avoid division by zero at x=0
    pi_x = math.pi * x
    return mx.where(x == 0, mx.ones_like(x), mx.sin(pi_x) / pi_x)


def kaiser_sinc_filter1d(
    cutoff: float,
    half_width: float,
    kernel_size: int,
) -> mx.array:
    """Build a 1D Kaiser-window sinc lowpass filter.

    Returns filter of shape (1, 1, kernel_size).

    Args:
        cutoff: Normalised cutoff frequency (e.g. 0.5 / ratio).
        half_width: Transition band half-width.
        kernel_size: Filter length (even preferred for StyleGAN3-style setup).
    """
    even = kernel_size % 2 == 0
    half_size = kernel_size // 2

    # Kaiser window beta from delta_f
    delta_f = 4 * half_width
    A = 2.285 * (half_size - 1) * math.pi * delta_f + 7.95
    if A > 50.0:
        beta = 0.1102 * (A - 8.7)
    elif A >= 21.0:
        beta = 0.5842 * (A - 21) ** 0.4 + 0.07886 * (A - 21.0)
    else:
        beta = 0.0

    # Build Kaiser window using I0 Bessel approximation
    # (mlx doesn't have kaiser_window; compute manually)
    window = _kaiser_window(kernel_size, beta)

    # Time indices
    if even:
        time = mx.arange(-half_size, half_size) + 0.5
    else:
        time = mx.arange(kernel_size) - half_size

    time = mx.array(time, dtype=mx.float32)

    if cutoff == 0:
        filter_ = mx.zeros_like(time)
    else:
        filter_ = 2 * cutoff * window * _sinc(2 * cutoff * time)
        # Normalize filter to have sum = 1
        filter_ = filter_ / filter_.sum()

    return filter_.reshape(1, 1, kernel_size)


def _kaiser_window(length: int, beta: float) -> mx.array:
    """Kaiser window using the zeroth-order modified Bessel function I0."""
    n = mx.arange(length, dtype=mx.float32)
    arg = beta * mx.sqrt(1.0 - ((2.0 * n / (length - 1)) - 1.0) ** 2)
    return _i0(arg) / _i0(mx.array(beta))


def _i0(x: mx.array) -> mx.array:
    """Zeroth-order modified Bessel function I0 (power series approximation)."""
    # I0(x) = sum_{k=0}^{∞} (x^2/4)^k / (k!)^2
    # Use enough terms for good accuracy with typical beta values (< 10)
    result = mx.ones_like(x)
    term = mx.ones_like(x)
    x2_4 = (x * x) / 4.0
    for k in range(1, 30):
        term = term * x2_4 / (k * k)
        result = result + term
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# Anti-aliasing upsample / downsample (1D)
# ═══════════════════════════════════════════════════════════════════════════════

class UpSample1d(nn.Module):
    """Kaiser-windowed transposed-conv upsample (anti-aliased)."""

    def __init__(self, ratio: int = 2, kernel_size: Optional[int] = None):
        super().__init__()
        self.ratio = ratio
        self.kernel_size = (
            int(6 * ratio // 2) * 2 if kernel_size is None else kernel_size
        )
        self.stride = ratio
        self.pad = self.kernel_size // ratio - 1
        self.pad_left = self.pad * self.stride + (self.kernel_size - self.stride) // 2
        self.pad_right = (
            self.pad * self.stride + (self.kernel_size - self.stride + 1) // 2
        )

        filt = kaiser_sinc_filter1d(
            cutoff=0.5 / ratio,
            half_width=0.6 / ratio,
            kernel_size=self.kernel_size,
        )
        self.filter = filt  # shape: (1, 1, kernel_size)

    def __call__(self, x: mx.array) -> mx.array:
        # x: [B, C, T]
        B, C, T = x.shape

        # Pad with replication
        x = mx.pad(x, [(0, 0), (0, 0), (self.pad, self.pad)], mode="edge")

        # Expand filter to [C, 1, kernel_size] for grouped conv_transpose1d
        # mx.conv_transpose1d weight layout: (C_out, K, C_in/groups)
        # For groups=C: f needs to be (C, K, 1); self.filter is (1,1,K) → tile → (C,1,K) → (C,K,1).
        f = mx.tile(self.filter, (C, 1, 1))  # (C, 1, kernel_size)
        f = mx.transpose(f, (0, 2, 1))       # (C, kernel_size, 1)

        # MLX conv_transpose1d expects BLC input; transpose BCT→BLC and back.
        x = mx.transpose(x, (0, 2, 1))  # BCT → BLC
        x = self.ratio * mx.conv_transpose1d(
            x, f, stride=self.stride, padding=0, groups=C
        )
        x = mx.transpose(x, (0, 2, 1))  # BLC → BCT
        # Trim edges
        x = x[..., self.pad_left : -self.pad_right]
        return x


class DownSample1d(nn.Module):
    """Kaiser-windowed lowpass-filter downsample (anti-aliased)."""

    def __init__(self, ratio: int = 2, kernel_size: Optional[int] = None):
        super().__init__()
        self.ratio = ratio
        self.kernel_size = (
            int(6 * ratio // 2) * 2 if kernel_size is None else kernel_size
        )
        self.lowpass = LowPassFilter1d(
            cutoff=0.5 / ratio,
            half_width=0.6 / ratio,
            stride=ratio,
            kernel_size=self.kernel_size,
        )

    def __call__(self, x: mx.array) -> mx.array:
        return self.lowpass(x)


class LowPassFilter1d(nn.Module):
    """FIR lowpass filter applied via grouped Conv1d."""

    def __init__(
        self,
        cutoff: float = 0.5,
        half_width: float = 0.6,
        stride: int = 1,
        padding: bool = True,
        padding_mode: str = "replicate",
        kernel_size: int = 12,
    ):
        super().__init__()
        if cutoff < 0:
            raise ValueError("Minimum cutoff must be larger than zero.")
        if cutoff > 0.5:
            raise ValueError("A cutoff above 0.5 does not make sense.")
        self.kernel_size = kernel_size
        self.even = kernel_size % 2 == 0
        self.pad_left = kernel_size // 2 - int(self.even)
        self.pad_right = kernel_size // 2
        self.stride = stride
        self.padding = padding
        self.padding_mode = padding_mode

        filt = kaiser_sinc_filter1d(cutoff, half_width, kernel_size)
        self.filter = filt  # (1, 1, kernel_size)

    def __call__(self, x: mx.array) -> mx.array:
        # x: [B, C, T]
        B, C, T = x.shape

        if self.padding:
            mode_map = {"replicate": "edge", "reflect": "reflect", "constant": "constant"}
            pad_mode = mode_map.get(self.padding_mode, "edge")
            x = mx.pad(
                x, [(0, 0), (0, 0), (self.pad_left, self.pad_right)], mode=pad_mode
            )

        # Expand filter for grouped conv1d in BLC format.
        # mx.conv1d weight layout: (out_ch, K, in_per_group).
        # For groups=C: (C, K, 1); self.filter is (1,1,K) → tile → (C,1,K) → (C,K,1).
        f = mx.tile(self.filter, (C, 1, 1))  # (C, 1, kernel_size)
        f = mx.transpose(f, (0, 2, 1))       # (C, kernel_size, 1)

        # MLX conv1d expects BLC input; transpose BCT→BLC and back.
        x = mx.transpose(x, (0, 2, 1))  # BCT → BLC
        out = mx.conv1d(x, f, stride=self.stride, padding=0, groups=C)
        out = mx.transpose(out, (0, 2, 1))  # BLC → BCT
        return out


# ═══════════════════════════════════════════════════════════════════════════════
# Activation1d — anti-aliased activation (upsample → act → downsample)
# ═══════════════════════════════════════════════════════════════════════════════

class Activation1d(nn.Module):
    """Wraps a Snake/SnakeBeta activation with anti-aliasing up/downsample.

    This is the torch-path (TorchActivation1d / Activation1d) when
    use_cuda_kernel=False.
    """

    def __init__(
        self,
        activation: nn.Module,  # Snake or SnakeBeta
        up_ratio: int = 2,
        down_ratio: int = 2,
        up_kernel_size: int = 12,
        down_kernel_size: int = 12,
    ):
        super().__init__()
        self.up_ratio = up_ratio
        self.down_ratio = down_ratio
        self.act = activation
        self.upsample = UpSample1d(up_ratio, up_kernel_size)
        self.downsample = DownSample1d(down_ratio, down_kernel_size)

    def __call__(self, x: mx.array) -> mx.array:
        x = self.upsample(x)
        x = self.act(x)
        x = self.downsample(x)
        return x


# ═══════════════════════════════════════════════════════════════════════════════
# AMPBlock1 — Anti-aliased Multi-Periodicity residual block
# ═══════════════════════════════════════════════════════════════════════════════

class AMPBlock1(nn.Module):
    """AMPBlock with dilated Conv1d + Conv1d(dilation=1) interleaved with Snake.

    Each dilation layer has two convolutions: convs1 (dilated) + convs2 (dilation=1).
    Two Snake activations per dilation: one before convs1, one before convs2.
    Residual connection: x = convs2(act2(convs1(act1(x)))) + x.
    """

    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        dilation: tuple = (1, 3, 5),
        activation: str = "snakebeta",
        snake_logscale: bool = True,
    ):
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.dilation = dilation

        # Conv1d layers with per-dilation rates
        self.convs1 = [
            Conv1dSame(
                channels,
                channels,
                kernel_size,
                dilation=d,
            )
            for d in dilation
        ]
        self.convs2 = [
            Conv1dSame(
                channels,
                channels,
                kernel_size,
                dilation=1,
            )
            for _ in dilation
        ]

        self.num_layers = len(self.convs1) + len(self.convs2)

        # Activations
        if activation == "snake":
            act_cls = Snake
        elif activation == "snakebeta":
            act_cls = SnakeBeta
        else:
            raise ValueError(f"Unknown activation: {activation}")

        self.activations = [
            Activation1d(
                activation=act_cls(channels, alpha_logscale=snake_logscale)
            )
            for _ in range(self.num_layers)
        ]

    def __call__(self, x: mx.array) -> mx.array:
        # acts1 = even indices, acts2 = odd indices
        acts1 = self.activations[::2]
        acts2 = self.activations[1::2]
        for c1, c2, a1, a2 in zip(self.convs1, self.convs2, acts1, acts2):
            xt = a1(x)
            xt = c1(xt)
            xt = a2(xt)
            xt = c2(xt)
            x = xt + x
        return x


# ═══════════════════════════════════════════════════════════════════════════════
# Conv1d with 'same' padding (PyTorch-style manual padding)
# ═══════════════════════════════════════════════════════════════════════════════

def _get_same_padding(kernel_size: int, dilation: int = 1) -> int:
    """Padding for 'same' output length with stride=1."""
    return (kernel_size * dilation - dilation) // 2


class Conv1dSame(nn.Module):
    """Conv1d with manual 'same' padding (PyTorch-compatible).

    Uses explicit padding_before + Conv1d(padding=0) to match
    PyTorch's F.conv1d with padding=int((kernel_size*dilation - dilation)/2).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        bias: bool = True,
    ):
        super().__init__()
        self.pad = _get_same_padding(kernel_size, dilation)
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=0,  # manual padding
            dilation=dilation,
            bias=bias,
        )

    def __call__(self, x: mx.array) -> mx.array:
        if self.pad > 0:
            x = mx.pad(x, [(0, 0), (0, 0), (self.pad, self.pad)], mode="constant")
        # MLX Conv1d expects BLC; transpose BCT→BLC and back.
        x = mx.transpose(x, (0, 2, 1))  # BCT → BLC
        x = self.conv(x)
        return mx.transpose(x, (0, 2, 1))  # BLC → BCT


# ═══════════════════════════════════════════════════════════════════════════════
# BigVGAN — main vocoder model
# ═══════════════════════════════════════════════════════════════════════════════

class BigVGAN(nn.Module):
    """BigVGAN neural vocoder: mel-spectrogram → 16kHz waveform.

    Architecture:
        pre_conv (Conv1d, k7) → [upsample(ConvTranspose1d) → AMPBlocks]*N →
        post_activation (Snake) → post_conv (Conv1d, k7) → tanh

    Config (bigvgan_vocoder.yml, 16kHz mode):
        num_mels=80, upsample_initial_channel=1536
        upsample_rates=[4,4,2,2,2,2]  → total upsampling = 256
        upsample_kernel_sizes=[8,8,4,4,4,4]
        resblock=1, resblock_kernel_sizes=[3,7,11]
        resblock_dilation_sizes=[[1,3,5],[1,3,5],[1,3,5]]
        activation=snakebeta, snake_logscale=true
    """

    def __init__(
        self,
        num_mels: int = 80,
        upsample_initial_channel: int = 1536,
        upsample_rates: tuple = (4, 4, 2, 2, 2, 2),
        upsample_kernel_sizes: tuple = (8, 8, 4, 4, 4, 4),
        resblock: str = "1",
        resblock_kernel_sizes: tuple = (3, 7, 11),
        resblock_dilation_sizes: tuple = ((1, 3, 5), (1, 3, 5), (1, 3, 5)),
        activation: str = "snakebeta",
        snake_logscale: bool = True,
        use_tanh_at_final: bool = True,
        use_bias_at_final: bool = True,
    ):
        super().__init__()

        self.num_mels = num_mels
        self.upsample_initial_channel = upsample_initial_channel
        self.upsample_rates = upsample_rates
        self.upsample_kernel_sizes = upsample_kernel_sizes
        self.num_upsamples = len(upsample_rates)
        self.num_kernels = len(resblock_kernel_sizes)
        self.use_tanh_at_final = use_tanh_at_final

        # Pre-conv: mel bands → initial channel dim
        self.conv_pre = nn.Conv1d(
            num_mels, upsample_initial_channel, 7, stride=1, padding=3
        )

        # Select AMPBlock variant
        if resblock == "1":
            resblock_class = AMPBlock1
        else:
            raise ValueError(
                f"Only AMPBlock1 is supported (got resblock={resblock})"
            )

        # Transposed-conv upsamplers
        self.ups = []
        for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
            in_ch = upsample_initial_channel // (2**i)
            out_ch = upsample_initial_channel // (2 ** (i + 1))
            self.ups.append(
                nn.ConvTranspose1d(
                    in_ch,
                    out_ch,
                    k,
                    stride=u,
                    padding=(k - u) // 2,
                )
            )

        # AMP residual blocks (one set per upsample layer × num_kernels)
        self.resblocks = []
        _final_ch = 0  # will be set in loop below
        for i in range(self.num_upsamples):
            _final_ch = upsample_initial_channel // (2 ** (i + 1))
            for j, (k, d) in enumerate(
                zip(resblock_kernel_sizes, resblock_dilation_sizes)
            ):
                self.resblocks.append(
                    resblock_class(
                        _final_ch,
                        kernel_size=k,
                        dilation=d,
                        activation=activation,
                        snake_logscale=snake_logscale,
                    )
                )

        # Post-conv activation (uses channel count of last upsample stage)
        if activation == "snake":
            act_post = Snake(_final_ch, alpha_logscale=snake_logscale)
        elif activation == "snakebeta":
            act_post = SnakeBeta(_final_ch, alpha_logscale=snake_logscale)
        else:
            raise ValueError(f"Unknown activation: {activation}")

        self.activation_post = Activation1d(activation=act_post)

        # Post-conv: channels → 1 (mono waveform)
        self.conv_post = nn.Conv1d(
            _final_ch, 1, 7, stride=1, padding=3, bias=use_bias_at_final
        )

    def __call__(self, x: mx.array) -> mx.array:
        """Forward pass.

        Args:
            x: Mel spectrogram, shape (B, num_mels, T_mel).

        Returns:
            Waveform, shape (B, 1, T_wav).
        """
        # Pre-conv: BCT → BLC for nn.Conv1d, then back to BCT.
        x = mx.transpose(x, (0, 2, 1))
        x = self.conv_pre(x)
        x = mx.transpose(x, (0, 2, 1))

        # Upsample + AMP blocks
        for i in range(self.num_upsamples):
            # Upsample (nn.ConvTranspose1d): BCT → BLC → BCT
            x = mx.transpose(x, (0, 2, 1))
            x = self.ups[i](x)
            x = mx.transpose(x, (0, 2, 1))
            # AMP blocks (sum over multiple kernel sizes)
            xs = None
            for j in range(self.num_kernels):
                block_out = self.resblocks[i * self.num_kernels + j](x)
                if xs is None:
                    xs = block_out
                else:
                    xs = xs + block_out
            x = xs / self.num_kernels

        # Post-conv
        x = self.activation_post(x)
        # conv_post: BCT → BLC for nn.Conv1d, then back to BCT.
        x = mx.transpose(x, (0, 2, 1))
        x = self.conv_post(x)
        x = mx.transpose(x, (0, 2, 1))

        if self.use_tanh_at_final:
            x = mx.tanh(x)
        else:
            x = mx.clip(x, -1.0, 1.0)

        return x


# ═══════════════════════════════════════════════════════════════════════════════
# Factory: build BigVGAN from config dict (matching bigvgan_vocoder.yml)
# ═══════════════════════════════════════════════════════════════════════════════

def bigvgan_from_config(config: dict) -> BigVGAN:
    """Build BigVGAN from a config dict (e.g. loaded from bigvgan_vocoder.yml).

    Handles both v1 and v2 config formats.
    """
    return BigVGAN(
        num_mels=config.get("num_mels", 80),
        upsample_initial_channel=config.get("upsample_initial_channel", 1536),
        upsample_rates=tuple(config.get("upsample_rates", [4, 4, 2, 2, 2, 2])),
        upsample_kernel_sizes=tuple(
            config.get("upsample_kernel_sizes", [8, 8, 4, 4, 4, 4])
        ),
        resblock=str(config.get("resblock", "1")),
        resblock_kernel_sizes=tuple(config.get("resblock_kernel_sizes", [3, 7, 11])),
        resblock_dilation_sizes=tuple(
            tuple(d) for d in config.get(
                "resblock_dilation_sizes",
                [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
            )
        ),
        activation=config.get("activation", "snakebeta"),
        snake_logscale=config.get("snake_logscale", True),
        use_tanh_at_final=config.get("use_tanh_at_final", True),
        use_bias_at_final=config.get("use_bias_at_final", True),
    )
