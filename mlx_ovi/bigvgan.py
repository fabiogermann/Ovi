"""BigVGAN v2 neural vocoder in MLX (mel → 16 kHz waveform).

    Source: ovi/modules/mmaudio/ext/bigvgan_v2/bigvgan.py
            (+ activations.py Snake/SnakeBeta, alias_free_activation/torch/*)
    Brief:  §2.7, §7

Ports the BigVGAN v2 vocoder with `use_cuda_kernel=False` (the CUDA custom
kernel is dropped per Hard rule §0.4). That selects `TorchActivation1d`
(Conv1d + Snake/SnakeBeta activations with upsample/downsample anti-alias
filters), which maps to MLX `nn.Conv1d` cleanly (brief §4 capability map).

Snake: x + sin²(αx)/α ; SnakeBeta: x + sin²(αx)/β. Implement as MLX elementwise
ops, keeping `fused=False` (torch path) semantics (brief §7).

SCAFFOLD ONLY: stubs with docstrings. No module bodies — see brief §2.7 / §7.
"""

from __future__ import annotations

import mlx.nn as nn


def snake(x, alpha):
    """Snake activation: x + sin(alpha*x)**2 / alpha (elementwise, MLX)."""
    # TODO(brief §7): elementwise Snake; guard alpha→0.
    raise NotImplementedError("snake: see brief §7")


def snake_beta(x, alpha, beta):
    """SnakeBeta activation: x + sin(alpha*x)**2 / beta (elementwise, MLX)."""
    # TODO(brief §7): elementwise SnakeBeta.
    raise NotImplementedError("snake_beta: see brief §7")


class Activation1d(nn.Module):
    """TorchActivation1d equivalent: upsample → Snake/SnakeBeta → downsample.

    Anti-alias resampling via Conv1d filters (use_cuda_kernel=False path).
    """

    def __init__(self, activation, up_ratio: int = 2, down_ratio: int = 2):
        super().__init__()
        # TODO(brief §7): anti-alias up/down Conv1d filters around the activation.
        raise NotImplementedError("Activation1d.__init__: see brief §7")

    def __call__(self, x):
        raise NotImplementedError("Activation1d.__call__: see brief §7")


class BigVGAN(nn.Module):
    """BigVGAN v2 vocoder: mel → 16 kHz waveform (Conv1d stack + Snake, no CUDA)."""

    def __init__(self, use_cuda_kernel: bool = False):
        super().__init__()
        # TODO(brief §2.7/§7): conv_pre, upsample/resblock stack, Snake, conv_post.
        raise NotImplementedError("BigVGAN.__init__: see brief §2.7/§7")

    def __call__(self, mel):
        """mel spectrogram → waveform array (16 kHz)."""
        # TODO(brief §7): forward through the Conv1d/Snake vocoder stack.
        raise NotImplementedError("BigVGAN.__call__: see brief §7")
