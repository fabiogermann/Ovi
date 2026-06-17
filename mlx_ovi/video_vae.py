"""Wan 2.2 video VAE decode in MLX (adopt RockTalk/Wan2.2-VAE-MLX).

    Source: ovi/modules/vae2_2.py (Wan2_2_VAE)
    Brief:  §2.6, §3

Strategy (brief §3): ADOPT the community port `RockTalk/Wan2.2-VAE-MLX`
(HF, Apache-2.0) — a native MLX port of the exact Wan 2.2 video VAE Ovi uses
(z=48, dim_mult [1,2,4,4], 16× spatial / 4× temporal, NTHWC layout, streaming
cache), validated at 35.6-38 dB PSNR vs PT. Companion converter:
`RockTalk/Lance-MLX` `tools/convert_wan22_vae.py`.

Must verify against Ovi's constants (brief §2.6):
  - z_dim=48, c_dim=160, dim_mult=[1,2,4,4], temperal_downsample=[False,True,True].
  - Per-channel latent normalization: 48-element `mean` and `scale` vectors
    baked into the class (mean=[-0.2289, ...], vae2_2.py L904+). decode reverses
    (multiplies by scale, adds mean). These constants must be copied EXACTLY;
    the Lance variant may differ — diff against Ovi's.
  - CausalConv3d: asymmetric temporal padding + streaming `feat_cache` for T>1.
  - Output video clamped to [-1, 1].

SCAFFOLD ONLY: stubs with docstrings. No module bodies — see brief §2.6 / §3.
"""

from __future__ import annotations

import mlx.nn as nn

# Per-channel latent normalization constants (48 elements each) — brief §2.6.
# TODO(brief §2.6): copy EXACTLY from vae2_2.py L904+ (mean=[-0.2289, ...], scale).
LATENT_MEAN: list[float] = []   # TODO(brief §2.6)
LATENT_SCALE: list[float] = []  # TODO(brief §2.6)


class Wan2_2_VAE(nn.Module):
    """Wan 2.2 video VAE (decode path on the critical path; encode for i2v).

    z_dim=48, c_dim=160, dim_mult=[1,2,4,4], 16× spatial / 4× temporal,
    NTHWC layout, streaming CausalConv3d cache. Adopt RockTalk/Wan2.2-VAE-MLX
    and verify per-channel mean/scale match Ovi's constants (brief §2.6).
    """

    def __init__(self, z_dim: int = 48, c_dim: int = 160,
                 dim_mult=(1, 2, 4, 4), temperal_downsample=(False, True, True)):
        super().__init__()
        # TODO(brief §2.6/§3): adopt RockTalk MLX VAE; wire LATENT_MEAN/SCALE.
        raise NotImplementedError("Wan2_2_VAE.__init__: see brief §2.6/§3")

    def wrapped_decode(self, zs):
        """Decode latents → video in [-1, 1] (model.decode(zs, scale).clamp(-1,1))."""
        # TODO(brief §2.6): un-normalize (×scale +mean), decode, clamp(-1,1).
        raise NotImplementedError("Wan2_2_VAE.wrapped_decode: see brief §2.6")

    def wrapped_encode(self, video):
        """Encode video → latents (i2v first-frame path; model.encode(video, scale))."""
        # TODO(brief §2.6): encode then normalize (-mean /scale).
        raise NotImplementedError("Wan2_2_VAE.wrapped_encode: see brief §2.6")
