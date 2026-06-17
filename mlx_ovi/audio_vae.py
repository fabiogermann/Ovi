"""TOD VAE audio decode path in MLX (MMAudio autoencoder).

    Source: ovi/modules/mmaudio/ext/autoencoder/ (vae.py, autoencoder.py)
    Brief:  §2.7, §7

Critical path for generation is DECODE ONLY (brief §2.7, §7):
    audio latent [L, 20] → wrapped_decode (transpose to [1, 20, L])
      → TOD VAE decode → mel → (BigVGAN v2, see bigvgan.py) → 16 kHz waveform.

The mel/STFT front-end is only needed for the ENCODE path, which t2v/i2v do not
use (audio is generated from noise). decode goes latent→mel, no STFT — confirm
by tracing `vae_model_audio.wrapped_decode`.

Phase-4 shortcut (brief §7): the audio VAE decode can initially run in PyTorch
on CPU to validate the DiT's audio *latent* output first (diff latents, not
waveforms); port to MLX afterward.

SCAFFOLD ONLY: stubs with docstrings. No module bodies — see brief §2.7 / §7.
"""

from __future__ import annotations

import mlx.nn as nn


class TODAudioVAE(nn.Module):
    """TOD VAE — audio latent → mel (decode path only).

    Decode-only is on the critical path; encode (mel/STFT) is out of scope for
    generation validation (brief §2.7).
    """

    def __init__(self, latent_dim: int = 20):
        super().__init__()
        # TODO(brief §2.7): port the MMAudio TOD VAE decoder stack.
        raise NotImplementedError("TODAudioVAE.__init__: see brief §2.7")

    def wrapped_decode(self, latent):
        """Decode audio latent [L, 20] → mel (transpose to [1, 20, L] internally).

        Feeds BigVGAN v2 (bigvgan.py) to produce the 16 kHz waveform.
        """
        # TODO(brief §2.7): transpose [L,20]→[1,20,L], TOD VAE decode → mel.
        raise NotImplementedError("TODAudioVAE.wrapped_decode: see brief §2.7")
