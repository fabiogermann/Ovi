"""End-to-end Ovi MLX engine: text/image → video + audio.

    Source: ovi/ovi_fusion_engine.py (OviFusionEngine), inference.py (driver)
    Brief:  §9 Phase 5 (and §10 M1 Pro execution notes)

Orchestrates the full pipeline on Apple MLX (brief §9 Phase 5):
  - load the fusion DiT (mlx_ovi.fusion.FusionModel), video/audio VAEs, vocoder;
  - text conditioning (PT-precomputed umT5 cache first, mlx_ovi.t5 later);
  - CFG sampling loop with UniPC/FlowMatch Euler + SLG + timestep shift
    (mlx_ovi.scheduler);
  - video VAE decode + audio VAE decode + BigVGAN → muxed clip.

Supports t2v and i2v. i2v needs the video VAE encoder + first-frame latent
injection + `first_frame_is_clean` timestep zeroing (brief §2.5, §9 Phase 5).

Memory staging for M1 Pro / 64 GB (brief §10): precompute & unload T5; DiT
towers bf16 ≈ 22 GB; load VAEs only at decode; PT oracle in a separate process.

SCAFFOLD ONLY: stubs with docstrings. No module bodies — see brief §9 Phase 5.
"""

from __future__ import annotations


class OviMLXEngine:
    """End-to-end Ovi pipeline on MLX (t2v + i2v), bf16, correctness-first."""

    def __init__(self, ckpt_dir: str, model_name: str = "720x720_5s"):
        # TODO(brief §9 Phase 5): load fusion DiT, VAEs, vocoder; stage for M1 Pro.
        raise NotImplementedError("OviMLXEngine.__init__: see brief §9 Phase 5")

    def generate_t2v(self, text_embeds, *, num_steps: int = 50,
                     guidance_scale: float = 5.0, slg_layer: int = -1,
                     shift: float = 1.0, seed: int = 0):
        """Text → video + audio. Returns (video [-1,1], waveform 16 kHz)."""
        # TODO(brief §9 Phase 5): CFG sampling loop → VAE/vocoder decode.
        raise NotImplementedError("OviMLXEngine.generate_t2v: see brief §9 Phase 5")

    def generate_i2v(self, first_frame, text_embeds, *, num_steps: int = 50,
                     guidance_scale: float = 5.0, slg_layer: int = -1,
                     shift: float = 1.0, seed: int = 0):
        """Image + text → video + audio (first_frame_is_clean latent injection)."""
        # TODO(brief §9 Phase 5): encode first frame, inject latent, zero its
        # timestep (first_frame_is_clean), then sample as in generate_t2v.
        raise NotImplementedError("OviMLXEngine.generate_i2v: see brief §9 Phase 5")
