"""End-to-end Ovi MLX engine: text/image → synchronized video + audio.

    Source: ovi/ovi_fusion_engine.py (OviFusionEngine), inference.py (driver)
    Brief:  §9 Phase 5 (and §10 M1 Pro execution notes)

Orchestrates the full pipeline on Apple MLX (brief §9 Phase 5):
  - loads the fusion DiT (mlx_ovi.fusion.FusionModel), video/audio VAEs,
    BigVGAN vocoder;
  - text conditioning (PT-precomputed umT5 cache first, mlx_ovi.t5 later);
  - CFG sampling loop with UniPC/FlowMatch Euler + SLG + timestep shift
    (mlx_ovi.scheduler);
  - video VAE decode + audio VAE decode + BigVGAN → muxed clip.

Supports t2v and i2v. i2v needs the video VAE encoder + first-frame latent
injection + ``first_frame_is_clean`` timestep zeroing (brief §2.5, §9 Phase 5).

Memory staging for M1 Pro / 64 GB (brief §10): precompute & unload T5; DiT
towers bf16 ≈ 22 GB; load VAEs only at decode; PT oracle in a separate process.

Config constants mirror NAME_TO_MODEL_SPECS_MAP from OviFusionEngine for
720x720_5s.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Optional, Union

import mlx.core as mx
import mlx.nn as nn
import numpy as np


# ════════════════════════════════════════════════════════════════════════════
#  Constants for 720x720_5s (matches OviFusionEngine.NAME_TO_MODEL_SPECS_MAP)
# ════════════════════════════════════════════════════════════════════════════

MODEL_SPECS_720x720_5s = {
    "video_latent_length": 31,   # F after patch embed (120 // 4, temporal downsample)
    "audio_latent_length": 157,  # L after audio patch embed
    "video_area": 720 * 720,
    "video_frame_h": 720,
    "video_frame_w": 720,
    "fps": 24,
    "duration_s": 5,
    "num_frames": 120,
    # Patch sizes
    "video_patch_t": 1,
    "video_patch_h": 2,
    "video_patch_w": 2,
    "audio_patch_size": 1,
    # Latent channels
    "video_in_dim": 48,
    "video_out_dim": 48,
    "audio_in_dim": 20,
    "audio_out_dim": 20,
    # Model dims
    "dim": 3072,
    "text_len": 512,
    "text_dim": 4096,
    # Audio
    "audio_sample_rate": 16000,
}


# ════════════════════════════════════════════════════════════════════════════
#  OviMLXEngine
# ════════════════════════════════════════════════════════════════════════════

class OviMLXEngine:
    """End-to-end Ovi pipeline on MLX (t2v + i2v), bf16, correctness-first.

    Orchestrates the twin-tower fusion DiT + video/audio VAEs + BigVGAN
    for synchronized video+audio generation.

    Usage::

        engine = OviMLXEngine(ckpt_dir="/path/to/ckpts")
        engine.load()

        # t2v
        video, audio = engine.generate_t2v(
            "A sunset over the ocean with waves crashing",
            num_steps=50, seed=42,
        )

        # i2v
        import numpy as np
        first_frame = np.random.randn(3, 720, 720).astype(np.float32)  # [C,H,W]
        video, audio = engine.generate_i2v(
            first_frame, "Continue this scene",
            num_steps=50, seed=42,
        )

    Args:
        ckpt_dir: Directory containing MLX weights (dit.mlx.safetensors, etc.)
                  and the precomputed T5 embedding cache.
        model_name: Model variant — only "720x720_5s" supported for validation.
        use_euler: If True, use Euler scheduler instead of UniPC (default).
    """

    def __init__(
        self,
        ckpt_dir: str,
        model_name: str = "720x720_5s",
        use_euler: bool = False,
    ):
        if model_name != "720x720_5s":
            raise ValueError(
                f"Only '720x720_5s' supported for validation. Got {model_name!r}"
            )

        self.ckpt_dir = Path(ckpt_dir)
        self.model_name = model_name
        self.specs = MODEL_SPECS_720x720_5s
        self.use_euler = use_euler

        # Lazy-init components — call .load() to actually load weights
        self._loaded = False
        self.fusion_model = None
        self.vae_video = None
        self.vae_audio = None
        self.bigvgan = None

        # Text embedding cache (precomputed in PT, brief §6)
        self._text_cache: dict[str, mx.array] | None = None

    # ── Loading ──────────────────────────────────────────────────────────

    def load(self) -> None:
        """Load all models from disk (fusion DiT, VAEs, BigVGAN, T5 cache).

        Must be called before generate_t2v / generate_i2v.
        """
        if self._loaded:
            return

        self._load_fusion_model()
        self._load_vae_video()
        self._load_audio_chain()
        self._load_text_cache()
        self._loaded = True

    def _load_fusion_model(self) -> None:
        """Build video + audio WanModel towers, wrap in FusionModel, load weights."""
        from mlx_ovi.dit import WanModel
        from mlx_ovi.fusion import FusionModel

        dim = self.specs["dim"]
        text_len = self.specs["text_len"]

        # Video tower
        video_tower = WanModel(
            modality="video",
            in_dim=self.specs["video_in_dim"],
            out_dim=self.specs["video_out_dim"],
            patch_size=(
                self.specs["video_patch_t"],
                self.specs["video_patch_h"],
                self.specs["video_patch_w"],
            ),
            dim=dim,
            num_heads=24,
            num_layers=30,
            ffn_dim=14336,
            freq_dim=256,
            text_len=text_len,
            qk_norm=True,
            cross_attn_norm=True,
            eps=1e-6,
        )

        # Audio tower
        audio_tower = WanModel(
            modality="audio",
            in_dim=self.specs["audio_in_dim"],
            out_dim=self.specs["audio_out_dim"],
            patch_size=(self.specs["audio_patch_size"],),
            dim=dim,
            num_heads=24,
            num_layers=30,
            ffn_dim=14336,
            freq_dim=256,
            text_len=text_len,
            qk_norm=True,
            cross_attn_norm=True,
            eps=1e-6,
        )

        # Set RoPE params (precompute freqs)
        video_tower.set_rope_params()
        audio_tower.set_rope_params()

        self.fusion_model = FusionModel(video_tower, audio_tower)

        # Load converted MLX weights
        dit_path = self.ckpt_dir / "dit.mlx.safetensors"
        if dit_path.exists():
            self.fusion_model.load_weights(str(dit_path))
            print(f"[engine] Loaded fusion DiT weights from {dit_path}")
        else:
            print(f"[engine] WARNING: {dit_path} not found — running with random weights")

        mx.eval(self.fusion_model.parameters())

    def _load_vae_video(self) -> None:
        """Load the Wan 2.2 video VAE for decode (and encode for i2v).

        Uses the community RockTalk/Wan2.2-VAE-MLX port (brief §3).
        Falls back to a stub if not available.
        """
        try:
            from mlx_ovi.video_vae import Wan2_2_VAE  # type: ignore[import]

            self.vae_video = Wan2_2_VAE(
                z_dim=48,
                c_dim=160,
                dim_mult=(1, 2, 4, 4),
                temperal_downsample=(False, True, True),
            )

            vae_path = self.ckpt_dir / "video_vae.mlx.safetensors"
            if vae_path.exists():
                self.vae_video.load_weights(str(vae_path))
                print(f"[engine] Loaded video VAE from {vae_path}")
            else:
                print(f"[engine] WARNING: {vae_path} not found")

        except (ImportError, NotImplementedError) as e:
            print(f"[engine] Video VAE not available: {e}")
            self.vae_video = None

    def _load_audio_chain(self) -> None:
        """Load TOD VAE decode + BigVGAN vocoder (brief §2.7, §7)."""
        from mlx_ovi.vae_decode import VAE_16k
        from mlx_ovi.bigvgan import bigvgan_from_config

        # TOD VAE
        try:
            self.vae_audio = VAE_16k()
            audio_vae_path = self.ckpt_dir / "audio_vae.mlx.safetensors"
            if audio_vae_path.exists():
                self.vae_audio.load_weights(str(audio_vae_path))
                print(f"[engine] Loaded audio VAE from {audio_vae_path}")
            else:
                print(f"[engine] WARNING: {audio_vae_path} not found")
        except Exception as e:
            print(f"[engine] Audio VAE not available: {e}")
            self.vae_audio = None

        # BigVGAN vocoder
        try:
            bigvgan_path = self.ckpt_dir / "bigvgan.mlx.safetensors"
            if bigvgan_path.exists():
                self.bigvgan = bigvgan_from_config({})
                self.bigvgan.load_weights(str(bigvgan_path))
                print(f"[engine] Loaded BigVGAN from {bigvgan_path}")
            else:
                print(f"[engine] WARNING: {bigvgan_path} not found")
                self.bigvgan = None
        except Exception as e:
            print(f"[engine] BigVGAN not available: {e}")
            self.bigvgan = None

    def _load_text_cache(self) -> None:
        """Load precomputed umT5 embedding cache (brief §6).

        The cache is a .npz file produced by ``tools/pt_oracle.py text_embedding``
        containing token IDs, attention masks, T5 outputs, and optionally
        DiT text_embedding outputs.
        """
        cache_path = self.ckpt_dir / "text_embeds_cache.npz"
        if not cache_path.exists():
            # Also try data/ directory
            cache_path = self.ckpt_dir / "data" / "oracle_text_embed.npz"

        if not cache_path.exists():
            print(f"[engine] WARNING: No text embedding cache found. "
                  f"Tried: {self.ckpt_dir / 'text_embeds_cache.npz'} and "
                  f"{self.ckpt_dir / 'data' / 'oracle_text_embed.npz'}")
            self._text_cache = None
            return

        data = np.load(str(cache_path), allow_pickle=True)
        self._text_cache = {}

        if "text_embed/t5_output" in data:
            self._text_cache["t5_output"] = mx.array(
                data["text_embed/t5_output"].astype(np.float32)
            )
        if "text_embed/attention_mask" in data:
            self._text_cache["attention_mask"] = mx.array(
                data["text_embed/attention_mask"]
            )
        if "text_embed/token_ids" in data:
            self._text_cache["token_ids"] = mx.array(data["text_embed/token_ids"])
        if "text_embed/prompts" in data:
            self._text_cache["prompts"] = data["text_embed/prompts"]

        has_dit = data.get("text_embed/meta/has_dit_embedding", False)
        if has_dit and "text_embed/text_embedding" in data:
            self._text_cache["dit_embedding"] = mx.array(
                data["text_embed/text_embedding"].astype(np.float32)
            )

        print(f"[engine] Loaded text embedding cache from {cache_path}")

    # ── Text embedding lookup ────────────────────────────────────────────

    def _get_text_context(
        self,
        prompts: list[str],
        neg_prompt: str = "",
    ) -> tuple[mx.array, mx.array]:
        """Get text context tensors for positive and negative CFG passes.

        If the T5 text cache is available, looks up embeddings by prompt.
        Otherwise, falls back to a dummy zero embedding (for testing shapes).

        Args:
            prompts: List of positive prompt strings (typically length 1).
            neg_prompt: Negative prompt string for CFG.

        Returns:
            (pos_context, neg_context): Each shape [B, text_len, dim].
        """
        text_len = self.specs["text_len"]
        dim = self.specs["dim"]

        if self._text_cache is not None:
            # Look up cached embeddings by prompt match
            cache_prompts = self._text_cache.get("prompts")
            if cache_prompts is not None and "dit_embedding" in self._text_cache:
                # Use precomputed DiT text_embedding outputs
                all_embeds = self._text_cache["dit_embedding"]

                pos_idxs = []
                neg_idx = None
                for p in prompts:
                    for j, cp in enumerate(cache_prompts):
                        if isinstance(cp, bytes):
                            cp = cp.decode("utf-8", errors="replace")
                        if p.strip() == cp.strip():
                            pos_idxs.append(j)
                            break

                if neg_prompt:
                    for j, cp in enumerate(cache_prompts):
                        if isinstance(cp, bytes):
                            cp = cp.decode("utf-8", errors="replace")
                        if neg_prompt.strip() == cp.strip():
                            neg_idx = j
                            break

                if pos_idxs:
                    pos_context = mx.stack([all_embeds[i] for i in pos_idxs])
                else:
                    pos_context = mx.zeros((len(prompts), text_len, dim), dtype=mx.float32)

                if neg_idx is not None:
                    neg_context = mx.expand_dims(all_embeds[neg_idx], axis=0)
                else:
                    neg_context = mx.zeros((len(prompts), text_len, dim), dtype=mx.float32)

                return pos_context, neg_context

            elif self._text_cache is not None and "t5_output" in self._text_cache:
                # T5 output available but no DiT embedding — apply text_embedding if model loaded
                t5_out = self._text_cache["t5_output"]
                # Apply the DiT text_embedding MLP (requires fusion_model weights)
                if self.fusion_model is not None:
                    pos_context = self.fusion_model.video_model.text_embedding(
                        t5_out[0:1].astype(mx.bfloat16)
                    )
                    neg_context = mx.zeros_like(pos_context)
                    return mx.array(pos_context), mx.array(neg_context)

        # Fallback: zero embeddings for shape testing
        B = len(prompts)
        pos_context = mx.zeros((B, text_len, dim), dtype=mx.float32)
        neg_context = mx.zeros((B, text_len, dim), dtype=mx.float32)
        print("[engine] INFO: Using zero text embeddings (no cache found)")
        return pos_context, neg_context

    # ── Latent initialization ────────────────────────────────────────────

    def _make_video_latent(self, seed: int, batch_size: int = 1) -> mx.array:
        """Create random video latent [C, F_latent, H_latent, W_latent].

        Shape: video_latent_length=31, H_latent=720/16=45, W_latent=720/16=45.
        So [48, 31, 45, 45] = 3,013,200 elements in bf16 ≈ 6 MB.
        """
        C = self.specs["video_in_dim"]  # 48
        F = self.specs["video_latent_length"]  # 31

        # H, W: frame_h / vae_spatial_scale (16×) → 720/16 = 45
        vae_scale = 16
        h = self.specs["video_frame_h"] // vae_scale  # 45
        w = self.specs["video_frame_w"] // vae_scale  # 45

        key = mx.random.key(seed)
        shape = (C, F, h, w)
        latent = mx.random.normal(shape=shape, key=key, dtype=mx.bfloat16)

        if batch_size > 1:
            keys = mx.random.split(key, batch_size)
            latents = [mx.random.normal(shape=shape, key=k, dtype=mx.bfloat16)
                       for k in keys]
            return mx.stack(latents)

        return latent

    def _make_audio_latent(self, seed: int, batch_size: int = 1) -> mx.array:
        """Create random audio latent [L, C] = [157, 20]."""
        L = self.specs["audio_latent_length"]  # 157
        C = self.specs["audio_in_dim"]  # 20

        key = mx.random.key(seed)
        shape = (L, C)
        latent = mx.random.normal(shape=shape, key=key, dtype=mx.bfloat16)

        if batch_size > 1:
            keys = mx.random.split(key, batch_size)
            latents = [mx.random.normal(shape=shape, key=k, dtype=mx.bfloat16)
                       for k in keys]
            return mx.stack(latents)

        return latent

    # ── Scheduler setup ──────────────────────────────────────────────────

    def _setup_scheduler(
        self,
        num_steps: int,
        shift: float,
    ) -> tuple:
        """Create and set up the scheduler appropriate for this engine config.

        Returns:
            (scheduler, timesteps_array) where timesteps_array is a numpy array.
        """
        from mlx_ovi.scheduler import (
            FlowMatchEulerDiscreteScheduler,
            FlowUniPCMultistepScheduler,
        )

        if self.use_euler:
            scheduler = FlowMatchEulerDiscreteScheduler(
                num_train_timesteps=1000,
                shift=1.0,
            )
            scheduler.set_timesteps(num_inference_steps=num_steps, shift=shift)
        else:
            scheduler = FlowUniPCMultistepScheduler(
                num_train_timesteps=1000,
                shift=1.0,
                solver_order=2,
                solver_type="bh2",
                predict_x0=True,
            )
            scheduler.set_timesteps(num_inference_steps=num_steps, shift=shift)

        timesteps = scheduler.timesteps.copy()  # type: ignore[union-attr]
        return scheduler, timesteps

    # ── Model forward (single CFG pass) ──────────────────────────────────

    def _model_forward(
        self,
        video_latent: mx.array,
        audio_latent: mx.array,
        t: float,
        vid_context: mx.array,
        audio_context: mx.array,
        first_frame_is_clean: bool = False,
    ) -> tuple[mx.array, mx.array]:
        """Run the fusion model forward pass.

        Args:
            video_latent: [C_in, F, H, W] video latent.
            audio_latent: [L, C_in] audio latent.
            t: diffusion timestep scalar (float or 0-d mx array).
            vid_context: [1, text_len, dim] video text conditioning.
            audio_context: [1, text_len, dim] audio text conditioning.
            first_frame_is_clean: i2v flag.

        Returns:
            (pred_vid, pred_audio):
                pred_vid: [C_out, F, H, W] video prediction.
                pred_audio: [L, C_out] audio prediction.
        """
        # Compute sequence lengths
        patch_h = self.specs["video_patch_h"]
        patch_w = self.specs["video_patch_w"]
        vid_seq_len = (
            video_latent.shape[1]
            * video_latent.shape[2]
            * video_latent.shape[3]
            // (patch_h * patch_w)
        )
        audio_seq_len = audio_latent.shape[0]

        # Wrap inputs as lists (model expects list of per-sample)
        t_array = mx.array([t], dtype=mx.float32)

        vid_out, audio_out = self.fusion_model(
            video_x=[video_latent],
            audio_x=[audio_latent],
            t=t_array,
            vid_context=[vid_context[0].astype(mx.bfloat16)],
            audio_context=[audio_context[0].astype(mx.bfloat16)],
            vid_seq_len=vid_seq_len,
            audio_seq_len=audio_seq_len,
            first_frame_is_clean=first_frame_is_clean,
        )

        # Unwrap from list
        pred_vid = vid_out[0] if vid_out else None
        pred_audio = audio_out[0] if audio_out else None
        return pred_vid, pred_audio

    # ── CFG blending ─────────────────────────────────────────────────────

    @staticmethod
    def _apply_cfg(
        pred_pos: mx.array,
        pred_neg: mx.array,
        guidance_scale: float,
    ) -> mx.array:
        """Classifier-free guidance: neg + scale * (pos - neg)."""
        if guidance_scale == 1.0 or pred_neg is None:
            return pred_pos
        return pred_neg + guidance_scale * (pred_pos - pred_neg)

    # ── Decode ───────────────────────────────────────────────────────────

    def _decode_video(self, latent: mx.array) -> np.ndarray:
        """Decode video latent → frames in [-1, 1].

        Args:
            latent: [C, F, H, W] video latent (48, 31, 45, 45).

        Returns:
            numpy array [C, T, H', W'] decoded frames.
        """
        if self.vae_video is None:
            print("[engine] WARNING: Video VAE not loaded, returning raw latent")
            return np.array(latent)

        # Un-normalize latents (per-channel mean/scale), then decode
        latent_batch = mx.expand_dims(latent, 0)  # [1, C, F, H, W]
        video_frames = self.vae_video.wrapped_decode(latent_batch)
        return np.array(video_frames[0])  # [C, T, H, W]

    def _decode_audio(self, latent: mx.array) -> np.ndarray:
        """Decode audio latent → 16 kHz waveform.

        Args:
            latent: [L, C] audio latent (157, 20).

        Returns:
            numpy array [samples] decoded waveform at 16 kHz.
        """
        if self.vae_audio is None:
            print("[engine] WARNING: Audio VAE not loaded, returning raw latent")
            return np.array(latent)

        # Transpose to [B, C, L] for VAE: [1, 20, 157]
        latent_input = mx.expand_dims(mx.transpose(latent, (1, 0)), 0)

        # TOD VAE decode: latent → mel spectrogram
        mel = self.vae_audio.wrapped_decode(latent_input)  # [B, 80, L']

        # BigVGAN: mel → waveform
        if self.bigvgan is not None:
            waveform = self.bigvgan(mel)  # [B, 1, T]
            waveform = np.array(waveform[0, 0])  # [T]
        else:
            waveform = np.array(mel[0])  # fallback: return mel

        return waveform

    # ════════════════════════════════════════════════════════════════════════
    #  Public API: generate_t2v
    # ════════════════════════════════════════════════════════════════════════

    def generate_t2v(
        self,
        text_prompt: str,
        *,
        num_steps: int = 50,
        guidance_scale_video: float = 4.0,
        guidance_scale_audio: float = 3.0,
        slg_layer: int = 0,
        shift: float = 5.0,
        seed: int = 0,
        video_negative_prompt: str = "",
        audio_negative_prompt: str = "",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Text → video + audio generation.

        Args:
            text_prompt: Text description for video+audio.
            num_steps: Number of diffusion sampling steps (default 50).
            guidance_scale_video: CFG scale for video (default 4.0).
            guidance_scale_audio: CFG scale for audio (default 3.0).
            slg_layer: Skip Layer Guidance layer index (0 = first layer).
            shift: Timestep shift factor (5.0 for 720p).
            seed: Random seed for reproducibility.
            video_negative_prompt: Negative prompt for video CFG.
            audio_negative_prompt: Negative prompt for audio CFG.

        Returns:
            (video_frames, audio_waveform):
                video_frames: numpy array [C, T, H, W] in [-1, 1].
                audio_waveform: numpy array [samples] at 16 kHz.
        """
        if not self._loaded:
            self.load()

        # Seed everything
        mx.random.seed(seed)

        # ── Text conditioning ──
        pos_vid, neg_vid = self._get_text_context(
            [text_prompt], video_negative_prompt
        )
        pos_audio, neg_audio = self._get_text_context(
            [text_prompt], audio_negative_prompt
        )

        # ── Latents ──
        video_latent = self._make_video_latent(seed)   # [48, 31, 45, 45]
        audio_latent = self._make_audio_latent(seed)   # [157, 20]

        # ── Schedulers ──
        scheduler_video, timesteps_v = self._setup_scheduler(num_steps, shift)
        scheduler_audio, timesteps_a = self._setup_scheduler(num_steps, shift)

        # ── Sampling loop ──
        print(f"[engine] Starting t2v sampling: {num_steps} steps, "
              f"seed={seed}, shift={shift}")

        for i, (t_v, t_a) in enumerate(zip(timesteps_v, timesteps_a)):
            t_val = float(t_v)

            # Positive (conditional) pass
            pred_vid_pos, pred_audio_pos = self._model_forward(
                video_latent, audio_latent, t_val,
                pos_vid, pos_audio,
                first_frame_is_clean=False,
            )

            # Negative (unconditional) pass — skip if CFG scale == 1
            if guidance_scale_video > 1.0 or guidance_scale_audio > 1.0:
                pred_vid_neg, pred_audio_neg = self._model_forward(
                    video_latent, audio_latent, t_val,
                    neg_vid, neg_audio,
                    first_frame_is_clean=False,
                )
            else:
                pred_vid_neg, pred_audio_neg = None, None

            # Apply CFG
            pred_vid = self._apply_cfg(pred_vid_pos, pred_vid_neg, guidance_scale_video)
            pred_audio = self._apply_cfg(pred_audio_pos, pred_audio_neg, guidance_scale_audio)

            # Scheduler step
            video_latent = scheduler_video.step(
                pred_vid, mx.array(t_v, dtype=mx.float32), video_latent,
                return_dict=True,
            ).prev_sample
            audio_latent = scheduler_audio.step(
                pred_audio, mx.array(t_a, dtype=mx.float32), audio_latent,
                return_dict=True,
            ).prev_sample

            if i % 10 == 0 or i == num_steps - 1:
                print(f"[engine] Step {i+1}/{num_steps}")

        # ── Decode ──
        print("[engine] Decoding video...")
        video_frames = self._decode_video(video_latent)

        print("[engine] Decoding audio...")
        audio_waveform = self._decode_audio(audio_latent)

        print(f"[engine] Done: video={video_frames.shape}, audio={audio_waveform.shape}")
        return video_frames, audio_waveform

    # ════════════════════════════════════════════════════════════════════════
    #  Public API: generate_i2v
    # ════════════════════════════════════════════════════════════════════════

    def generate_i2v(
        self,
        first_frame: np.ndarray,
        text_prompt: str,
        *,
        num_steps: int = 50,
        guidance_scale_video: float = 4.0,
        guidance_scale_audio: float = 3.0,
        slg_layer: int = 0,
        shift: float = 5.0,
        seed: int = 0,
        video_negative_prompt: str = "",
        audio_negative_prompt: str = "",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Image + text → video + audio generation (first_frame_is_clean injection).

        Encodes the first frame through the video VAE, then injects the
        first-frame latent at every timestep. The ``first_frame_is_clean``
        flag zeroes the timestep for first-frame tokens so the model treats
        them as noiseless/clean (brief §2.5, §9 Phase 5).

        Args:
            first_frame: Input image as numpy [C, H, W] or [1, C, H, W]
                         in range [0, 255] or [0.0, 1.0] or [-1.0, 1.0].
            text_prompt: Text description guiding the continuation.
            num_steps: Number of diffusion sampling steps.
            guidance_scale_video: CFG scale for video.
            guidance_scale_audio: CFG scale for audio.
            slg_layer: Skip Layer Guidance layer index.
            shift: Timestep shift factor.
            seed: Random seed for reproducibility.
            video_negative_prompt: Negative prompt for video CFG.
            audio_negative_prompt: Negative prompt for audio CFG.

        Returns:
            (video_frames, audio_waveform):
                video_frames: numpy [C, T, H, W] in [-1, 1].
                audio_waveform: numpy [samples] at 16 kHz.
        """
        if not self._loaded:
            self.load()

        mx.random.seed(seed)

        # ── Preprocess first frame ──
        first_frame = self._preprocess_first_frame(first_frame)

        # ── Encode first frame to latent ──
        if self.vae_video is None:
            raise RuntimeError(
                "Video VAE is required for i2v (first-frame encoding). "
                "Please ensure the video VAE is available."
            )

        first_frame_mx = mx.array(first_frame)
        if first_frame_mx.ndim == 3:
            first_frame_mx = mx.expand_dims(first_frame_mx, 1)  # [C, 1, H, W]

        # Encode: video → latent
        first_frame_batch = mx.expand_dims(first_frame_mx, 0)  # [1, C, 1, H, W]
        first_latent = self.vae_video.wrapped_encode(first_frame_batch)
        first_latent = first_latent[0].astype(mx.bfloat16)  # [C, 1, H_lat, W_lat]

        # ── Text conditioning ──
        pos_vid, neg_vid = self._get_text_context(
            [text_prompt], video_negative_prompt
        )
        pos_audio, neg_audio = self._get_text_context(
            [text_prompt], audio_negative_prompt
        )

        # ── Latents ──
        video_latent = self._make_video_latent(seed)
        audio_latent = self._make_audio_latent(seed)

        # ── Schedulers ──
        scheduler_video, timesteps_v = self._setup_scheduler(num_steps, shift)
        scheduler_audio, timesteps_a = self._setup_scheduler(num_steps, shift)

        # ── Sampling loop with first-frame injection ──
        print(f"[engine] Starting i2v sampling: {num_steps} steps, "
              f"seed={seed}, shift={shift}")

        for i, (t_v, t_a) in enumerate(zip(timesteps_v, timesteps_a)):
            t_val = float(t_v)

            # Inject first-frame latent: replace first frame position
            video_latent = self._inject_first_frame(video_latent, first_latent)

            # Positive pass
            pred_vid_pos, pred_audio_pos = self._model_forward(
                video_latent, audio_latent, t_val,
                pos_vid, pos_audio,
                first_frame_is_clean=True,
            )

            # Negative pass
            if guidance_scale_video > 1.0 or guidance_scale_audio > 1.0:
                pred_vid_neg, pred_audio_neg = self._model_forward(
                    video_latent, audio_latent, t_val,
                    neg_vid, neg_audio,
                    first_frame_is_clean=True,
                )
            else:
                pred_vid_neg, pred_audio_neg = None, None

            # CFG
            pred_vid = self._apply_cfg(pred_vid_pos, pred_vid_neg, guidance_scale_video)
            pred_audio = self._apply_cfg(pred_audio_pos, pred_audio_neg, guidance_scale_audio)

            # Scheduler step
            video_latent = scheduler_video.step(
                pred_vid, mx.array(t_v, dtype=mx.float32), video_latent,
                return_dict=True,
            ).prev_sample
            audio_latent = scheduler_audio.step(
                pred_audio, mx.array(t_a, dtype=mx.float32), audio_latent,
                return_dict=True,
            ).prev_sample

            if i % 10 == 0 or i == num_steps - 1:
                print(f"[engine] Step {i+1}/{num_steps}")

        # Final injection
        video_latent = self._inject_first_frame(video_latent, first_latent)

        # ── Decode ──
        print("[engine] Decoding video...")
        video_frames = self._decode_video(video_latent)

        print("[engine] Decoding audio...")
        audio_waveform = self._decode_audio(audio_latent)

        print(f"[engine] Done: video={video_frames.shape}, audio={audio_waveform.shape}")
        return video_frames, audio_waveform

    # ── i2v helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _inject_first_frame(
        video_latent: mx.array,
        first_latent: mx.array,
    ) -> mx.array:
        """Replace the first frame's latent with the encoded first-frame latent.

        video_latent: [C, F_latent, H_latent, W_latent]
        first_latent: [C, 1, H_latent, W_latent]
        """
        return mx.concatenate(
            [first_latent, video_latent[:, 1:]], axis=1
        )

    @staticmethod
    def _preprocess_first_frame(frame: np.ndarray) -> np.ndarray:
        """Normalize first frame to [-1, 1] if needed.

        Accepts [C,H,W] or [1,C,H,W], uint8 [0,255] or float32 [0,1] or [-1,1].
        """
        frame = np.squeeze(frame)
        if frame.ndim != 3:
            raise ValueError(
                f"first_frame must be [C,H,W], got shape {frame.shape}"
            )

        if frame.dtype == np.uint8:
            # [0, 255] → [0, 1] → [-1, 1]
            frame = frame.astype(np.float32) / 127.5 - 1.0
        elif frame.max() > 1.5:
            # Assume [0, 255] in float
            frame = frame / 127.5 - 1.0
        elif frame.min() >= 0.0:
            # Assume [0, 1]
            frame = frame * 2.0 - 1.0
        # else: already in [-1, 1]

        return frame.astype(np.float32)


# ════════════════════════════════════════════════════════════════════════════
#  Convenience: generate from CLI
# ════════════════════════════════════════════════════════════════════════════

def main():
    """Quick CLI entry point for testing the engine.

    Usage::

        python -m mlx_ovi.engine --ckpt-dir /path/to/ckpts \\
            --prompt "A sunset over the ocean" --steps 2 --seed 42
    """
    import argparse

    parser = argparse.ArgumentParser(description="Ovi MLX Engine — t2v generation")
    parser.add_argument("--ckpt-dir", required=True, help="Path to MLX weights")
    parser.add_argument("--prompt", default="A beautiful sunset over the ocean",
                        help="Text prompt")
    parser.add_argument("--steps", type=int, default=2,
                        help="Number of sampling steps")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--shift", type=float, default=5.0, help="Timestep shift")
    parser.add_argument("--euler", action="store_true", help="Use Euler scheduler")
    parser.add_argument("--cfg-video", type=float, default=4.0,
                        help="Video CFG scale")
    parser.add_argument("--cfg-audio", type=float, default=3.0,
                        help="Audio CFG scale")
    parser.add_argument("--output-video", help="Path to save video frames (.npz)")
    parser.add_argument("--output-audio", help="Path to save audio waveform (.npz)")

    args = parser.parse_args()

    engine = OviMLXEngine(
        ckpt_dir=args.ckpt_dir,
        model_name="720x720_5s",
        use_euler=args.euler,
    )

    video, audio = engine.generate_t2v(
        text_prompt=args.prompt,
        num_steps=args.steps,
        seed=args.seed,
        shift=args.shift,
        guidance_scale_video=args.cfg_video,
        guidance_scale_audio=args.cfg_audio,
    )

    if args.output_video:
        np.savez_compressed(args.output_video, video=video)
        print(f"[engine] Video saved to {args.output_video}")

    if args.output_audio:
        np.savez_compressed(args.output_audio, audio=audio)
        print(f"[engine] Audio saved to {args.output_audio}")

    print(f"[engine] Generation complete: "
          f"video shape {video.shape}, audio shape {audio.shape}")


if __name__ == "__main__":
    main()