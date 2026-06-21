"""mlx_ovi — native Apple MLX port of character-ai/Ovi (text/image → video+audio).

Package marker for the MLX re-implementation of the Ovi twin-tower fusion DiT
pipeline. The PyTorch repo at `/workspace/Ovi/ovi/` is the authoritative spec
and weight source; this package re-implements every module in `mlx.core` /
`mlx.nn`.

Reference brief: mlx_port_docs/Ovi_MLX_port_plan.md

Note: ``dit``, ``attention``, ``bigvgan``, and ``vae_decode`` require ``mlx.core``
(macOS Metal only). ``rope`` is pure numpy and importable everywhere.
"""
__version__ = "0.0.0.dev0"


def __getattr__(name: str):
    """Lazy imports so the package is importable without MLX (on Linux)."""
    if name == "WanModel":
        from .dit import WanModel; return WanModel
    if name == "WanAttentionBlock":
        from .dit import WanAttentionBlock; return WanAttentionBlock
    if name == "WanSelfAttention":
        from .dit import WanSelfAttention; return WanSelfAttention
    if name == "WanT2VCrossAttention":
        from .dit import WanT2VCrossAttention; return WanT2VCrossAttention
    if name == "WanLayerNorm":
        from .dit import WanLayerNorm; return WanLayerNorm
    if name == "WanRMSNorm":
        from .dit import WanRMSNorm; return WanRMSNorm
    if name == "ModulationAdd":
        from .dit import ModulationAdd; return ModulationAdd
    if name == "Head":
        from .dit import Head; return Head
    if name == "gelu_tanh":
        from .dit import gelu_tanh; return gelu_tanh
    if name == "sinusoidal_embedding_1d":
        from .dit import sinusoidal_embedding_1d; return sinusoidal_embedding_1d
    if name == "expand_timestep":
        from .dit import expand_timestep; return expand_timestep
    if name == "VideoPatchEmbed":
        from .dit import VideoPatchEmbed; return VideoPatchEmbed
    if name == "AudioPatchEmbed":
        from .dit import AudioPatchEmbed; return AudioPatchEmbed
    if name == "TextEmbed":
        from .dit import TextEmbed; return TextEmbed
    if name == "TimeEmbed":
        from .dit import TimeEmbed; return TimeEmbed
    if name == "rope_params":
        from .rope import rope_params; return rope_params
    if name == "build_video_freqs":
        from .rope import build_video_freqs; return build_video_freqs
    if name == "build_audio_freqs":
        from .rope import build_audio_freqs; return build_audio_freqs
    if name == "rope_apply":
        from .rope import rope_apply; return rope_apply
    if name == "rope_apply_3d":
        from .rope import rope_apply_3d; return rope_apply_3d
    if name == "rope_apply_1d":
        from .rope import rope_apply_1d; return rope_apply_1d
    if name == "mlx_rope_apply":
        from .rope import mlx_rope_apply; return mlx_rope_apply
    if name == "mlx_rope_apply_3d":
        from .rope import mlx_rope_apply_3d; return mlx_rope_apply_3d
    if name == "mlx_rope_apply_1d":
        from .rope import mlx_rope_apply_1d; return mlx_rope_apply_1d
    if name == "cross_check":
        from .rope import cross_check; return cross_check
    if name == "sdpa_attention":
        from .attention import sdpa_attention; return sdpa_attention
    # Audio decode (Phase 4)
    if name == "Snake":
        from .bigvgan import Snake; return Snake
    if name == "SnakeBeta":
        from .bigvgan import SnakeBeta; return SnakeBeta
    if name == "Activation1d":
        from .bigvgan import Activation1d; return Activation1d
    if name == "AMPBlock1":
        from .bigvgan import AMPBlock1; return AMPBlock1
    if name == "BigVGAN":
        from .bigvgan import BigVGAN; return BigVGAN
    if name == "bigvgan_from_config":
        from .bigvgan import bigvgan_from_config; return bigvgan_from_config
    if name == "VAE_16k":
        from .vae_decode import VAE_16k; return VAE_16k
    if name == "VAE":
        from .vae_decode import VAE; return VAE
    if name == "Decoder1D":
        from .vae_decode import Decoder1D; return Decoder1D
    if name == "wrapped_decode":
        from .vae_decode import wrapped_decode; return wrapped_decode
    # Schedulers (Phase 5)
    if name == "FlowUniPCMultistepScheduler":
        from .scheduler import FlowUniPCMultistepScheduler; return FlowUniPCMultistepScheduler
    if name == "FlowMatchEulerDiscreteScheduler":
        from .scheduler import FlowMatchEulerDiscreteScheduler; return FlowMatchEulerDiscreteScheduler
    if name == "get_sampling_sigmas":
        from .scheduler import get_sampling_sigmas; return get_sampling_sigmas
    if name == "time_shift":
        from .scheduler import time_shift; return time_shift
    # Quantization (Phase 6 — separate experiment, never during fidelity)
    if name == "quantize_dit_tower":
        from .quantize import quantize_dit_tower; return quantize_dit_tower
    if name == "dequantize_dit_tower":
        from .quantize import dequantize_dit_tower; return dequantize_dit_tower
    if name == "memory_report":
        from .quantize import memory_report; return memory_report
    if name == "QuantizedLinear":
        from .quantize import QuantizedLinear; return QuantizedLinear
    if name == "QuantizedConv1d":
        from .quantize import QuantizedConv1d; return QuantizedConv1d
    if name == "QuantizedConv3d":
        from .quantize import QuantizedConv3d; return QuantizedConv3d
    if name == "QuantizedState":
        from .quantize import QuantizedState; return QuantizedState
    raise AttributeError(f"module 'mlx_ovi' has no attribute {name!r}")
