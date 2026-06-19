#!/usr/bin/env python3
"""Smoke test for WanAttentionBlock implementation."""

import numpy as np
import mlx.core as mx

from mlx_ovi.dit import (WanAttentionBlock, WanSelfAttention,
                          WanT2VCrossAttention, WanLayerNorm,
                          WanRMSNorm, ModulationAdd, gelu_tanh)
from mlx_ovi.attention import sdpa_attention
from mlx_ovi.rope import (mlx_rope_apply, mlx_rope_apply_3d,
                           mlx_rope_apply_1d, build_video_freqs,
                           build_audio_freqs)

print("All imports OK")

# Build a WanAttentionBlock
block = WanAttentionBlock(dim=3072, ffn_dim=14336, num_heads=24,
                          qk_norm=True, cross_attn_norm=True, eps=1e-6)
print("Block created OK")

# Build video freqs
video_cos, video_sin = build_video_freqs()
print(f"Video freqs shape: {video_cos.shape}")

# Create dummy inputs (CPU-friendly small sizes)
B = 1
f, h, w = 2, 4, 4   # 32 tokens
L = f * h * w + 8    # padded to 40
dim = 3072

x = mx.random.normal((B, L, dim))
e = mx.random.normal((B, L, 6, dim)).astype(mx.bfloat16)
seq_lens = mx.array([f * h * w], dtype=mx.int64)
grid_sizes = mx.array([[f, h, w]], dtype=mx.int64)

text_len = 64
context = mx.random.normal((B, text_len + 8, dim))
context_lens = mx.array([text_len], dtype=mx.int64)

# Convert freqs to mlx arrays
freqs_video = (mx.array(video_cos), mx.array(video_sin))

print(f"x: {x.shape}, e: {e.shape}, context: {context.shape}")
print("Running forward pass...")

out = block(x, e, seq_lens, grid_sizes, freqs_video, context, context_lens)
print(f"Output shape: {out.shape}")
print(f"Expected: [{B}, {L}, {dim}]")
assert out.shape == (B, L, dim), f"Shape mismatch: {out.shape} != ({B}, {L}, {dim})"
print("Shape check PASSED")

# Test audio mode
print("\nTesting audio mode...")
la = 48
La = la + 8
x_a = mx.random.normal((B, La, dim))
e_a = mx.random.normal((B, La, 6, dim)).astype(mx.bfloat16)
seq_lens_a = mx.array([la], dtype=mx.int64)
grid_sizes_a = mx.array([[la]], dtype=mx.int64)
audio_cos, audio_sin = build_audio_freqs()
freqs_audio = (mx.array(audio_cos), mx.array(audio_sin))
out_a = block(x_a, e_a, seq_lens_a, grid_sizes_a, freqs_audio, context, context_lens)
assert out_a.shape == (B, La, dim), f"Audio shape mismatch: {out_a.shape} != ({B}, {La}, {dim})"
print(f"Audio output shape: {out_a.shape}")
print("Audio mode PASSED")

# Test WanLayerNorm forced bf16
print("\nTesting norms...")
ln = WanLayerNorm(128, eps=1e-6)
x_norm_test = mx.random.normal((1, 10, 128))
out_ln = ln(x_norm_test)
assert out_ln.shape == x_norm_test.shape, f"LayerNorm shape: {out_ln.shape}"
print(f"WanLayerNorm OK, shape: {out_ln.shape}")

rms = WanRMSNorm(128, eps=1e-6)
out_rms = rms(x_norm_test)
assert out_rms.shape == x_norm_test.shape, f"RMSNorm shape: {out_rms.shape}"
print(f"WanRMSNorm OK, shape: {out_rms.shape}")

# Test ModulationAdd
mod = ModulationAdd(dim=128, num=6)
e_mod_test = mx.random.normal((1, 10, 6, 128))
out_mod = mod(e_mod_test)
assert out_mod.shape == e_mod_test.shape
print(f"ModulationAdd OK, shape: {out_mod.shape}")

print("\n=== ALL SMOKE TESTS PASSED ===")
