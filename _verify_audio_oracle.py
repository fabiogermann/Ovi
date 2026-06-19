#!/usr/bin/env python3
"""Verify oracle_audio_decode.npz: inspect keys, shapes, and self-consistency."""
import sys
import numpy as np

path = "/workspace/ovi-mlx/data/oracle_audio_decode.npz"
data = np.load(path, allow_pickle=False)

print("=== Oracle audio_decode.npz ===")
print(f"File: {path}")
print()

# Print all keys with shapes
print("Keys and shapes:")
for key in sorted(data.files):
    arr = data[key]
    if arr.dtype.kind == 'S':
        print(f"  {key:<45s} = {arr.item()}")
    elif arr.ndim == 0:
        print(f"  {key:<45s} = {arr.item()} (dtype={arr.dtype})")
    else:
        print(f"  {key:<45s} shape={arr.shape!s:<20s} dtype={arr.dtype}")

print()

# Sanity checks
seed = data["seed"].item()
print(f"Seed: {seed}")
assert seed == 42, f"Expected seed 42, got {seed}"

# Latent
latent = data["audio_decode/latent_input"]
print(f"\nLatent: shape={latent.shape}, min={latent.min():.4f}, max={latent.max():.4f}, std={latent.std():.4f}")
assert latent.shape[0] == 1, "Batch dim should be 1"
assert latent.shape[1] == 20, "Latent channels should be 20"

# Mel
mel = data["audio_decode/mel"]
print(f"Mel: shape={mel.shape}, min={mel.min():.4f}, max={mel.max():.4f}")
assert mel.shape[0] == 1
assert mel.shape[1] == 80, "Mel channels should be 80"

# Waveform
wav = data["audio_decode/waveform"]
print(f"Waveform: shape={wav.shape}, min={wav.min():.4f}, max={wav.max():.4f}")
assert wav.shape[0] == 1
assert wav.shape[1] == 1, "Waveform should be mono"

# VAE constants
dmean = data["audio_decode/vae/data_mean"]
dstd = data["audio_decode/vae/data_std"]
print(f"VAE data_mean: shape={dmean.shape}, first 3 = {dmean.ravel()[:3]}")
print(f"VAE data_std:  shape={dstd.shape}, first 3 = {dstd.ravel()[:3]}")
assert dmean.shape[0] == 1 and dmean.shape[1] == 80
assert dstd.shape[0] == 1 and dstd.shape[1] == 80

# Metadata
has_real = data["audio_decode/meta/has_real_weights"].item()
print(f"\nHas real weights: {has_real}")

tier = data["meta/tier"].item()
gate = data["meta/gate"].item()
print(f"Tier: {tier}, Gate: {gate}")
print(f"Source: {data['meta/source'].item()}")

# Waveform ratio
wav_len = data["audio_decode/meta/waveform_len"].item()
mel_len = data["audio_decode/meta/mel_len"].item()
print(f"\nLatent len: {data['audio_decode/meta/latent_len'].item()}")
print(f"Mel len: {mel_len}")
print(f"Waveform len: {wav_len}  (ratio to mel: {wav_len/mel_len:.0f}x)")

print("\n=== VERDICT: Oracle structure valid ===")