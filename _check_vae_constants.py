#!/usr/bin/env python3
"""Verify VAE constants from the PT source match the oracle dump."""
import sys
import numpy as np

# Import the PT VAE constant definitions
sys.path.insert(0, '/workspace/Ovi')
import torch
_real = getattr(torch.cuda, 'current_device', None)
torch.cuda.current_device = lambda: 0

from ovi.modules.mmaudio.ext.autoencoder.vae import DATA_MEAN_80D, DATA_STD_80D
if _real is not None:
    torch.cuda.current_device = _real

pt_src_mean = np.array(DATA_MEAN_80D, dtype=np.float32)
pt_src_std = np.array(DATA_STD_80D, dtype=np.float32)

# Load oracle
oracle = np.load("/workspace/ovi-mlx/data/oracle_audio_decode.npz")
oracle_mean = oracle["audio_decode/vae/data_mean"].ravel()
oracle_std = oracle["audio_decode/vae/data_std"].ravel()

print("=== VAE constant parity check ===")
print(f"PT src  mean[:5]: {pt_src_mean[:5]}")
print(f"Oracle  mean[:5]: {oracle_mean[:5]}")
print(f"PT src  std[:5]:  {pt_src_std[:5]}")
print(f"Oracle  std[:5]:  {oracle_std[:5]}")

mean_mae = np.max(np.abs(pt_src_mean - oracle_mean))
std_mae = np.max(np.abs(pt_src_std - oracle_std))
print(f"\nMean max_abs_err: {mean_mae:.6e}")
print(f"Std  max_abs_err: {std_mae:.6e}")

if mean_mae < 1e-6 and std_mae < 1e-6:
    print("\nPASS: Constants match!")
else:
    print("\nFAIL: Constants differ!")
