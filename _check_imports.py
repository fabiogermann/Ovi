#!/usr/bin/env python3
import sys, os
sys.path.insert(0, '/workspace/Ovi')

# Test basic imports
import torch
print(f"torch: {torch.__version__}")

import numpy as np
print(f"numpy: {np.__version__}")

import safetensors
print("safetensors: OK")

# Test Ovi imports
try:
    from ovi.modules.mmaudio.ext.autoencoder.vae import VAE, VAE_16k, Decoder1D
    print("VAE import: OK")
except Exception as e:
    print(f"VAE import: FAIL - {e}")

try:
    from ovi.modules.mmaudio.ext.bigvgan.models import BigVGANVocoder
    print("BigVGANVocoder import: OK")
except Exception as e:
    print(f"BigVGANVocoder import: FAIL - {e}")

try:
    from ovi.modules.mmaudio.ext.bigvgan.bigvgan import BigVGAN
    print("BigVGAN (v1) import: OK")
except Exception as e:
    print(f"BigVGAN (v1) import: FAIL - {e}")

try:
    from ovi.modules.mmaudio.ext.bigvgan_v2.bigvgan import BigVGAN as BigVGANv2
    print("BigVGANv2 import: OK")
except Exception as e:
    print(f"BigVGANv2 import: FAIL - {e}")

# Check if checkpoints exist
paths = [
    "/workspace/ovi-mlx/ckpts/MMAudio/ext_weights/v1-16.pth",
    "/workspace/ovi-mlx/ckpts/MMAudio/ext_weights/best_netG.pt",
    "/workspace/Ovi/ovi/modules/mmaudio/ext/bigvgan/bigvgan_vocoder.yml",
]
for p in paths:
    print(f"Checkpoint {p}: {'EXISTS' if os.path.exists(p) else 'MISSING'}")

print("Done.")