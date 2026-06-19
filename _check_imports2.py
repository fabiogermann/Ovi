#!/usr/bin/env python3
"""Test Ovi MMAudio imports with full traceback."""
import sys, os, traceback
sys.path.insert(0, '/workspace/Ovi')

import torch
print(f"torch: {torch.__version__}, cuda available: {torch.cuda.is_available()}")

# Test VAE step by step
print("\n--- Testing VAE ---")
try:
    from ovi.modules.mmaudio.ext.autoencoder.vae import VAE, VAE_16k
    print("VAE: OK")
except Exception as e:
    traceback.print_exc()
    print(f"VAE: FAIL - {type(e).__name__}: {e}")

# Test what module causes the error
print("\n--- Tracing dependency chain ---")
# MMAudio __init__
try:
    import ovi.modules.mmaudio
    print("mmaudio: OK")
except Exception as e:
    traceback.print_exc()
    print(f"mmaudio __init__: FAIL - {type(e).__name__}: {e}")

# bigvgan __init__  
try:
    import ovi.modules.mmaudio.ext.bigvgan
    print("bigvgan __init__: OK")
except Exception as e:
    traceback.print_exc()
    print(f"bigvgan __init__: FAIL - {type(e).__name__}: {e}")

print("\nDone.")