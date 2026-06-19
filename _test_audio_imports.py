#!/usr/bin/env python3
"""Test Ovi MMAudio imports with monkey-patching."""
import sys
sys.path.insert(0, '/workspace/Ovi')

import torch
print(f"torch: {torch.__version__}")

# Monkey-patch BEFORE any ovi import
_real_cuda = getattr(torch.cuda, "current_device", None)
torch.cuda.current_device = lambda: 0

try:
    from ovi.modules.mmaudio.ext.autoencoder.vae import VAE_16k
    print("VAE_16k import: OK")
    vae = VAE_16k()
    print(f"VAE created: {sum(p.numel() for p in vae.parameters()):,} params")
except Exception as e:
    import traceback
    traceback.print_exc()
    print(f"VAE_16k import: FAIL - {e}")

try:
    from ovi.modules.mmaudio.ext.bigvgan.models import BigVGANVocoder
    print("BigVGANVocoder import: OK")
    from omegaconf import OmegaConf
    cfg = OmegaConf.load("/workspace/Ovi/ovi/modules/mmaudio/ext/bigvgan/bigvgan_vocoder.yml")
    bv = BigVGANVocoder(cfg)
    print(f"BigVGAN created: {sum(p.numel() for p in bv.parameters()):,} params")
except Exception as e:
    import traceback
    traceback.print_exc()
    print(f"BigVGANVocoder import: FAIL - {e}")

# Restore
if _real_cuda is not None:
    torch.cuda.current_device = _real_cuda
print("Done.")