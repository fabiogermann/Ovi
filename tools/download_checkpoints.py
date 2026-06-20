#!/usr/bin/env python3
"""Download all remaining checkpoints needed for PT e2e reference dump."""
from huggingface_hub import snapshot_download, hf_hub_download
import os, time
import sys

ckpt_dir = '/workspace/ovi-mlx/ckpts'

# 1. Wan2.2 VAE
print('Downloading Wan2.2_VAE.pth from Wan-AI/Wan2.2-TI2V-5B...', flush=True)
start = time.time()
try:
    path = hf_hub_download(
        repo_id='Wan-AI/Wan2.2-TI2V-5B',
        filename='Wan2.2_VAE.pth',
        local_dir=os.path.join(ckpt_dir, 'Wan2.2-TI2V-5B'),
    )
    size_mb = os.path.getsize(path) / 1e6
    print(f'OK: {path} ({size_mb:.0f} MB in {time.time()-start:.0f}s)', flush=True)
except Exception as e:
    print(f'FAILED: {e}', flush=True)
    sys.exit(1)

# 2. MMAudio (TOD VAE + BigVGAN)
print('Downloading MMAudio from hkchengrex/MMAudio...', flush=True)
start = time.time()
try:
    mm_dir = os.path.join(ckpt_dir, 'MMAudio', 'ext_weights')
    os.makedirs(mm_dir, exist_ok=True)
    for fname in ['v1-16.pth', 'best_netG.pt']:
        path = hf_hub_download(
            repo_id='hkchengrex/MMAudio',
            filename=fname,
            subfolder='ext_weights',
            local_dir=os.path.join(ckpt_dir, 'MMAudio'),
        )
        size_mb = os.path.getsize(path) / 1e6
        print(f'  {fname}: {size_mb:.0f} MB', flush=True)
    print(f'OK: MMAudio downloaded in {time.time()-start:.0f}s', flush=True)
except Exception as e:
    print(f'FAILED: {e}', flush=True)
    sys.exit(1)

print('All checkpoints downloaded successfully!', flush=True)