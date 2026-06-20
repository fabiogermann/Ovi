#!/usr/bin/env python3
"""Download model.safetensors for the PT e2e reference dump."""
from huggingface_hub import hf_hub_download
import os, time, sys

print('Starting download of model.safetensors from chetwinlow1/Ovi...', flush=True)
start = time.time()
try:
    path = hf_hub_download(
        repo_id='chetwinlow1/Ovi',
        filename='model.safetensors',
        local_dir='/workspace/ovi-mlx/ckpts/Ovi',
        local_dir_use_symlinks=False,
        resume_download=True,
    )
    elapsed = time.time() - start
    size_mb = os.path.getsize(path) / 1e6
    print(f'OK: Downloaded to {path} ({size_mb:.0f} MB in {elapsed:.0f}s)', flush=True)
except Exception as e:
    print(f'FAILED: {e}', flush=True)
    sys.exit(1)