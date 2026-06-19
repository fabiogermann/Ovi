#!/usr/bin/env python3
"""Quick check of an oracle .npz file."""
import sys, os, numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else '/workspace/ovi-mlx/data/oracle_self_attn_only.npz'
print(f'File: {path}')
print(f'Size on disk: {os.path.getsize(path)/1024/1024:.1f} MB')
d = np.load(path, allow_pickle=True)
keys = sorted(d.keys())
print(f'Keys ({len(keys)}):')
total = 0
for k in keys:
    v = d[k]
    total += v.nbytes
    if v.dtype == object:
        print(f'  {k}: dtype=object, shape={v.shape}')
    elif v.ndim == 0:
        print(f'  {k}: {v}')
    else:
        print(f'  {k}: shape={v.shape}, dtype={v.dtype}, size={v.nbytes/1024:.1f} KB')
print(f'Total: {total/1024/1024:.1f} MB')
