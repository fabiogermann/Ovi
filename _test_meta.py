#!/usr/bin/env python3
"""Quick test: can we create T5Encoder on meta device?"""
import os, sys
sys.path.insert(0, '/workspace/ovi-mlx')
import torch

# Monkey-patch CUDA
_real = getattr(torch.cuda, 'current_device', None)
def _cpu_device(): return 0
torch.cuda.current_device = _cpu_device

import time
import psutil

def mem_used():
    p = psutil.Process()
    return p.memory_info().rss / 1e9

print(f"Before import: {mem_used():.2f} GB")

print("Creating model on meta device...")
with torch.device('meta'):
    from ovi.modules.t5 import T5Encoder
    model = T5Encoder(
        vocab=256384, dim=4096, dim_attn=4096, dim_ffn=10240,
        num_heads=64, num_layers=24, num_buckets=32,
        shared_pos=False, dropout=0.1,
    )
print(f"After create: {mem_used():.2f} GB")
print(f"Params: {sum(p.numel() for p in model.parameters()):,}")
print("Done")