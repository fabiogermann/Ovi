#!/usr/bin/env python3
"""Quick test: import T5Encoder directly without ovi/__init__.py chain."""
import os, sys
sys.path.insert(0, '/workspace/ovi-mlx')
import torch

# Monkey-patch CUDA
_real = getattr(torch.cuda, 'current_device', None)
def _cpu_device(): return 0
torch.cuda.current_device = _cpu_device

import psutil, time

def mem():
    return psutil.Process().memory_info().rss / 1e9

print(f"Before import: {mem():.2f} GB")

# Direct import — bypass ovi/__init__.py
import importlib
spec = importlib.util.spec_from_file_location(
    "t5_mod", "/workspace/ovi-mlx/ovi/modules/t5.py")
t5_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t5_mod)

print(f"After import: {mem():.2f} GB")
T5Encoder = t5_mod.T5Encoder
print(f"T5Encoder class obtained")

print("Creating model...")
model = T5Encoder(
    vocab=256384, dim=4096, dim_attn=4096, dim_ffn=10240,
    num_heads=64, num_layers=24, num_buckets=32,
    shared_pos=False, dropout=0.1,
)
print(f"After create: {mem():.2f} GB")
print(f"Params: {sum(p.numel() for p in model.parameters()):,}")
print("Loading weights...")
state = torch.load(
    "/workspace/ovi-mlx/ckpts/Wan2.2-TI2V-5B/models_t5_umt5-xxl-enc-bf16.pth",
    map_location="cpu", mmap=True)
model.load_state_dict(state, strict=True)
del state
print(f"After load: {mem():.2f} GB")
print("Done")