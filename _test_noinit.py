#!/usr/bin/env python3
"""Test: create T5Encoder skipping init_weights to avoid OOM."""
import os, sys
sys.path.insert(0, '/workspace/ovi-mlx')
import torch
import psutil

# Monkey-patch CUDA
_real = getattr(torch.cuda, 'current_device', None)
def _cpu_device(): return 0
torch.cuda.current_device = _cpu_device

def mem():
    return psutil.Process().memory_info().rss / 1e9

print(f"Before import: {mem():.2f} GB")

# Patch init_weights before import
import ovi.modules.t5 as t5_mod
_orig_init_weights = t5_mod.init_weights
t5_mod.init_weights = lambda m: None  # no-op

print(f"After import (init_weights patched): {mem():.2f} GB")

from ovi.modules.t5 import T5Encoder

print("Creating model with bf16 dtype...")
model = T5Encoder(
    vocab=256384, dim=4096, dim_attn=4096, dim_ffn=10240,
    num_heads=64, num_layers=24, num_buckets=32,
    shared_pos=False, dropout=0.1,
)
# Force to bf16 to reduce memory
model = model.to(dtype=torch.bfloat16)
print(f"After create (bf16): {mem():.2f} GB")
print(f"Params: {sum(p.numel() for p in model.parameters()):,}")

print("Loading weights...")
state = torch.load(
    "/workspace/ovi-mlx/ckpts/Wan2.2-TI2V-5B/models_t5_umt5-xxl-enc-bf16.pth",
    map_location="cpu", mmap=True)
print(f"After load state dict: {mem():.2f} GB")
model.load_state_dict(state, strict=True)
del state
print(f"After load_state_dict: {mem():.2f} GB")
print("Done - model ready")