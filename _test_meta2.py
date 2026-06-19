#!/usr/bin/env python3
"""Test: create T5Encoder on meta device with patched init_weights."""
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

print(f"Before: {mem():.2f} GB")

# Patch init_weights
import ovi.modules.t5 as t5_mod
_orig = t5_mod.init_weights
t5_mod.init_weights = lambda m: None

print(f"After import: {mem():.2f} GB")

from ovi.modules.t5 import T5Encoder

print("Creating model on meta device...")
with torch.device('meta'):
    model = T5Encoder(
        vocab=256384, dim=4096, dim_attn=4096, dim_ffn=10240,
        num_heads=64, num_layers=24, num_buckets=32,
        shared_pos=False, dropout=0.1,
    )
print(f"After meta create: {mem():.2f} GB")
print(f"Params (meta): {sum(p.numel() for p in model.parameters()):,}")

print("Loading weights...")
state = torch.load(
    "/workspace/ovi-mlx/ckpts/Wan2.2-TI2V-5B/models_t5_umt5-xxl-enc-bf16.pth",
    map_location="cpu", mmap=True)
print(f"After load state dict: {mem():.2f} GB")
model.load_state_dict(state, strict=True, assign=True)
del state
print(f"After load_state_dict: {mem():.2f} GB")
model = model.to(dtype=torch.bfloat16)
print(f"After to bf16: {mem():.2f} GB")
print("Done")