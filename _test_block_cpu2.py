import sys, os
sys.path.insert(0, "/workspace/ovi-mlx")

import torch
_real_cuda_device = getattr(torch.cuda, "current_device", None)
def _cpu_device():
    return 0
torch.cuda.current_device = _cpu_device

from ovi.modules.model import WanAttentionBlock, rope_params
if _real_cuda_device is not None:
    torch.cuda.current_device = _real_cuda_device

import numpy as np
torch.manual_seed(42)

device = "cpu"
d = 128
f, h, w = 2, 4, 4
seq_len = f * h * w  # 32

# Build a block
print("Building block...")
block = WanAttentionBlock(
    cross_attn_type='t2v_cross_attn',
    dim=3072, ffn_dim=14336, num_heads=24,
    window_size=(-1, -1), qk_norm=True, cross_attn_norm=True, eps=1e-6,
).to(device).eval()
print("Block built, warming up...")

# Minimal test inputs
d6 = d // 6
freqs = torch.cat([
    rope_params(1024, d - 4*d6),
    rope_params(1024, 2*d6),
    rope_params(1024, 2*d6),
], dim=1)

grid_sizes = torch.tensor([[f, h, w]], dtype=torch.long)
seq_lens = torch.tensor([seq_len], dtype=torch.long)
x = torch.randn(1, seq_len + 4, 3072)
e = torch.randn(1, seq_len + 4, 6, 3072, dtype=torch.bfloat16)
context = torch.randn(1, 544, 3072)
context_lens = torch.tensor([512], dtype=torch.long)

print("Running forward...")
import time
start = time.time()
try:
    with torch.no_grad():
        y = block(x, e, seq_lens, grid_sizes, freqs, context, context_lens)
    elapsed = time.time() - start
    print(f"Block forward worked! Shape: {y.shape}, time: {elapsed:.1f}s")
except Exception as ex:
    elapsed = time.time() - start
    print(f"Block forward FAILED after {elapsed:.1f}s: {ex}")