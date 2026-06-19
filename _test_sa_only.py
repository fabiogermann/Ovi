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
f, h, w = 4, 16, 16
seq_len = f * h * w  # 1024

# Build a block
block = WanAttentionBlock(
    cross_attn_type='t2v_cross_attn',
    dim=3072, ffn_dim=14336, num_heads=24,
    window_size=(-1, -1), qk_norm=True, cross_attn_norm=True, eps=1e-6,
).to(device).eval()
print("Block built")

# Freqs
d6 = 128 // 6
freqs = torch.cat([
    rope_params(1024, 128 - 4*d6),
    rope_params(1024, 2*d6),
    rope_params(1024, 2*d6),
], dim=1)

grid_sizes = torch.tensor([[f, h, w]], dtype=torch.long)
seq_lens = torch.tensor([seq_len], dtype=torch.long)
x = torch.randn(1, seq_len + 8, 3072)
e = torch.randn(1, seq_len + 8, 6, 3072, dtype=torch.bfloat16)
context = torch.randn(1, 544, 3072)
context_lens = torch.tensor([512], dtype=torch.long)

# Manual self-attn-only forward (matching WanAttentionBlock.forward logic)
from torch import amp

print("Running self-attn only...")
with torch.no_grad():
    e_chunks = block.modulation(e).chunk(6, dim=2)
    
    # Self-attention path exactly as in WanAttentionBlock.forward
    y = block.self_attn(
        block.norm1(x).bfloat16() * (1 + e_chunks[1].squeeze(2)) + e_chunks[0].squeeze(2),
        seq_lens, grid_sizes, freqs)
    x_sa = x + y * e_chunks[2].squeeze(2)
    
print(f"Self-attn output shape: {x_sa.shape}")
print(f"dtype: {x_sa.dtype}")
print("Self-attn works on CPU!")