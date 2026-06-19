import sys, os
sys.path.insert(0, "/workspace/ovi-mlx")

import torch
_real_cuda_device = getattr(torch.cuda, "current_device", None)
def _cpu_device():
    return 0
torch.cuda.current_device = _cpu_device

from ovi.modules.model import WanAttentionBlock, WanSelfAttention, rope_params
if _real_cuda_device is not None:
    torch.cuda.current_device = _real_cuda_device

# Test if autocast works on CPU
import numpy as np
torch.manual_seed(42)

device = "cpu"
d = 128
B, n = 1, 24
f, h, w = 4, 8, 8
seq_len = f * h * w

# Build a block
block = WanAttentionBlock(
    cross_attn_type='t2v_cross_attn',
    dim=3072, ffn_dim=14336, num_heads=24,
    window_size=(-1, -1), qk_norm=True, cross_attn_norm=True, eps=1e-6,
).to(device).eval()

# Test inputs
d6 = d // 6
freqs = torch.cat([
    rope_params(1024, d - 4*d6),
    rope_params(1024, 2*d6),
    rope_params(1024, 2*d6),
], dim=1)

grid_sizes = torch.tensor([[f, h, w]], dtype=torch.long)
seq_lens = torch.tensor([seq_len], dtype=torch.long)
x = torch.randn(B, seq_len + 8, 3072)
e = torch.randn(B, seq_len + 8, 6, 3072, dtype=torch.bfloat16)
context = torch.randn(B, 512 + 32, 3072)
context_lens = torch.tensor([512], dtype=torch.long)

try:
    with torch.no_grad():
        y = block(x, e, seq_lens, grid_sizes, freqs, context, context_lens)
    print(f"Block forward worked! Output shape: {y.shape}")
except Exception as ex:
    print(f"Block forward FAILED: {ex}")
    import traceback
    traceback.print_exc()