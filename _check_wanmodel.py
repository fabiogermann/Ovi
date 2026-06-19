import sys, os
sys.path.insert(0, '/workspace/ovi-mlx')
import torch
torch.cuda.current_device = lambda: 0

import ovi.modules.attention as attn_mod
import ovi.modules.model as model_mod
model_mod.flash_attention = lambda *a, **kw: attn_mod.attention(*a, **kw)
attn_mod.flash_attention = lambda *a, **kw: attn_mod.attention(*a, **kw)

from ovi.modules.model import WanModel
import inspect

m = WanModel(
    model_type="ti2v", patch_size=[1, 2, 2], text_len=512, in_dim=48, dim=3072,
    ffn_dim=14336, freq_dim=256, text_dim=4096, out_dim=48, num_heads=24,
    num_layers=1, qk_norm=True, cross_attn_norm=True, eps=1e-6,
)

# Check time_embedding
print("type(time_embedding):", type(m.time_embedding))
print("time_embedding:", m.time_embedding)

# Check if there's a time_projection
print("\ntime_projection:", getattr(m, 'time_projection', 'NOT FOUND'))

# Check prepare_transformer_block_kwargs signature
print("\nprepare_transformer_block_kwargs:")
sig = inspect.signature(m.prepare_transformer_block_kwargs)
print(sig)

# Try calling time_embedding
te = torch.zeros(1, 512, 256, dtype=torch.bfloat16)
result = m.time_embedding(te)
print(f"\ntime_embedding returns: type={type(result)}")
if isinstance(result, tuple):
    print(f"  tuple len={len(result)}")
    for i, r in enumerate(result):
        print(f"  [{i}] shape={r.shape}, dtype={r.dtype}")
else:
    print(f"  shape={result.shape}, dtype={result.dtype}")

# Check if head takes (x, e) 
print("\nHead signature:")
sig2 = inspect.signature(m.head.forward)
print(sig2)
