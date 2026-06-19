import sys, os, time, psutil
sys.path.insert(0, '/workspace/ovi-mlx')
import torch
torch.cuda.current_device = lambda: 0

# Patch
import ovi.modules.attention as attn_mod
import ovi.modules.model as model_mod
model_mod.flash_attention = lambda *a, **kw: attn_mod.attention(*a, **kw)
attn_mod.flash_attention = lambda *a, **kw: attn_mod.attention(*a, **kw)

from ovi.modules.model import WanAttentionBlock

proc = psutil.Process()
def mem():
    return proc.memory_info().rss / 1024 / 1024

m0 = mem()
print(f"After imports: {m0:.0f} MB")

# Just one block
block = WanAttentionBlock(
    cross_attn_type='t2v_cross_attn', dim=3072, ffn_dim=14336, num_heads=24,
    window_size=(-1, -1), qk_norm=True, cross_attn_norm=True, eps=1e-6,
)
m1 = mem()
print(f"After 1 block (fp32): {m1:.0f} MB (+{m1-m0:.0f} MB)")
total = sum(p.numel() for p in block.parameters())
print(f"Block params: {total/1e6:.1f}M")

block = block.to(torch.bfloat16)
m2 = mem()
print(f"After cast to bf16: {m2:.0f} MB (+{m2-m1:.0f} MB)")

# Build 2 blocks and test
del block
m3 = mem()
print(f"After del: {m3:.0f} MB")

# Now try building 30 blocks one at a time
print("\nBuilding 30 blocks one at a time...")
blocks = []
for i in range(30):
    b = WanAttentionBlock(
        cross_attn_type='t2v_cross_attn', dim=3072, ffn_dim=14336, num_heads=24,
        window_size=(-1, -1), qk_norm=True, cross_attn_norm=True, eps=1e-6,
    ).to(torch.bfloat16)
    blocks.append(b)
    if (i+1) % 10 == 0:
        m = mem()
        print(f"  {i+1} blocks: {m:.0f} MB ({(m-m3)/(i+1):.0f} MB/block)")

m4 = mem()
print(f"30 blocks total: {m4:.0f} MB (+{m4-m3:.0f} MB)")
print(f"Per block: {(m4-m3)/30:.0f} MB")