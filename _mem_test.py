import sys, os, time
sys.path.insert(0, '/workspace/ovi-mlx')
import torch
torch.cuda.current_device = lambda: 0

# Patch
import ovi.modules.attention as attn_mod
import ovi.modules.model as model_mod
_real_cuda = getattr(torch.cuda, 'current_device', None)
def _cpu_device(): return 0
torch.cuda.current_device = _cpu_device
model_mod.flash_attention = lambda *a, **kw: attn_mod.attention(*a, **kw)
attn_mod.flash_attention = lambda *a, **kw: attn_mod.attention(*a, **kw)
if _real_cuda:
    torch.cuda.current_device = _real_cuda

from ovi.modules.model import WanModel

# Test: how much memory for 5-layer model?
import psutil
proc = psutil.Process()
def mem():
    return proc.memory_info().rss / 1024 / 1024

print(f"Before model: {mem():.0f} MB")
model = WanModel(
    model_type="ti2v", patch_size=[1, 2, 2], text_len=512, in_dim=48, dim=3072,
    ffn_dim=14336, freq_dim=256, text_dim=4096, out_dim=48, num_heads=24,
    num_layers=5, qk_norm=True, cross_attn_norm=True, eps=1e-6,
)
print(f"After model (fp32): {mem():.0f} MB")

# Count params
total = sum(p.numel() for p in model.parameters())
print(f"Params: {total/1e6:.1f}M")

# Cast to bf16
model = model.to(torch.bfloat16)
print(f"After cast (bf16): {mem():.0f} MB")

# Free
del model
print(f"After del: {mem():.0f} MB")

# Test with 30 layers
model30 = WanModel(
    model_type="ti2v", patch_size=[1, 2, 2], text_len=512, in_dim=48, dim=3072,
    ffn_dim=14336, freq_dim=256, text_dim=4096, out_dim=48, num_heads=24,
    num_layers=30, qk_norm=True, cross_attn_norm=True, eps=1e-6,
)
print(f"After 30-layer model (fp32): {mem():.0f} MB")
total30 = sum(p.numel() for p in model30.parameters())
print(f"Params: {total30/1e9:.1f}B")
model30 = model30.to(torch.bfloat16)
print(f"After cast 30-layer (bf16): {mem():.0f} MB")