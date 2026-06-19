import sys, os, time
sys.path.insert(0, '/workspace/ovi-mlx')
import torch
torch.cuda.current_device = lambda: 0

# Monkey-patch BEFORE importing model modules
import ovi.modules.attention as attn_mod
_orig_flash = attn_mod.flash_attention
def _cpu_flash_attention(*args, **kwargs):
    """Redirect flash_attention to attention() for CPU fallback."""
    return attn_mod.attention(*args, **kwargs)
attn_mod.flash_attention = _cpu_flash_attention

from ovi.modules.model import WanAttentionBlock, rope_params

torch.manual_seed(42)
device = 'cpu'
f, h, w = 2, 4, 4
seq_len = f * h * w
print('Building block...', flush=True)
block = WanAttentionBlock(cross_attn_type='t2v_cross_attn', dim=3072, ffn_dim=14336, num_heads=24, window_size=(-1,-1), qk_norm=True, cross_attn_norm=True, eps=1e-6)
block = block.to(device).to(torch.bfloat16).eval()
print('block built', flush=True)

d6 = 128 // 6
freqs = torch.cat([rope_params(1024, 128 - 4*d6), rope_params(1024, 2*d6), rope_params(1024, 2*d6)], dim=1).to(torch.bfloat16)
grid_sizes = torch.tensor([[f, h, w]], dtype=torch.long)
seq_lens = torch.tensor([seq_len], dtype=torch.long)
x = torch.randn(1, seq_len + 4, 3072, dtype=torch.bfloat16)
e = torch.randn(1, seq_len + 4, 6, 3072, dtype=torch.bfloat16)
print('running self-attn...', flush=True)
t0 = time.time()
with torch.no_grad():
    e_chunks = block.modulation(e).chunk(6, dim=2)
    y = block.self_attn(block.norm1(x) * (1 + e_chunks[1].squeeze(2)) + e_chunks[0].squeeze(2), seq_lens, grid_sizes, freqs)
    x_sa = x + y * e_chunks[2].squeeze(2)
print(f'done in {time.time()-t0:.1f}s, shape={x_sa.shape}', flush=True)

# Also test full block forward with monkey-patch
print('running full block...', flush=True)
t0 = time.time()
context = torch.randn(1, 544, 3072, dtype=torch.bfloat16)
context_lens = torch.tensor([512], dtype=torch.long)
try:
    with torch.no_grad():
        y_full = block(x, e, seq_lens, grid_sizes, freqs, context, context_lens)
    print(f'full block done in {time.time()-t0:.1f}s, shape={y_full.shape}', flush=True)
except Exception as ex:
    print(f'full block FAILED: {ex}', flush=True)