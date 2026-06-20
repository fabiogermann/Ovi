import sys, time
sys.path.insert(0, '/workspace/Ovi')
import torch
torch.cuda.current_device = lambda: 0
torch.cuda.is_available = lambda: False

print("importing ovi with CUDA patched...", flush=True)
t0 = time.time()
import ovi.modules.attention as attn_mod
import ovi.modules.model as model_mod
model_mod.flash_attention = attn_mod.attention
attn_mod.flash_attention = attn_mod.attention
from ovi.modules.model import WanModel
print(f"ovi import OK in {time.time()-t0:.1f}s", flush=True)