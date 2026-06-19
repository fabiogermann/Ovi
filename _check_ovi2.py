import sys, os
sys.path.insert(0, "/workspace/ovi-mlx")

# Monkey-patch torch.cuda before any Ovi imports
import torch
_real_cuda_device = getattr(torch.cuda, "current_device", None)
def _cpu_device():
    return 0
torch.cuda.current_device = _cpu_device

# Now import
from ovi.modules.model import WanAttentionBlock, WanSelfAttention, WanModel, rope_params
print("WanAttentionBlock:", WanAttentionBlock)
print("WanModel:", WanModel)

# Restore
if _real_cuda_device is not None:
    torch.cuda.current_device = _real_cuda_device

# Check block forward signature
import inspect
print("\nWanAttentionBlock.forward signature:")
print(inspect.signature(WanAttentionBlock.forward))

# Check if model.safetensors exists
for p in ["/workspace/ovi-mlx/ckpts/Wan2.2-TI2V-5B/model.safetensors",
          "/workspace/Ovi/ckpts/Wan2.2-TI2V-5B/model.safetensors"]:
    print(f"{p}: {'EXISTS' if os.path.exists(p) else 'MISSING'}")

# Check what's inside the block
print("\n--- WanAttentionBlock.__init__ ---")
import inspect as _inspect
print(_inspect.getsource(WanAttentionBlock.__init__))

print("\n--- WanAttentionBlock.forward (first 60 lines) ---")
src = _inspect.getsource(WanAttentionBlock.forward)
lines = src.split('\n')
for l in lines[:80]:
    print(l)