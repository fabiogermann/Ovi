import sys, os
sys.path.insert(0, "/workspace/Ovi")
sys.path.insert(0, "/workspace/ovi-mlx")
# Check Ovi module
from ovi.modules.model import WanAttentionBlock, WanSelfAttention, WanModel, rope_params
print("WanAttentionBlock:", WanAttentionBlock)
print("WanModel:", WanModel)

# Check block forward signature
import inspect
print("\nWanAttentionBlock.forward signature:")
print(inspect.signature(WanAttentionBlock.forward))

# Check WanSelfAttention
print("\nWanSelfAttention.forward signature:")
print(inspect.signature(WanSelfAttention.forward))

# Check if model.safetensors exists
for p in ["/workspace/ovi-mlx/ckpts/Wan2.2-TI2V-5B/model.safetensors",
          "/workspace/Ovi/ckpts/Wan2.2-TI2V-5B/model.safetensors"]:
    print(f"{p}: {'EXISTS' if os.path.exists(p) else 'MISSING'}")