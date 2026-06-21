"""Minimal SDPA test on CPU to check if bf16 SDPA works."""
import torch
import time

# Test 1: Small SDPA
q = torch.randn(1, 24, 16, 128, dtype=torch.bfloat16)
k = torch.randn(1, 24, 16, 128, dtype=torch.bfloat16)
v = torch.randn(1, 24, 16, 128, dtype=torch.bfloat16)

t0 = time.time()
for _ in range(100):
    out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
print(f"SDPA bf16 16tok x100: {time.time()-t0:.3f}s", flush=True)
print(f"Output shape: {out.shape}", flush=True)

# Test 2: Larger SDPA  
q2 = torch.randn(1, 24, 500, 128, dtype=torch.bfloat16)
k2 = torch.randn(1, 24, 500, 128, dtype=torch.bfloat16)
v2 = torch.randn(1, 24, 500, 128, dtype=torch.bfloat16)

t0 = time.time()
out2 = torch.nn.functional.scaled_dot_product_attention(q2, k2, v2)
print(f"SDPA bf16 500tok: {time.time()-t0:.3f}s", flush=True)

print("SDPA works fine on CPU", flush=True)