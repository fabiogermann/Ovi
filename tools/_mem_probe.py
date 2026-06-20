import os, sys, resource, gc
os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.path.insert(0, "/workspace/Ovi")
sys.path.insert(0, "/workspace/ovi-mlx")
import torch
torch.set_num_threads(2)

def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # MB on Linux (KB)

print("start rss MB", rss())
import importlib
fo = importlib.import_module("tools.pt_fusion_oracle")
fo._ensure_cpu_attention()
print("after import rss MB", rss())
fusion, ws = fo._build_fusion(num_layers=1, seed=42, ckpt_path=None)
print("after build rss MB", rss(), ws)
n = sum(p.numel() for p in fusion.parameters())
print("params (M):", n/1e6)
gc.collect()
