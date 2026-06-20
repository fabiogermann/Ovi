import os, sys, gc
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OVI_ROOT"] = "/workspace/ovi-mlx"
sys.path.insert(0, "/workspace/ovi-mlx")
import torch
torch.set_num_threads(2)

def cur_mb():
    with open("/sys/fs/cgroup/memory.current") as f:
        return int(f.read())/1e6
def peak_mb():
    try:
        with open("/sys/fs/cgroup/memory.peak") as f:
            return int(f.read())/1e6
    except Exception:
        return -1

print("torch baseline MB", round(cur_mb(),1))
import tools.pt_fusion_oracle as fo
fo._ensure_cpu_attention()
print("after cpu-attn import MB", round(cur_mb(),1))

torch.manual_seed(42)
from ovi.modules.fusion import FusionModel
with torch.no_grad():
    fusion = FusionModel(video_config=fo._video_config(1), audio_config=fo._audio_config(1))
print("after build MB", round(cur_mb(),1), "peak", round(peak_mb(),1))
n = sum(p.numel() for p in fusion.parameters())
print("params M:", round(n/1e6,1), "fp32 GB:", round(n*4/1e9,2))
