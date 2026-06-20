import os, sys, gc
os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.path.insert(0, "/workspace/Ovi")
sys.path.insert(0, "/workspace/ovi-mlx")
import torch
torch.set_num_threads(2)

def cur_mb():
    with open("/sys/fs/cgroup/memory.current") as f:
        return int(f.read())/1e6

print("start MB", round(cur_mb(),1))
from ovi.modules.fusion import FusionModel
import tools.pt_fusion_oracle as fo
print("after import MB", round(cur_mb(),1))

torch.manual_seed(42)
with torch.no_grad():
    fusion = FusionModel(video_config=fo._video_config(1), audio_config=fo._audio_config(1))
    print("after build fp32 MB", round(cur_mb(),1))
    n = sum(p.numel() for p in fusion.parameters())
    print("params M:", round(n/1e6,1), "fp32 GB:", round(n*4/1e9,2))
    fusion = fusion.to(torch.bfloat16)
    gc.collect()
    print("after bf16 MB", round(cur_mb(),1))
