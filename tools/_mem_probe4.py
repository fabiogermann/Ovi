import os, sys, gc
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OVI_ROOT"] = "/workspace/ovi-mlx"
sys.path.insert(0, "/workspace/ovi-mlx")
import torch
torch.set_num_threads(2)

def cur_mb():
    with open("/sys/fs/cgroup/memory.current") as f:
        return int(f.read())/1e6

print("baseline MB", round(cur_mb(),1))
import tools.pt_fusion_oracle as fo
fo._ensure_cpu_attention()
from ovi.modules.fusion import FusionModel

# Build directly in bf16 to halve construction footprint (checkpoint is BF16).
torch.set_default_dtype(torch.bfloat16)
torch.manual_seed(42)
with torch.no_grad():
    fusion = FusionModel(video_config=fo._video_config(1), audio_config=fo._audio_config(1))
torch.set_default_dtype(torch.float32)
print("after bf16 build MB", round(cur_mb(),1))
n = sum(p.numel() for p in fusion.parameters())
print("params M:", round(n/1e6,1), "bf16 GB:", round(n*2/1e9,2))
# count fusion-injected keys to sanity check /10 + injection
sd = fusion.state_dict()
fk = [k for k in sd if "fusion" in k]
print("fusion keys:", len(fk), "total keys:", len(sd))
