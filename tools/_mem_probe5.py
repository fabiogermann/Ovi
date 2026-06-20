import os, sys, gc
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OVI_ROOT"] = "/workspace/ovi-mlx"
sys.path.insert(0, "/workspace/ovi-mlx")
import torch
torch.set_num_threads(2)
import numpy as np

def cur_mb():
    with open("/sys/fs/cgroup/memory.current") as f:
        return int(f.read())/1e6

import tools.pt_fusion_oracle as fo
fo._ensure_cpu_attention()
from ovi.modules.fusion import FusionModel

torch.set_default_dtype(torch.bfloat16)
torch.manual_seed(42)
with torch.no_grad():
    fusion = FusionModel(video_config=fo._video_config(1), audio_config=fo._audio_config(1))
torch.set_default_dtype(torch.float32)
fusion.use_sp = False
for blk in list(fusion.video_model.blocks)+list(fusion.audio_model.blocks):
    blk.self_attn.use_sp = False; blk.cross_attn.use_sp = False
fusion.eval()
print("built MB", round(cur_mb(),1))

f,h,w,al = 3,4,4,32
torch.manual_seed(43)
vid_raw = torch.randn(48, f, h*2, w*2).bfloat16()
audio_raw = torch.randn(al, 20).bfloat16()
t = torch.tensor([500], dtype=torch.long)
vid_text = torch.randn(512, 4096).bfloat16()
audio_text = torch.randn(512, 4096).bfloat16()

with torch.no_grad():
    vid, vid_e, vk = fusion.video_model.prepare_transformer_block_kwargs(x=[vid_raw], t=t, context=[vid_text], seq_len=f*h*w)
    audio, audio_e, ak = fusion.audio_model.prepare_transformer_block_kwargs(x=[audio_raw], t=t, context=[audio_text], seq_len=al)
    print("prep done MB", round(cur_mb(),1), "vid", tuple(vid.shape), "audio", tuple(audio.shape), "vid_e", tuple(vk['e'].shape))
    merged = fusion.merge_kwargs(vk, ak)
    audio_in = audio.clone()
    vid_out, audio_out = fusion.single_fusion_block_forward(
        vid_block=fusion.video_model.blocks[0], audio_block=fusion.audio_model.blocks[0],
        vid=vid, audio=audio, **merged)
    changed = not torch.equal(audio_in, audio_out)
print("fwd done MB", round(cur_mb(),1), "vid_out", tuple(vid_out.shape), "audio_out", tuple(audio_out.shape), "og_changed", changed)
print("finite vid", bool(torch.isfinite(vid_out).all()), "finite audio", bool(torch.isfinite(audio_out).all()))
