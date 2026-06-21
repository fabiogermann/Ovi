#!/usr/bin/env python3
"""Small-scale e2e PT reference dump - video tower, 1 Euler step.

Proves the Ovi pipeline runs end-to-end off-Apple on CPU.
Full 720x720_5s Tier-3 ref is Mac/Metal only (documented in mlx_port_docs/).

Output: oracle_dumps/e2e_smallscale_seed0.npz
"""
import gc, os, sys, time
import numpy as np
import torch
import safetensors

torch.cuda.current_device = lambda: 0
torch.cuda.is_available = lambda: False
sys.path.insert(0, '/workspace/Ovi')

import ovi.modules.attention as attn_mod
import ovi.modules.model as model_mod
model_mod.flash_attention = attn_mod.attention
attn_mod.flash_attention = attn_mod.attention

CKPT = '/workspace/ovi-mlx/ckpts/Ovi/model.safetensors'
OUT = '/workspace/ovi-mlx/oracle_dumps/e2e_smallscale_seed0.npz'
SEED = 0
FRAMES, FH, FW = 1, 64, 64
HL, WL = FH // 16, FW // 16   # 4, 4  (VAE spatial scale = 16)

t0 = time.time()
sys.stdout.write("START smallscale e2e dump\n"); sys.stdout.flush()

from ovi.modules.model import WanModel
with torch.device('meta'):
    vt = WanModel(model_type='t2v', in_dim=48, out_dim=48, patch_size=(1,2,2),
                  dim=3072, num_heads=24, num_layers=30, ffn_dim=14336,
                  freq_dim=256, text_len=512, text_dim=4096,
                  qk_norm=True, cross_attn_norm=True, eps=1e-6)

sys.stdout.write("LOADING weights\n"); sys.stdout.flush()
vs = {}
with safetensors.safe_open(CKPT, framework="pt", device="cpu") as sf:
    for k in sf.keys():
        if k.startswith('video_model.'):
            vs[k[12:]] = sf.get_tensor(k)
vt.load_state_dict(vs, strict=False, assign=True)
del vs; gc.collect()
vt = vt.to(dtype=torch.bfloat16).eval()
for p in vt.parameters():
    p.requires_grad_(False)
vt.set_rope_params()
sys.stdout.write("  loaded %.1fGB\n" % (sum(p.numel() for p in vt.parameters())*2/1e9)); sys.stdout.flush()

from diffusers import FlowMatchEulerDiscreteScheduler
sched = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=5.0)
sched.set_timesteps(num_inference_steps=1)

torch.manual_seed(SEED)
vl_initial = torch.randn(48, FRAMES, HL, WL, dtype=torch.bfloat16)
vl = vl_initial.clone()
tc = torch.zeros(512, 4096, dtype=torch.bfloat16)

def tnp(t):
    if t.dtype == torch.bfloat16:
        t = t.float()
    return t.detach().cpu().numpy()

res = {}
res['config/seed'] = np.int64(SEED)
res['config/frames'] = np.int32(FRAMES)
res['config/frame_h'] = np.int32(FH)
res['config/frame_w'] = np.int32(FW)
res['config/latent_h'] = np.int32(HL)
res['config/latent_w'] = np.int32(HL)
res['config/num_steps'] = np.int32(1)
res['config/shift'] = np.float32(5.0)
res['config/vae_spatial_scale'] = np.int32(16)
res['latent/initial'] = tnp(vl_initial)

sys.stdout.write("FWD 1-step Euler\n"); sys.stdout.flush()
t1 = time.time()
with torch.no_grad():
    tv = sched.timesteps[0]
    tvf = float(tv)
    vo = vt(x=[vl], t=torch.tensor([tvf]), context=[tc], seq_len=16)
    vu = vo[0]  # [48, 1, 4, 4]
    res['latent/step0_unpatchified'] = tnp(vu)

    out = sched.step(vu.unsqueeze(0), tv, vl.unsqueeze(0), return_dict=True)
    vl_final = out.prev_sample[0]
    res['latent/final'] = tnp(vl_final)

sys.stdout.write("  done in %.1fs\n" % (time.time()-t1)); sys.stdout.flush()

res['meta/tier'] = np.int32(3)
res['meta/note'] = np.bytes_("Small-scale e2e proof: 1 frame 64x64, 1 Euler step, video-only. Full 720x720_5s ref is Mac/Metal only.")
res['meta/timestamp'] = np.bytes_(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))

os.makedirs(os.path.dirname(OUT), exist_ok=True)
np.savez_compressed(OUT, **res)
sys.stdout.write("SAVED %d arrays (%.0f bytes) to %s\n" % (len(res), os.path.getsize(OUT), OUT)); sys.stdout.flush()
sys.stdout.write("DONE in %.1fs\n" % (time.time()-t0)); sys.stdout.flush()