"""End-to-end UniPC numerics sanity: 4-step sampling with random model output.

Compares MLX UniPC vs PT UniPC on the same fixed model_output sequence
(deterministic numpy), ensuring the predictor/corrector kernel matches.
"""
import sys
sys.path.insert(0, '/workspace/Ovi')
sys.path.insert(0, '/workspace/ovi-mlx')

import numpy as np
import torch

from ovi.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler as PTUni
from mlx_ovi.scheduler import FlowUniPCMultistepScheduler as MXUni

np.random.seed(0)

N_STEPS = int(__import__("os").environ.get("STEPS", "4"))
SHIFT = float(__import__("os").environ.get("SHIFT", "5.0"))

pt = PTUni(num_train_timesteps=1000, shift=1, use_dynamic_shifting=False)
pt.set_timesteps(N_STEPS, device='cpu', shift=SHIFT)

mx = MXUni(num_train_timesteps=1000, shift=1.0)
mx.set_timesteps(N_STEPS, shift=SHIFT)

# Deterministic latent + model outputs
sample = np.random.randn(2, 4).astype(np.float32)
mo_seq = [np.random.randn(2, 4).astype(np.float32) for _ in range(N_STEPS)]

# PT path
pt_sample = torch.from_numpy(sample.copy())
mx_sample = sample.copy()

deltas = []
for i, t_pt in enumerate(pt.timesteps):
    mo_pt = torch.from_numpy(mo_seq[i].copy())
    t_pt_scalar = t_pt
    pt_sample = pt.step(mo_pt, t_pt_scalar, pt_sample, return_dict=False)[0]

    t_mx = float(mx.timesteps[i])
    mo_mx = mo_seq[i].copy()
    mx_sample = mx.step(mo_mx, t_mx, mx_sample, return_dict=False)[0]

    diff = np.max(np.abs(pt_sample.numpy() - mx_sample))
    deltas.append(diff)
    print(f"step {i}: pt_t={float(t_pt):.4f} mx_t={float(t_mx):.4f}  max_abs={diff:.3e}")

print()
print("final max_abs_err:", max(deltas))
