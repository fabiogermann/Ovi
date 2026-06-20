#!/usr/bin/env python3
"""Regenerate oracle using the scheduler's own computation."""
import numpy as np, os, sys
sys.path.insert(0, '/workspace/ovi-mlx')
from mlx_ovi.scheduler import FlowMatchEulerDiscreteScheduler

np.random.seed(42)

# Use the scheduler's own set_timesteps to get exact sigma schedule
s = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1.0)
s.set_timesteps(num_inference_steps=10, shift=5.0)

sample = np.random.randn(4, 8).astype(np.float32)
model_output = np.random.randn(4, 8).astype(np.float32)

result = s.step(model_output, s.timesteps[0], sample)

result_dict = {
    'inference_sigmas': s.sigmas,
    'timesteps_10': s.timesteps,
    'sample_input': sample,
    'model_output_input': model_output,
    'euler_prev_sample': result.prev_sample,
    'euler_dt': np.array([float(s.sigmas[1] - s.sigmas[0])], dtype=np.float32),
}
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'scheduler_oracle.npz')
np.savez(out, **result_dict)
print(f'Oracle regenerated at {out}')
print(f'sigmas[0]={s.sigmas[0]}, sigmas[-1]={s.sigmas[-1]}')