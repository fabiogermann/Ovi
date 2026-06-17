"""Quick smoke test for mlx_ovi/rope.py"""
import numpy as np
from mlx_ovi.rope import (
    rope_params, build_video_freqs, build_audio_freqs,
    rope_apply_3d, rope_apply_1d, rope_apply, _check_band_split,
)

print('Import OK — band split assertion passed')

# Shape tests
vc, vs = build_video_freqs()
ac, a_s = build_audio_freqs()
print(f'Video freqs: cos={vc.shape}, sin={vs.shape}')
print(f'Audio freqs: cos={ac.shape}, sin={a_s.shape}')
assert vc.shape == (1024, 64), f'Expected (1024, 64), got {vc.shape}'
assert ac.shape == (1024, 22), f'Expected (1024, 22), got {ac.shape}'
print('Shape checks passed')

# 3D RoPE test
rng = np.random.RandomState(0)
B, n, d = 1, 24, 128
f, h, w = 8, 8, 8
grid_3d = np.array([[f, h, w]], dtype=np.int64)
x_3d = rng.randn(B, f*h*w, n, d).astype(np.float32)
out_3d = rope_apply_3d(x_3d, grid_3d, (vc, vs))
print(f'3D output shape: {out_3d.shape}')
assert out_3d.shape == x_3d.shape
assert not np.allclose(out_3d, x_3d), 'Output should differ from input'
print('3D RoPE: OK')

# 1D RoPE test
l = 512
grid_1d = np.array([[l]], dtype=np.int64)
x_1d = rng.randn(B, l, n, d).astype(np.float32)
out_1d = rope_apply_1d(x_1d, grid_1d, (ac, a_s))
print(f'1D output shape: {out_1d.shape}')
assert out_1d.shape == x_1d.shape
assert not np.allclose(out_1d, x_1d), 'Output should differ from input'

# Check passthrough dims
x_i = x_1d[0].reshape(l, n, 64, 2)
out_i = out_1d[0].reshape(l, n, 64, 2)
assert np.allclose(out_i[:, :, 22:, :], x_i[:, :, 22:, :]), 'Passthrough dims should be unchanged'
assert not np.allclose(out_i[:, :, :22, :], x_i[:, :, :22, :]), 'Rotated dims should differ'
print('1D RoPE: OK (passthrough verified)')

# Dispatcher test
out_disp = rope_apply(x_3d, grid_3d, (vc, vs))
assert np.allclose(out_disp, out_3d)
out_disp_1d = rope_apply(x_1d, grid_1d, (ac, a_s))
assert np.allclose(out_disp_1d, out_1d)
print('Dispatcher: OK')

print('\nAll sanity checks passed!')
