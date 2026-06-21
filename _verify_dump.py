import numpy as np, os
p = '/workspace/ovi-mlx/oracle_dumps/e2e_smallscale_seed0.npz'
print(f"size: {os.path.getsize(p)} bytes")
d = np.load(p)
for k in sorted(d.keys()):
    v = d[k]
    print(f"  {k}: shape={v.shape} dtype={v.dtype}  min={v.min():.6f} max={v.max():.6f}")