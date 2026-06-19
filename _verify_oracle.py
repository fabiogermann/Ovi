"""Verify oracle integrity."""
import sys
sys.path.insert(0, '/workspace/ovi-mlx')
import numpy as np
from tools.parity import load_npz

oracle = load_npz('/workspace/ovi-mlx/ckpts/head_unpatchify_oracle.npz')

dim = int(oracle["head/meta/dim"])
out_dim = int(oracle["head/meta/out_dim"])
out_prod = int(oracle["head/meta/out_prod"])
patch_size = tuple(int(x) for x in oracle["head/meta/patch_size"])

print(f"dim={dim}, out_dim={out_dim}, out_prod={out_prod}, patch={patch_size}")

# Shape checks
assert oracle["head/weights/head_weight"].shape == (out_prod, dim)
assert oracle["head/weights/head_bias"].shape == (out_prod,)
assert oracle["head/weights/modulation"].shape == (1, 2, dim)

B = 2
max_seq_len = int(oracle["head/meta/total_seq_len"]) + int(oracle["head/meta/pad_len"])
assert oracle["head/input/x"].shape == (B, max_seq_len, dim)
assert oracle["head/output/projected"].shape == (B, max_seq_len, out_prod)

for i in range(B):
    u = oracle[f"head/output/unpatchified_{i}"]
    fv = int(oracle["head/input/grid_sizes"][i, 0])
    hv = int(oracle["head/input/grid_sizes"][i, 1])
    wv = int(oracle["head/input/grid_sizes"][i, 2])
    expected = (out_dim, fv*patch_size[0], hv*patch_size[1], wv*patch_size[2])
    assert u.shape == expected, f"Sample {i}: {u.shape} != {expected}"
    print(f"Sample {i}: {u.shape} ✓")

print(f"All {len(oracle)} arrays valid ✓")