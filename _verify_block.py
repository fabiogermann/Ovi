import numpy as np
import sys

path = "/workspace/ovi-mlx/data/oracle_self_attn_only.npz"
data = np.load(path)

print(f"File: {path}")
print(f"Size: {sum(data[k].nbytes for k in data) / 1024 / 1024:.1f} MB uncompressed")
print(f"Arrays: {len(data)}")
print()

for key in sorted(data.keys()):
    arr = data[key]
    print(f"  {key}: dtype={arr.dtype}, shape={arr.shape}")

print()
print("Key shapes check:")
for key, expected in [
    ("block_0/self_attn/input", "(1, 264, 3072)"),
    ("block_0/self_attn/q", "(1, 256, 24, 128)"),
    ("block_0/self_attn/qkv_rope", "(1, 256, 24, 384)"),
    ("block_0/self_attn/attn_out", "(1, 256, 24, 128)"),
    ("block_0/self_attn/output", "(1, 264, 3072)"),
]:
    actual = str(data[key].shape)
    ok = "OK" if actual == expected else f"MISMATCH (expected {expected})"
    print(f"  {key}: {actual} — {ok}")

print()
print("Gate 1b block dump VALIDATED" if all(
    str(data[k].shape) == e for k, e in [
        ("block_0/self_attn/input", "(1, 264, 3072)"),
        ("block_0/self_attn/output", "(1, 264, 3072)"),
        ("block_0/self_attn/attn_out", "(1, 256, 24, 128)"),
    ]
) else "WARNING: shape mismatch")