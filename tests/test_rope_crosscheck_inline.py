"""Test the built-in cross_check function in rope.py"""
import sys
sys.path.insert(0, "/workspace/ovi-mlx")
from mlx_ovi.rope import cross_check

result = cross_check(seed=0)
print(f"cross_check result: {result}")
assert result["passed"], f"cross_check failed: {result}"
print("cross_check PASSED")
