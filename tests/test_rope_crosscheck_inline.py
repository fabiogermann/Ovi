"""Test the built-in cross_check function in rope.py"""
import sys
import pathlib
_PROJECT_ROOT = pathlib.Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(_PROJECT_ROOT))
from mlx_ovi.rope import cross_check

result = cross_check(seed=0)
print(f"cross_check result: {result}")
assert result["passed"], f"cross_check failed: {result}"
print("cross_check PASSED")
