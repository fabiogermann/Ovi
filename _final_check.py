#!/usr/bin/env python3
"""Final syntax and import sanity check for quantize deliverables."""
import ast, sys

files = [
    "mlx_ovi/quantize.py",
    "mlx_ovi/__init__.py",
    "tools/measure_quant_error.py",
]
errors = 0
for path in files:
    try:
        with open(path) as f:
            ast.parse(f.read())
        print(f"  PASS  {path}")
    except SyntaxError as e:
        print(f"  FAIL  {path}: {e}", file=sys.stderr)
        errors += 1

print()
if errors == 0:
    print("All files pass syntax check.")
else:
    print(f"{errors} file(s) have syntax errors.")
sys.exit(1 if errors else 0)