#!/usr/bin/env python3
"""Syntax-check quantize.py and measure_quant_error.py."""
import ast
import sys

errors = False
for path in ["mlx_ovi/quantize.py", "tools/measure_quant_error.py"]:
    try:
        with open(path) as f:
            source = f.read()
        ast.parse(source)
        print(f"{path}: OK")
    except SyntaxError as e:
        print(f"{path}: SYNTAX ERROR - {e}", file=sys.stderr)
        errors = True

sys.exit(1 if errors else 0)