#!/usr/bin/env python3
"""Syntax check for MLX OVI modules (no MLX import needed)."""
import ast
import sys
import py_compile

ok = True
for f in ['mlx_ovi/dit.py', 'mlx_ovi/attention.py', 'mlx_ovi/rope.py']:
    try:
        with open(f) as fh:
            ast.parse(fh.read())
    except SyntaxError as e:
        print(f'{f}: SYNTAX ERROR - {e}')
        ok = False
    print(f'{f}: syntax OK')

# Also try py_compile for deeper bytecode check
for f in ['mlx_ovi/dit.py', 'mlx_ovi/attention.py', 'mlx_ovi/rope.py']:
    try:
        py_compile.compile(f, doraise=True)
        print(f'{f}: bytecode compile OK')
    except py_compile.PyCompileError as e:
        print(f'{f}: COMPILE ERROR - {e}')
        ok = False

if ok:
    print('All syntax checks passed')
else:
    print('SYNTAX ERRORS FOUND')
    sys.exit(1)
