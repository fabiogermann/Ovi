#!/usr/bin/env python3
"""Quick syntax + structure validation of fusion.py."""
import ast, sys
import pathlib
_PROJECT_ROOT = pathlib.Path(__file__).parent.parent.resolve()

with open(str(_PROJECT_ROOT / "mlx_ovi" / "fusion.py")) as f:
    tree = ast.parse(f.read())
print("fusion.py: syntax OK")

funcs = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
for fname in ['single_fusion_cross_attention_forward',
              'single_fusion_cross_attention_ffn_forward',
              'single_fusion_block_forward']:
    assert fname in funcs, f'{fname} MISSING'

classes = [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
assert 'FusionModel' in classes, 'FusionModel class MISSING'

print('All required functions and classes present')
print(f'Functions ({len(funcs)}): {sorted(funcs)}')
print(f'Classes ({len(classes)}): {sorted(classes)}')
print('PASS')