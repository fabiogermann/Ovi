import py_compile, sys
try:
    py_compile.compile('/workspace/ovi-mlx/tools/e2e_smallscale_dump.py', doraise=True)
    print("SYNTAX OK")
except py_compile.PyCompileError as e:
    print(f"SYNTAX ERROR: {e}")
    sys.exit(1)