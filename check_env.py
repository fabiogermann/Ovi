"""Check what packages are available."""
import sys
print(f"Python: {sys.version}")

for pkg in ["torch", "safetensors", "huggingface_hub", "numpy"]:
    try:
        mod = __import__(pkg)
        ver = getattr(mod, "__version__", "unknown")
        print(f"{pkg}: {ver} (from {getattr(mod, '__file__', '?')})")
    except ImportError:
        print(f"{pkg}: NOT AVAILABLE")