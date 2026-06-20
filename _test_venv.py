import sys
print(f"Python: {sys.executable}")
try:
    import torch
    print(f"torch: {torch.__version__}")
    print(f"cuda: {torch.cuda.is_available()}")
except ImportError as e:
    print(f"torch: NOT AVAILABLE ({e})")
try:
    import numpy
    print(f"numpy: {numpy.__version__}")
except ImportError as e:
    print(f"numpy: NOT AVAILABLE ({e})")
try:
    import safetensors
    print(f"safetensors: {safetensors.__version__}")
except ImportError as e:
    print(f"safetensors: NOT AVAILABLE ({e})")