"""Check available dependencies"""
import sys
print("Python:", sys.version)

try:
    import safetensors
    print("safetensors OK:", safetensors.__version__)
except ImportError as e:
    print("safetensors MISSING:", e)

try:
    import safetensors.numpy
    print("safetensors.numpy OK")
except ImportError as e:
    print("safetensors.numpy MISSING:", e)

try:
    import numpy as np
    print("numpy OK:", np.__version__)
except ImportError as e:
    print("numpy MISSING:", e)

try:
    import torch
    print("torch OK:", torch.__version__)
except ImportError as e:
    print("torch MISSING:", e)
