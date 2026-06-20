#!/usr/bin/env python3
import sys
sys.path.insert(0, '/workspace/Ovi')

# Monkey-patch torch.cuda for CPU-only import (from pt_oracle.py _ensure_cpu_attention)
import torch
def _cpu_device():
    return 0
torch.cuda.current_device = _cpu_device
torch.cuda.is_available = lambda: False

try:
    from ovi.ovi_fusion_engine import OviFusionEngine
    print("OviFusionEngine import: OK")
except Exception as e:
    print(f"Import failed: {e}")
    import traceback
    traceback.print_exc()