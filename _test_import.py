#!/usr/bin/env python3
import sys
sys.path.insert(0, '/workspace/Ovi')
try:
    from ovi.ovi_fusion_engine import OviFusionEngine
    print("OviFusionEngine import: OK")
except Exception as e:
    print(f"Import failed: {e}")
    import traceback
    traceback.print_exc()