import sys
sys.path.insert(0, '/workspace/Ovi')
try:
    import torch
    torch.cuda.current_device = lambda: 0
    torch.cuda.is_available = lambda: False
    from ovi.modules.model import WanModel
    print("Ovi modules imported OK")
except Exception as e:
    print(f"Import failed: {e}")