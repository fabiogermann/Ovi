import sys, time
sys.path.insert(0, '/workspace/Ovi')
print("importing ovi...", flush=True)
t0 = time.time()
import ovi.modules.model
print(f"ovi import OK in {time.time()-t0:.1f}s", flush=True)
print(f"WanModel available: {hasattr(ovi.modules.model, 'WanModel')}", flush=True)