import numpy as np
import os, sys

def banner(t): print("\n" + "="*70 + f"\n{t}\n" + "="*70)

# ---- Gate 3a ----
banner("GATE 3a — oracle_fusion_block.npz")
d = np.load("reference_oracle/oracle_fusion_block.npz")
for k in sorted(d.files):
    a = d[k]
    if a.dtype.kind in ("S","U") or a.ndim == 0:
        print(f"  {k:38s} {str(a.dtype):10s} {a.shape}  = {a}")
    else:
        fin = np.isfinite(a).all()
        print(f"  {k:38s} {str(a.dtype):10s} {str(a.shape):20s} finite={fin} "
              f"mean={a.mean():+.4f} std={a.std():.4f}")
assert bool(d["invariant/og_audio_changed"]), "og_audio NOT changed!"
assert bool(d["invariant/all_finite"]), "non-finite!"
# Shape sanity
assert d["block/video_output"].shape == d["block/video_input"].shape
assert d["block/audio_output"].shape == d["block/audio_input"].shape
assert d["block/vid_e0"].shape[2] == 6, "vid_e0 must be [B,L,6,dim]"
assert d["block/audio_e0"].shape[2] == 6
print("  [OK] og_audio_changed, finite, shapes consistent")

# ---- Gate 3b ----
banner("GATE 3b — oracle_twin_tower.npz")
d2 = np.load("reference_oracle/oracle_twin_tower.npz")
nl = int(d2["meta/num_layers"])
for k in sorted(d2.files):
    a = d2[k]
    if a.dtype.kind in ("S","U") or a.ndim == 0:
        print(f"  {k:38s} {str(a.dtype):10s} {a.shape}  = {a}")
    else:
        print(f"  {k:38s} {str(a.dtype):10s} {str(a.shape):22s} finite={np.isfinite(a).all()}")
assert bool(d2["invariant/all_finite"])
# per-layer states present
for i in range(nl):
    assert f"tower/block_{i}/video_hidden" in d2.files
    assert f"tower/block_{i}/audio_hidden" in d2.files
# hidden states change layer-to-layer (coupling actually does work)
h0v = d2["tower/block_0/video_hidden"]; embv = d2["tower/video_embed_input"]
assert not np.allclose(h0v, embv), "block 0 video did not change embed input!"
if nl >= 2:
    h1v = d2["tower/block_1/video_hidden"]
    assert not np.allclose(h0v, h1v), "block1 == block0 video (layers not distinct)!"
print(f"  [OK] {nl} layers, per-layer states distinct, finite, latents present")
print("  video_latent_final shape:", d2["tower/video_latent_final"].shape)
print("  audio_latent_final shape:", d2["tower/audio_latent_final"].shape)
