import os
os.environ["OMP_NUM_THREADS"] = "1"
import safetensors.torch as st
import torch

sd = st.load_file("reference_oracle/oracle_fusion_block.weights.safetensors", device="cpu")
print("total keys:", len(sd))
fusion_keys = sorted(k for k in sd if "fusion" in k)
print("fusion keys (", len(fusion_keys), "):")
for k in fusion_keys:
    print("   ", k, tuple(sd[k].shape), sd[k].dtype)

# /10 invariant: k_fusion/v_fusion Linear weights are init then div by 10.
# Compare std of a regular cross_attn.k.weight vs k_fusion.weight (same shape,
# same init family). k_fusion should be ~10x smaller std.
def std(k): return sd[k].float().std().item()
vk = "video_model.blocks.0.cross_attn.k.weight"
vkf = "video_model.blocks.0.cross_attn.k_fusion.weight"
ak = "audio_model.blocks.0.cross_attn.k.weight"
akf = "audio_model.blocks.0.cross_attn.k_fusion.weight"
print("\n/10 fusion-weight invariant (std ratio should be ~10x):")
for reg, fus, tag in [(vk,vkf,"video k"), (ak,akf,"audio k")]:
    r = std(reg); f = std(fus)
    print(f"  {tag}: std(reg)={r:.5f} std(fusion)={f:.5f} ratio={r/f:.2f}")

# norm_k_fusion is a WanRMSNorm weight (not divided)
nkf = "video_model.blocks.0.cross_attn.norm_k_fusion.weight"
print("\nnorm_k_fusion present:", nkf in sd, "shape", tuple(sd[nkf].shape) if nkf in sd else None)
panf = "video_model.blocks.0.cross_attn.pre_attn_norm_fusion.weight"
print("pre_attn_norm_fusion present:", panf in sd)
