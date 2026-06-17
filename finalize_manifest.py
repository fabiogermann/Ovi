import json
import math
from collections import OrderedDict

# Load the existing manifest
with open('/workspace/ovi-mlx/weights_manifest.json') as f:
    manifest = json.load(f)

# Compute statistics
total_elements = sum(math.prod(m['shape']) for m in manifest)
total_params_m = total_elements / 1e6

tower_counts = {"video": 0, "audio": 0}
fusion_counts = {"video": 0, "audio": 0}
block_range = {}
for m in manifest:
    tower = m['tower']
    tower_counts[tower] = tower_counts.get(tower, 0) + 1
    if m['fusion_injected']:
        fusion_counts[tower] = fusion_counts.get(tower, 0) + 1
    
    # Extract block range
    key = m['key']
    import re
    match = re.search(r'blocks\.(\d+)', key)
    if match:
        bn = int(match.group(1))
        if tower not in block_range:
            block_range[tower] = [bn, bn]
        else:
            block_range[tower][0] = min(block_range[tower][0], bn)
            block_range[tower][1] = max(block_range[tower][1], bn)

# Build the enhanced manifest
enhanced = OrderedDict()

# Header metadata
enhanced["_manifest_meta"] = {
    "source": "chetwinlow1/Ovi model.safetensors (720x720_5s)",
    "hf_repo": "chetwinlow1/Ovi",
    "hf_file": "model.safetensors",
    "total_tensors": len(manifest),
    "total_parameters_millions": round(total_params_m, 1),
    "estimated_bf16_size_gb": round(total_elements * 2 / (1024**3), 2),
    "dtype": "all BF16",
    "architecture": "Ovi Fusion DiT — twin WanModel towers with bidirectional cross-attention fusion",
    "video_tower": {
        "config": "ovi/configs/model/dit/video.json",
        "model_type": "ti2v",
        "dim": 3072,
        "ffn_dim": 14336,
        "num_heads": 24,
        "num_layers": 30,
        "in_dim": 48,
        "out_dim": 48,
        "patch_size": [1, 2, 2],
        "tensor_count": tower_counts["video"],
        "fusion_injected_count": fusion_counts["video"],
        "blocks": f"0..{block_range['video'][1]}"
    },
    "audio_tower": {
        "config": "ovi/configs/model/dit/audio.json",
        "model_type": "t2a",
        "dim": 3072,
        "ffn_dim": 14336,
        "num_heads": 24,
        "num_layers": 30,
        "in_dim": 20,
        "out_dim": 20,
        "patch_size": [1],
        "tensor_count": tower_counts["audio"],
        "fusion_injected_count": fusion_counts["audio"],
        "blocks": f"0..{block_range['audio'][1]}"
    },
    "fusion_injection": {
        "description": "Fusion-injected projections are added to every cross-attention block in both towers by FusionModel.inject_cross_attention_kv_projections(). They enable bidirectional cross-attention between video and audio modalities.",
        "injected_modules": [
            "cross_attn.k_fusion (nn.Linear: dim→dim)",
            "cross_attn.v_fusion (nn.Linear: dim→dim)",
            "cross_attn.pre_attn_norm_fusion (WanLayerNorm, elementwise_affine=True)",
            "cross_attn.norm_k_fusion (WanRMSNorm, or nn.Identity if qk_norm is False)"
        ],
        "weight_division_at_init": "At initialization (FusionModel.init_weights()), all nn.Linear fusion weights (k_fusion, v_fusion) are divided by 10.0: `mod.weight.div_(10.0)`. This scaling is baked into the saved checkpoint weights — the checkpoint already contains the /10 weights. When loading for inference, do NOT divide again.",
        "keys_per_block": 7,
        "total_fusion_keys": sum(fusion_counts.values()),
        "fusion_key_patterns": [
            "cross_attn.k_fusion.weight / .bias",
            "cross_attn.v_fusion.weight / .bias",
            "cross_attn.pre_attn_norm_fusion.weight / .bias",
            "cross_attn.norm_k_fusion.weight"
        ]
    },
    "note_on_missing_norm_keys": "norm1 and norm2 are WanLayerNorm with elementwise_affine=False (default), so they have no learnable parameters and do not appear in the checkpoint. norm3 uses elementwise_affine=True and has weight+bias per block.",
    "note_on_audio_patch_embedding": "Audio tower uses ChannelLastConv1d + SiLU + ConvMLP for patch embedding (5 keys: 0.weight, 0.bias, 2.w1.weight, 2.w2.weight, 2.w3.weight), unlike video which uses Conv3d (2 keys).",
    "note_on_video_patch_embedding": "Video tower uses nn.Conv3d weight (3072, 48, 1, 2, 2) + bias (3072). Conv weight layout is PyTorch (O, I, D, H, W). For MLX conversion, permute to (O, D, H, W, I).",
    "note_on_audio_conv_weight_layout": "Audio patch_embedding Conv1d weights are PyTorch (O, I, K) layout. For MLX conversion, permute to (O, K, I)."
}

# Add the tensor entries
enhanced["tensors"] = manifest

# Write the final manifest
with open('/workspace/ovi-mlx/weights_manifest.json', 'w') as f:
    json.dump(enhanced, f, indent=2)

print(f"Enhanced manifest written with {len(manifest)} tensor entries + metadata header")
print(f"Total parameters: {total_params_m:.1f}M ({total_elements:,} elements)")
print(f"BF16 size: {total_elements * 2 / (1024**3):.2f} GB")
print(f"Fusion-injected keys: {sum(fusion_counts.values())} ({fusion_counts['video']} video + {fusion_counts['audio']} audio)")