import json

with open('/workspace/ovi-mlx/weights_manifest.json') as f:
    manifest = json.load(f)

# Check for norm1 and norm2 keys
norm1_keys = [m for m in manifest if '.norm1.' in m['key']]
norm2_keys = [m for m in manifest if '.norm2.' in m['key']]
print(f'norm1 keys: {len(norm1_keys)}')
print(f'norm2 keys: {len(norm2_keys)}')
if norm1_keys:
    for k in norm1_keys[:5]:
        print(f"  {k['key']}: {k['shape']}")
if norm2_keys:
    for k in norm2_keys[:5]:
        print(f"  {k['key']}: {k['shape']}")

print(f"\nnorm3 keys: {len([m for m in manifest if '.norm3.' in m['key']])}")

# Check head patterns
head_keys = [m for m in manifest if '.head.' in m['key']]
print(f'\nhead keys: {len(head_keys)}')
for k in head_keys:
    print(f"  {k['key']}: {k['shape']}")

# Check video vs audio patch_embedding
vid_patch = [m for m in manifest if m['key'].startswith('video_model.patch_embedding')]
audio_patch = [m for m in manifest if m['key'].startswith('audio_model.patch_embedding')]
print(f'\nvideo_model.patch_embedding keys: {len(vid_patch)}')
for k in vid_patch:
    print(f"  {k['key']}: {k['shape']}")
print(f'audio_model.patch_embedding keys: {len(audio_patch)}')
for k in audio_patch:
    print(f"  {k['key']}: {k['shape']}")

# Check if all keys are accounted for
all_keys = set(m['key'] for m in manifest)
video_keys = [m['key'] for m in manifest if m['tower'] == 'video']
audio_keys = [m['key'] for m in manifest if m['tower'] == 'audio']
fusion_keys = [m['key'] for m in manifest if m['fusion_injected']]

print(f'\nTotal keys: {len(all_keys)}')
print(f'Video tower keys: {len(video_keys)}')
print(f'Audio tower keys: {len(audio_keys)}')
print(f'Fusion-injected keys: {len(fusion_keys)}')

# Compute approximate total params
total_elements = 0
for m in manifest:
    shape = m['shape']
    total_elements += int(__import__('math').prod(shape))
print(f'\nTotal elements: {total_elements:,}')
print(f'Estimated size (BF16, bytes): {total_elements * 2:,}')
print(f'Estimated size (GB): {total_elements * 2 / (1024**3):.2f}')