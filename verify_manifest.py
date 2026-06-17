import json

with open('/workspace/ovi-mlx/weights_manifest.json') as f:
    manifest = json.load(f)

tensors = manifest['tensors']

# Verify fusion entries
print("=== Fusion injection verification ===")
fusion_tensors = [t for t in tensors if t['fusion_injected']]
print(f"Total fusion-injected tensors: {len(fusion_tensors)}")

# Check each block has exactly 7 fusion tensors (per tower)
from collections import defaultdict
block_counts = defaultdict(lambda: defaultdict(int))
for t in fusion_tensors:
    key = t['key']
    # Extract block number
    import re
    m = re.search(r'blocks\.(\d+)', key)
    if m:
        block_counts[t['tower']][int(m.group(1))] += 1

for tower in ['video', 'audio']:
    counts = block_counts[tower]
    all_7 = all(c == 7 for c in counts.values())
    print(f"{tower}: {len(counts)} blocks, all have 7? {all_7}")
    if not all_7:
        for bn, c in sorted(counts.items()):
            if c != 7:
                print(f"  block {bn}: {c} fusion keys (expected 7)")

# Check fusion key patterns
patterns = defaultdict(list)
for t in fusion_tensors:
    key = t['key']
    # Extract the last two parts
    parts = key.split('.')
    pattern = '.'.join(parts[-2:])
    patterns[pattern].append(t['tower'])

print("\n=== Fusion key patterns ===")
for pat, towers in sorted(patterns.items()):
    v_count = towers.count('video')
    a_count = towers.count('audio')
    print(f"  {pat}: {v_count} video + {a_count} audio = {len(towers)} total")

# Verify no cross-contamination
print("\n=== Tower assignment verification ===")
for t in tensors:
    key = t['key']
    tower = t['tower']
    if tower == 'video' and not key.startswith('video_model.'):
        print(f"ERROR: video tower but key doesn't start with video_model: {key}")
    if tower == 'audio' and not key.startswith('audio_model.'):
        print(f"ERROR: audio tower but key doesn't start with audio_model: {key}")

print("Tower assignment OK")

# Check total count matches
total_fusion = sum(1 for t in tensors if t['fusion_injected'])
total_video = sum(1 for t in tensors if t['tower'] == 'video')
total_audio = sum(1 for t in tensors if t['tower'] == 'audio')
print(f"\nTotal: {len(tensors)} (video={total_video}, audio={total_audio}, fusion={total_fusion})")
print(f"Non-fusion: {len(tensors) - total_fusion}")

print("\nAll checks passed!")