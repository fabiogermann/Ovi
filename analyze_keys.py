"""Analyze key patterns in weights_manifest.json"""
import json

with open('weights_manifest.json') as f:
    manifest = json.load(f)
tensors = manifest['tensors']

# Top-level modules
top = {}
for t in tensors:
    tk = t['key'].split('.')[0]
    top[tk] = top.get(tk, 0) + 1
print('=== Top-level modules ===')
for k, v in sorted(top.items()):
    print(f'  {k}: {v}')

# Non-block global keys
print('\n=== Non-block global keys ===')
for t in tensors:
    if 'blocks' not in t['key']:
        print(f'  {t["key"]}: {t["shape"]}')

# Sample block 0 keys (audio)
print('\n=== audio_model block 0 keys ===')
for t in tensors:
    if 'audio_model.blocks.0.' in t['key']:
        print(f'  {t["key"]} shape={t["shape"]} fusion={t["fusion_injected"]}')

# Sample block 0 keys (video)
print('\n=== video_model block 0 keys ===')
for t in tensors:
    if 'video_model.blocks.0.' in t['key']:
        print(f'  {t["key"]} shape={t["shape"]} fusion={t["fusion_injected"]}')

# Group by pattern within a block to understand block structure
print('\n=== Block key patterns (from 1 audio block) ===')
seen = set()
for t in tensors:
    if 'audio_model.blocks.0.' in t['key']:
        short = t['key'].replace('audio_model.blocks.0.', '')
        print(f'  {short} shape={t["shape"]} fusion={t["fusion_injected"]}')
