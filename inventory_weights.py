"""Download just the safetensors JSON header and inventory all keys."""
import json
import struct
import requests
from huggingface_hub import hf_hub_url

REPO_ID = "chetwinlow1/Ovi"
FILENAME = "model.safetensors"

# Get the URL for the file
url = hf_hub_url(REPO_ID, FILENAME)
print(f"URL: {url}")

# Download enough bytes for the header (we know total file is ~21.7GB, header should be < 1MB)
response = requests.get(url, headers={"Range": "bytes=0-524287"})
print(f"Response status: {response.status_code}")
print(f"Response headers: {dict(response.headers)}")

if response.status_code not in (200, 206):
    print(f"Failed to download header: {response.text}")
    exit(1)

data = response.content
print(f"Downloaded {len(data)} bytes")

# Parse the safetensors header
# First 8 bytes = uint64 JSON header length
header_len = struct.unpack('<Q', data[:8])[0]
print(f"JSON header length: {header_len} bytes")

# Extract the JSON header
header_bytes = data[8:8 + header_len]
header = json.loads(header_bytes)

# If the header was truncated (buffer too small), try again with larger range
if header_len > len(data) - 8:
    print(f"Header truncated! Need {header_len + 8} bytes, got {len(data)}")
    response = requests.get(url, headers={"Range": f"bytes=0-{header_len + 8 - 1}"})
    data = response.content
    header_bytes = data[8:8 + header_len]
    header = json.loads(header_bytes)
    print(f"Re-downloaded {len(data)} bytes")

total_tensors = len(header)
print(f"\nTotal tensors: {total_tensors}")

# Skip __metadata__ if present
tensors = {k: v for k, v in header.items() if k != "__metadata__"}

# Print the first 20 keys for inspection
print("\nFirst 20 tensor keys:")
for i, key in enumerate(list(tensors.keys())[:20]):
    print(f"  {key}: shape={tensors[key]['shape']}, dtype={tensors[key]['dtype']}")

# Now categorize all keys
video_keys = []
audio_keys = []
fusion_keys = []

FUSION_PATTERNS = ["k_fusion", "v_fusion", "pre_attn_norm_fusion", "norm_k_fusion"]

for key, info in tensors.items():
    if key.startswith("video_model."):
        video_keys.append(key)
        for pat in FUSION_PATTERNS:
            if f".{pat}." in key:
                fusion_keys.append(key)
                break
    elif key.startswith("audio_model."):
        audio_keys.append(key)
        for pat in FUSION_PATTERNS:
            if f".{pat}." in key:
                fusion_keys.append(key)
                break

print(f"\nVideo tower keys: {len(video_keys)}")
print(f"Audio tower keys: {len(audio_keys)}")
print(f"Fusion-injected keys: {len(fusion_keys)}")

# Save full manifest
manifest = []
for key in sorted(tensors.keys()):
    if key == "__metadata__":
        continue
    info = tensors[key]
    tower = "video" if key.startswith("video_model.") else "audio" if key.startswith("audio_model.") else "unknown"
    is_fusion = any(f".{pat}." in key for pat in FUSION_PATTERNS)
    manifest.append({
        "key": key,
        "shape": info["shape"],
        "dtype": info["dtype"],
        "tower": tower,
        "fusion_injected": is_fusion,
    })

with open("weights_manifest.json", "w") as f:
    json.dump(manifest, f, indent=2)

print(f"\nWrote weights_manifest.json with {len(manifest)} entries")

# Print fusion key examples
print("\nFusion-injected key examples (first 10):")
for item in manifest:
    if item["fusion_injected"]:
        print(f"  {item['key']}: shape={item['shape']}, dtype={item['dtype']}, tower={item['tower']}")
        if len([m for m in manifest if m["fusion_injected"]]) > 10:
            break

# Count by tower
print(f"\nSummary:")
print(f"  Video tower tensors: {len([m for m in manifest if m['tower'] == 'video'])}")
print(f"  Audio tower tensors: {len([m for m in manifest if m['tower'] == 'audio'])}")
print(f"  Fusion-injected tensors: {len([m for m in manifest if m['fusion_injected']])}")
print(f"  Non-fusion tensors: {len([m for m in manifest if not m['fusion_injected']])}")

# Check fusion keys per block
fusion_by_block = {}
for item in manifest:
    if item["fusion_injected"]:
        # Extract block number
        parts = item["key"].split(".")
        for i, part in enumerate(parts):
            if part == "blocks":
                block_num = parts[i+1]
                tower = item["tower"]
                if tower not in fusion_by_block:
                    fusion_by_block[tower] = {}
                if block_num not in fusion_by_block[tower]:
                    fusion_by_block[tower][block_num] = 0
                fusion_by_block[tower][block_num] += 1
                break

print(f"\nFusion-injected keys per block:")
for tower in sorted(fusion_by_block.keys()):
    block_nums = sorted(fusion_by_block[tower].keys(), key=int)
    for bn in block_nums[:5]:
        print(f"  {tower} block {bn}: {fusion_by_block[tower][bn]} keys")
    print(f"  ... ({len(block_nums)} blocks total)")

# Check unique key patterns (without block numbers and tower prefix)
unique_patterns = set()
for item in manifest:
    key = item["key"]
    # Normalize: remove tower prefix and block number
    if key.startswith("video_model."):
        key = key[len("video_model."):]
    elif key.startswith("audio_model."):
        key = key[len("audio_model."):]
    # Replace block number with N
    import re
    key = re.sub(r'blocks\.\d+', 'blocks.N', key)
    unique_patterns.add((key, item["dtype"]))

print(f"\nUnique key patterns ({len(unique_patterns)}):")
for pattern, dtype in sorted(unique_patterns):
    print(f"  {pattern}  ({dtype})")