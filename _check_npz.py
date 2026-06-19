import numpy as np
data = np.load('/workspace/ovi-mlx/data/oracle_text_embed.npz', allow_pickle=True)
for k in sorted(data.keys()):
    v = data[k]
    if v.dtype == object:
        print(f'{k}: dtype=object, shape={v.shape}, value=[...]')
    elif v.ndim == 0:
        print(f'{k}: {v.item()}')
    else:
        print(f'{k}: shape={v.shape}, dtype={v.dtype}, val_range=[{v.min():.4g}, {v.max():.4g}], mean={v.mean():.4g}')
print()
t5 = data['text_embed/t5_output']
print(f't5_output: shape={t5.shape}, range=[{t5.min():.6g}, {t5.max():.6g}], mean={t5.mean():.6g}')
print(f'text_len={data["text_embed/meta/text_len"].item()}')
print(f't5_dim={data["text_embed/meta/t5_dim"].item()}')
print(f'num_prompts={data["text_embed/meta/num_prompts"].item()}')
print(f'has_dit_embedding={data["text_embed/meta/has_dit_embedding"].item()}')
print(f'dit_dim={data["text_embed/meta/dit_dim"].item()}')
print(f't5_dtype={data["text_embed/meta/t5_dtype"].item().decode()}')
prompts = data['text_embed/prompts']
for i, p in enumerate(prompts):
    s = p.decode('utf-8') if isinstance(p, bytes) else str(p)
    print(f'prompt[{i}]: {s[:100]}')
