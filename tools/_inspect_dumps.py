import numpy as np
paths = [
    '/workspace/ovi-mlx/oracle_dumps/self_attn_only.npz',
    '/workspace/ovi-mlx/oracle_dumps/tower_self_attn_only.npz',
]
for p in paths:
    try:
        d = np.load(p)
        src = d['meta/source'] if 'meta/source' in d.files else b'n/a'
        print(p.split('/')[-1], '->', src, '| nkeys', len(d.files))
        wkeys = [k for k in d.files if 'weight' in k.lower() or 'fusion' in k.lower()][:8]
        print('  weight-ish keys:', wkeys)
        print('  sample keys:', list(d.files)[:10])
    except Exception as e:
        print(p, 'ERR', e)
