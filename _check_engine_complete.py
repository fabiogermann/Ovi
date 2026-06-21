"""Check engine.py completeness: methods, stubs, syntax."""
import ast

tree = ast.parse(open('mlx_ovi/engine.py').read())
classes = {n.name: [m.name for m in n.body if isinstance(m, ast.FunctionDef)]
           for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}

if 'OviMLXEngine' in classes:
    methods = classes['OviMLXEngine']
    expected = ['load', 'generate_t2v', 'generate_i2v', '_model_forward',
                '_make_video_latent', '_make_audio_latent', '_setup_scheduler',
                '_apply_cfg', '_decode_video', '_decode_audio',
                '_inject_first_frame', '_preprocess_first_frame',
                '_get_text_context', '_load_fusion_model', '_load_vae_video',
                '_load_audio_chain', '_load_text_cache']
    missing = [e for e in expected if e not in methods]
    print(f'OviMLXEngine has {len(methods)} methods')
    if missing:
        print(f'MISSING: {missing}')
        exit(1)
    else:
        print('All expected methods present')

    # Check for NotImplementedError stubs
    stubs = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
            if hasattr(node.exc.func, 'id') and node.exc.func.id == 'NotImplementedError':
                stubs.append(node.lineno)
    if stubs:
        print(f'STUBS at lines: {stubs}')
        exit(1)
    else:
        print('No NotImplementedError stubs found')

print('main() present:', 'main' in [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)])
print('engine.py: COMPLETE')