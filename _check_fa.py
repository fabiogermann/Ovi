try:
    import flash_attn
    print('flash_attn FOUND')
except Exception:
    print('flash_attn NOT FOUND')

try:
    import flash_attn_interface
    print('flash_attn_interface FOUND')
except Exception:
    print('flash_attn_interface NOT FOUND')