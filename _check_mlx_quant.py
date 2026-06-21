"""Check MLX version and quantization support."""
import mlx.core as mx
print('MLX version:', mx.__version__)
print('Has quantize:', hasattr(mx, 'quantize'))
print('Has dequantize:', hasattr(mx, 'dequantize'))

if hasattr(mx, 'quantize'):
    import inspect
    sig = inspect.signature(mx.quantize)
    print('quantize signature:', sig)
if hasattr(mx, 'dequantize'):
    sig = inspect.signature(mx.dequantize)
    print('dequantize signature:', sig)