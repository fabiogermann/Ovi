"""8-bit DiT quantization for the Ovi MLX port (separate experiment only).

!!! DO NOT USE DURING FIDELITY VALIDATION !!!
See Ovi_MLX_port_plan.md §12: "Keep everything bf16 during fidelity validation
(validate the real numerics, not a quantized approximation). Quantization is a
later, separate experiment."

This module provides weight-only int8 quantization for the DiT towers:
  - Group-wise quantization (group_size=32) for Linear and Conv weights.
  - Weights stored as int8 + per-group float16 scales/biases.
  - At forward time, weights are dequantized back to bf16, then compute proceeds
    normally.  Activations stay in bf16 throughout.
  - The API is opt-in: you explicitly wrap a model with quantize_dit_tower()
    and unwrap with dequantize_dit_tower().

Usage:
    from mlx_ovi.quantize import quantize_dit_tower, dequantize_dit_tower
    from mlx_ovi.dit import WanModel

    model = WanModel(modality="video", ...)
    model.load_weights("dit_bf16.safetensors")
    quantize_dit_tower(model)    # converts weights to int8 + scales/biases
    output = model.forward(...)   # slow path: dequant → compute → discard

    # To revert:
    dequantize_dit_tower(model)

See tools/measure_quant_error.py for the isolated error-measurement harness.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import mlx.nn as nn


# ════════════════════════════════════════════════════════════════════════════
#  Per-module quantization state
# ════════════════════════════════════════════════════════════════════════════

class QuantizedState:
    """Holds quantized weight + scales/biases for one Linear or Conv layer.

    The original (unquantized) weight buffer is stashed in ``_bf16_weight``
    so that ``dequantize_dit_tower`` can restore it.

    Attributes:
        w_q:        int8-packed weight, shape depends on original weight shape
                    and group_size.
        scales:     float16 per-group scales for dequantization.
        biases:     float16 per-group biases for dequantization.
        group_size: group size used for quantization (default 32).
        bits:       bit width (always 8).
        _bf16_weight: the original bf16 weight, stashed for restore.
    """

    __slots__ = ("w_q", "scales", "biases", "group_size", "bits", "_bf16_weight")

    def __init__(
        self,
        weight: mx.array,
        group_size: int = 32,
        bits: int = 8,
    ):
        self.group_size = group_size
        self.bits = bits
        self._bf16_weight = weight
        self.w_q, self.scales, self.biases = mx.quantize(
            weight, group_size=group_size, bits=bits,
        )

    def dequantize(self) -> mx.array:
        """Reconstruct bf16 weight from quantized representation."""
        return mx.dequantize(
            self.w_q, self.scales, self.biases,
            group_size=self.group_size, bits=self.bits,
        )

    def restore(self) -> mx.array:
        """Return the original unquantized bf16 weight."""
        return self._bf16_weight


# ════════════════════════════════════════════════════════════════════════════
#  Quantized layer wrappers
# ════════════════════════════════════════════════════════════════════════════

class QuantizedLinear(nn.Module):
    """Linear layer with quantized weight + dequantize-on-forward.

    Wraps an existing nn.Linear, quantizes its weight to int8, and replaces
    forward() with dequantize → linear → return.  The original bias (if any)
    is preserved in bf16.
    """

    def __init__(self, linear: nn.Linear, group_size: int = 32, bits: int = 8):
        super().__init__()
        self.in_features = linear.weight.shape[1]
        self.out_features = linear.weight.shape[0]
        self.bias = linear.bias  # keep as-is (bf16, small)
        self._quant_state = QuantizedState(linear.weight, group_size, bits)

    def __call__(self, x: mx.array) -> mx.array:
        weight = self._quant_state.dequantize()
        return x @ weight.T + (self.bias if self.bias is not None else 0)

    def quant_state(self) -> QuantizedState:
        return self._quant_state

    def memory_bytes_quantized(self) -> int:
        """Total bytes of quantized weight storage (int8 + scales + biases)."""
        return (
            self._quant_state.w_q.nbytes
            + self._quant_state.scales.nbytes
            + self._quant_state.biases.nbytes
        )

    def memory_bytes_bf16(self) -> int:
        """Bytes of the original bf16 weight."""
        return self._quant_state._bf16_weight.nbytes


class QuantizedConv1d(nn.Module):
    """Conv1d layer with quantized weight + dequantize-on-forward."""

    def __init__(self, conv: nn.Conv1d, group_size: int = 32, bits: int = 8):
        super().__init__()
        self._conv = conv  # keep structure; we replace weight each forward
        self.bias = conv.bias
        self._quant_state = QuantizedState(conv.weight, group_size, bits)

    def __call__(self, x: mx.array) -> mx.array:
        self._conv.weight = self._quant_state.dequantize()
        return self._conv(x)

    def quant_state(self) -> QuantizedState:
        return self._quant_state

    def memory_bytes_quantized(self) -> int:
        return (
            self._quant_state.w_q.nbytes
            + self._quant_state.scales.nbytes
            + self._quant_state.biases.nbytes
        )

    def memory_bytes_bf16(self) -> int:
        return self._quant_state._bf16_weight.nbytes


class QuantizedConv3d(nn.Module):
    """Conv3d layer with quantized weight + dequantize-on-forward."""

    def __init__(self, conv: nn.Conv3d, group_size: int = 32, bits: int = 8):
        super().__init__()
        self._conv = conv
        self.bias = conv.bias
        self._quant_state = QuantizedState(conv.weight, group_size, bits)

    def __call__(self, x: mx.array) -> mx.array:
        self._conv.weight = self._quant_state.dequantize()
        return self._conv(x)

    def quant_state(self) -> QuantizedState:
        return self._quant_state

    def memory_bytes_quantized(self) -> int:
        return (
            self._quant_state.w_q.nbytes
            + self._quant_state.scales.nbytes
            + self._quant_state.biases.nbytes
        )

    def memory_bytes_bf16(self) -> int:
        return self._quant_state._bf16_weight.nbytes


# ════════════════════════════════════════════════════════════════════════════
#  Recursive model quantization / dequantization
# ════════════════════════════════════════════════════════════════════════════

def _is_quantizable(module: Any) -> bool:
    """Return True if the module should be quantized."""
    return isinstance(module, nn.Linear) and not isinstance(module, QuantizedLinear)


def _wrap_linear(linear: nn.Linear, group_size: int, bits: int) -> QuantizedLinear:
    """Wrap one nn.Linear with QuantizedLinear."""
    return QuantizedLinear(linear, group_size, bits)


def _wrap_conv1d(conv: nn.Conv1d, group_size: int, bits: int) -> QuantizedConv1d:
    return QuantizedConv1d(conv, group_size, bits)


def _wrap_conv3d(conv: nn.Conv3d, group_size: int, bits: int) -> QuantizedConv3d:
    return QuantizedConv3d(conv, group_size, bits)


def _replace_in_sequence(
    seq: nn.Sequential,
    group_size: int,
    bits: int,
) -> None:
    """Replace Linear layers inside a Sequential in-place."""
    for i, layer in enumerate(seq.layers):
        if isinstance(layer, nn.Linear) and not isinstance(layer, QuantizedLinear):
            seq.layers[i] = QuantizedLinear(layer, group_size, bits)
        elif isinstance(layer, nn.Conv1d) and not isinstance(layer, QuantizedConv1d):
            seq.layers[i] = QuantizedConv1d(layer, group_size, bits)
        elif isinstance(layer, nn.Conv3d) and not isinstance(layer, QuantizedConv3d):
            seq.layers[i] = QuantizedConv3d(layer, group_size, bits)
        elif isinstance(layer, nn.Sequential):
            _replace_in_sequence(layer, group_size, bits)


def _replace_in_module(
    module: nn.Module,
    group_size: int,
    bits: int,
) -> int:
    """Recursively replace all Linear/Conv in `module` with quantized variants.

    Returns the number of layers quantized.
    """
    count = 0

    # WanAttentionBlock fields
    for attr_name in list(module.__dict__.keys()):
        # Skip private/MRO stuff
        if attr_name.startswith("_"):
            continue
        try:
            child = getattr(module, attr_name)
        except Exception:
            continue

        if isinstance(child, nn.Linear) and not isinstance(child, QuantizedLinear):
            setattr(module, attr_name, QuantizedLinear(child, group_size, bits))
            count += 1
        elif isinstance(child, nn.Conv1d) and not isinstance(child, QuantizedConv1d):
            setattr(module, attr_name, QuantizedConv1d(child, group_size, bits))
            count += 1
        elif isinstance(child, nn.Conv3d) and not isinstance(child, QuantizedConv3d):
            setattr(module, attr_name, QuantizedConv3d(child, group_size, bits))
            count += 1
        elif isinstance(child, nn.Sequential):
            _replace_in_sequence(child, group_size, bits)
        elif isinstance(child, list):
            for i, item in enumerate(child):
                if isinstance(item, nn.Linear) and not isinstance(
                    item, QuantizedLinear
                ):
                    child[i] = QuantizedLinear(item, group_size, bits)
                    count += 1
                elif isinstance(item, nn.Conv1d) and not isinstance(
                    item, QuantizedConv1d
                ):
                    child[i] = QuantizedConv1d(item, group_size, bits)
                    count += 1
                elif isinstance(item, nn.Conv3d) and not isinstance(
                    item, QuantizedConv3d
                ):
                    child[i] = QuantizedConv3d(item, group_size, bits)
                    count += 1
                elif isinstance(item, nn.Module):
                    count += _replace_in_module(item, group_size, bits)
        elif isinstance(child, nn.Module):
            # Recurse into sub-modules (self_attn, cross_attn, etc.)
            # Skip quant-wrappers to avoid re-wrapping; skip norm/modulation
            # layers that don't contain Linear/Conv weights.
            cls_name = type(child).__name__
            if cls_name not in (
                "QuantizedLinear", "QuantizedConv1d", "QuantizedConv3d",
                "WanLayerNorm", "WanRMSNorm", "ModulationAdd",
            ):
                count += _replace_in_module(child, group_size, bits)

    return count


def _restore_linear(ql: QuantizedLinear) -> nn.Linear:
    """Restore original nn.Linear from QuantizedLinear."""
    linear = nn.Linear(ql.in_features, ql.out_features, bias=ql.bias is not None)
    linear.weight = ql._quant_state.restore()
    if ql.bias is not None:
        linear.bias = ql.bias
    return linear


def _restore_conv1d(qc: QuantizedConv1d) -> nn.Conv1d:
    """Restore original nn.Conv1d."""
    conv = qc._conv
    conv.weight = qc._quant_state.restore()
    return conv


def _restore_conv3d(qc: QuantizedConv3d) -> nn.Conv3d:
    conv = qc._conv
    conv.weight = qc._quant_state.restore()
    return conv


def _restore_in_sequence(seq: nn.Sequential) -> None:
    """Replace QuantizedLinear/QuantizedConv back to originals in a Sequential."""
    for i, layer in enumerate(seq.layers):
        if isinstance(layer, QuantizedLinear):
            seq.layers[i] = _restore_linear(layer)
        elif isinstance(layer, QuantizedConv1d):
            seq.layers[i] = _restore_conv1d(layer)
        elif isinstance(layer, QuantizedConv3d):
            seq.layers[i] = _restore_conv3d(layer)
        elif isinstance(layer, nn.Sequential):
            _restore_in_sequence(layer)


def _restore_module(module: nn.Module) -> int:
    """Recursively restore QuantizedLinear/QuantizedConv back to originals.

    Returns number of layers restored.
    """
    count = 0
    for attr_name in list(module.__dict__.keys()):
        if attr_name.startswith("_"):
            continue
        try:
            child = getattr(module, attr_name)
        except Exception:
            continue

        if isinstance(child, QuantizedLinear):
            setattr(module, attr_name, _restore_linear(child))
            count += 1
        elif isinstance(child, QuantizedConv1d):
            setattr(module, attr_name, _restore_conv1d(child))
            count += 1
        elif isinstance(child, QuantizedConv3d):
            setattr(module, attr_name, _restore_conv3d(child))
            count += 1
        elif isinstance(child, nn.Sequential):
            _restore_in_sequence(child)
        elif isinstance(child, list):
            for i, item in enumerate(child):
                if isinstance(item, QuantizedLinear):
                    child[i] = _restore_linear(item)
                    count += 1
                elif isinstance(item, QuantizedConv1d):
                    child[i] = _restore_conv1d(item)
                    count += 1
                elif isinstance(item, QuantizedConv3d):
                    child[i] = _restore_conv3d(item)
                    count += 1
                elif isinstance(item, nn.Module):
                    count += _restore_module(item)
        elif isinstance(child, nn.Module):
            # Recurse into sub-modules (self_attn, cross_attn, etc.)
            cls_name = type(child).__name__
            if cls_name not in (
                "QuantizedLinear", "QuantizedConv1d", "QuantizedConv3d",
                "WanLayerNorm", "WanRMSNorm", "ModulationAdd",
            ):
                count += _restore_module(child)

    return count


# ════════════════════════════════════════════════════════════════════════════
#  Public API
# ════════════════════════════════════════════════════════════════════════════

def quantize_dit_tower(
    model: nn.Module,
    group_size: int = 32,
    bits: int = 8,
) -> int:
    """Quantize all Linear/Conv layers in a WanModel to int8 (in-place).

    Recursively walks the module tree and replaces every nn.Linear,
    nn.Conv1d, and nn.Conv3d with a quantized wrapper that stores the
    weight as int8 + float16 scales/biases and dequantizes on each
    forward pass.

    Only the DiT tower weights are quantized.  Norm weights, biases,
    RoPE frequency tables, and other small tensors stay in bf16.

    This is reversible via ``dequantize_dit_tower()``.

    Args:
        model: WanModel instance (or any nn.Module with Linear/Conv layers).
        group_size: quantization group size (default 32).
        bits: bit width (default 8).

    Returns:
        Number of layers quantized.
    """
    count = _replace_in_module(model, group_size, bits)
    # Also walk the blocks list explicitly in case they're in a list attr
    if hasattr(model, "blocks"):
        for i, block in enumerate(model.blocks):
            count += _replace_in_module(block, group_size, bits)
    return count


def dequantize_dit_tower(model: nn.Module) -> int:
    """Restore all QuantizedLinear/QuantizedConv layers to their original form.

    Reverses the effect of ``quantize_dit_tower()``.  The original bf16 weights
    are restored from the stashed copies.

    Args:
        model: WanModel instance previously passed to quantize_dit_tower().

    Returns:
        Number of layers restored.
    """
    count = _restore_module(model)
    if hasattr(model, "blocks"):
        for i, block in enumerate(model.blocks):
            count += _restore_module(block)
    return count


def memory_report(model: nn.Module) -> dict[str, Any]:
    """Walk a quantized model and report memory savings.

    Only accounts for layers that have a ``quant_state()`` method.

    Returns:
        Dict with:
            quantized_bytes:    total bytes of quantized weight storage.
            bf16_bytes:         total bytes of original bf16 weights.
            savings_bytes:      bf16_bytes - quantized_bytes.
            savings_percent:    (savings_bytes / bf16_bytes) * 100.
            quantized_layers:   number of quantized layers found.
    """
    quantized_bytes = 0
    bf16_bytes = 0
    quantized_layers = 0

    def _walk(m: nn.Module):
        nonlocal quantized_bytes, bf16_bytes, quantized_layers
        if hasattr(m, "quant_state"):
            qs = m.quant_state()
            quantized_bytes += m.memory_bytes_quantized()
            bf16_bytes += m.memory_bytes_bf16()
            quantized_layers += 1
        for attr_name in list(m.__dict__.keys()):
            if attr_name.startswith("_"):
                continue
            try:
                child = getattr(m, attr_name)
            except Exception:
                continue
            if isinstance(child, nn.Module):
                _walk(child)
            elif isinstance(child, list):
                for item in child:
                    if isinstance(item, nn.Module):
                        _walk(item)

    _walk(model)
    if hasattr(model, "blocks"):
        for block in model.blocks:
            _walk(block)

    if bf16_bytes == 0:
        return {
            "quantized_bytes": 0,
            "bf16_bytes": 0,
            "savings_bytes": 0,
            "savings_percent": 0.0,
            "quantized_layers": 0,
        }

    return {
        "quantized_bytes": quantized_bytes,
        "bf16_bytes": bf16_bytes,
        "savings_bytes": bf16_bytes - quantized_bytes,
        "savings_percent": round(
            100.0 * (bf16_bytes - quantized_bytes) / bf16_bytes, 2
        ),
        "quantized_layers": quantized_layers,
    }