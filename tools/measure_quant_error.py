#!/usr/bin/env python3
"""measure_quant_error.py — Isolated quantization error measurement for Ovi DiT towers.

Measures the numerical impact of 8-bit weight quantization on the DiT towers
in isolation — NOT during fidelity validation (per Ovi_MLX_port_plan.md §12).

Workflow:
  1. Load a WanModel (video or audio tower) with bf16 weights.
  2. Create a synthetic test input (random latents + text context + timestep).
  3. Run a forward pass with bf16 weights → capture intermediate outputs
     at every block (pre-head).
  4. Quantize the model with quantize_dit_tower().
  5. Run the same forward pass with quantized weights → capture same outputs.
  6. Compare per-layer: max_abs_err, MSE, cosine_similarity, SQNR.
  7. Report aggregate statistics + memory savings.

This script is designed to run on Mac (MLX-native). It does NOT import
PyTorch — it only measures quantized vs bf16 within MLX itself.

Usage:
    python tools/measure_quant_error.py \
        --weights ckpts/ovi_dit_mlx.safetensors \
        --tower video \
        --output results/quant_error_video.json

    python tools/measure_quant_error.py \
        --weights ckpts/ovi_dit_mlx.safetensors \
        --tower audio \
        --output results/quant_error_audio.json

    python tools/measure_quant_error.py \
        --weights ckpts/ovi_dit_mlx.safetensors \
        --tower both \
        --output results/quant_error_report.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np


# ════════════════════════════════════════════════════════════════════════════
#  Test input generation (deterministic, reproducible)
# ════════════════════════════════════════════════════════════════════════════

def _seed_everything(seed: int = 42) -> None:
    """Seed all random number generators for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    mx.random.seed(seed)


def generate_video_test_input(
    batch_size: int = 1,
    dim: int = 3072,
    text_len: int = 512,
    text_dim: int = 4096,
    in_dim: int = 48,
    frames: int = 4,
    height: int = 64,
    width: int = 64,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate synthetic video-tower test inputs.

    Returns a dict with keys matching WanModel.forward() / prepare_transformer_block_kwargs.
    """
    _seed_everything(seed)

    # Latent: [C_in, F, H, W] per sample
    video_x = [
        mx.random.normal((in_dim, frames, height, width), dtype=mx.bfloat16)
        for _ in range(batch_size)
    ]

    # Timestep: [B]
    t = mx.array([0.5] * batch_size, dtype=mx.bfloat16)

    # Text context: [L_text, text_dim] per sample (random, mimicking T5 output)
    context = [
        mx.random.normal((text_len, text_dim), dtype=mx.bfloat16)
        for _ in range(batch_size)
    ]

    # Compute seq_len from grid sizes
    # Video: patch_size=(1,2,2), so F' = F, H' = H/2, W' = W/2
    f_patches = frames
    h_patches = height // 2
    w_patches = width // 2
    seq_len = f_patches * h_patches * w_patches

    return {
        "x": video_x,
        "t": t,
        "context": context,
        "seq_len": seq_len,
        "grid_info": {
            "frames": frames,
            "height": height,
            "width": width,
            "f_patches": f_patches,
            "h_patches": h_patches,
            "w_patches": w_patches,
            "seq_len": seq_len,
        },
    }


def generate_audio_test_input(
    batch_size: int = 1,
    dim: int = 3072,
    text_len: int = 512,
    text_dim: int = 4096,
    in_dim: int = 20,
    audio_len: int = 256,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate synthetic audio-tower test inputs.

    Returns a dict with keys matching WanModel.forward() / prepare_transformer_block_kwargs.
    """
    _seed_everything(seed)

    # Latent: [L, C_in] per sample  (C_in=20 for audio)
    audio_x = [
        mx.random.normal((audio_len, in_dim), dtype=mx.bfloat16)
        for _ in range(batch_size)
    ]

    t = mx.array([0.5] * batch_size, dtype=mx.bfloat16)

    context = [
        mx.random.normal((text_len, text_dim), dtype=mx.bfloat16)
        for _ in range(batch_size)
    ]

    # Audio: patch_size=(1,), so seq_len = audio_len (Conv1d may change it)
    # For simplicity, use audio_len as seq_len; the model will handle padding.
    seq_len = audio_len

    return {
        "x": audio_x,
        "t": t,
        "context": context,
        "seq_len": seq_len,
        "grid_info": {
            "audio_len": audio_len,
            "seq_len": seq_len,
        },
    }


# ════════════════════════════════════════════════════════════════════════════
#  Per-block output capture (hooks into the block loop)
# ════════════════════════════════════════════════════════════════════════════

class BlockOutputCapture:
    """Capture the hidden state after each DiT block for comparison.

    Inserted as a wrapper around each block's forward pass.  Stores the
    output tensor as a numpy array (detached from the MLX computation graph).

    Usage:
        capture = BlockOutputCapture()
        for i, block in enumerate(model.blocks):
            x = block(x, **kwargs)
            capture.record(i, x)
        capture.finalize()  # force evaluation
    """

    def __init__(self):
        self.outputs: dict[int, mx.array] = {}

    def record(self, block_idx: int, x: mx.array) -> None:
        """Record the hidden state after block `block_idx`.

        Stores a reference — actual evaluation happens at finalize().
        """
        self.outputs[block_idx] = x

    def evaluate(self) -> dict[int, Any]:
        """Force evaluation and convert to numpy."""
        result = {}
        for idx, arr in self.outputs.items():
            result[idx] = mx.eval(arr)
        return result

    def as_numpy(self) -> dict[int, Any]:
        """Force evaluation and return as numpy arrays."""
        result = {}
        for idx, arr in self.outputs.items():
            evaled = mx.eval(arr)
            result[idx] = evaled if hasattr(evaled, '__array__') else evaled
        return result


def _capture_forward_pass(
    model,
    test_input: dict,
    capture: BlockOutputCapture | None = None,
) -> list[Any]:
    """Run a forward pass, optionally capturing per-block outputs.

    Args:
        model: WanModel instance.
        test_input: dict with keys x, t, context, seq_len.
        capture: if not None, records per-block hidden states.

    Returns:
        List of per-sample output tensors (from post_transformer_block_out).
    """
    x_emb, e, kwargs = model.prepare_transformer_block_kwargs(
        x=test_input["x"],
        t=test_input["t"],
        context=test_input["context"],
        seq_len=test_input["seq_len"],
    )

    for i, block in enumerate(model.blocks):
        x_emb = block(x_emb, **kwargs)
        if capture is not None:
            capture.record(i, x_emb)

    outputs = model.post_transformer_block_out(x_emb, kwargs["grid_sizes"], e)
    return outputs


# ════════════════════════════════════════════════════════════════════════════
#  Error metrics (pure numpy, matches parity.py conventions)
# ════════════════════════════════════════════════════════════════════════════

def _to_numpy(arr: Any) -> Any:
    """Ensure an mx.array is evaluated and converted to numpy."""
    if hasattr(arr, '__array__'):
        return np.array(arr).astype(np.float64)
    return np.asarray(arr, dtype=np.float64)


def max_abs_error(a: Any, b: Any) -> float:
    """Maximum absolute element-wise difference."""
    an = _to_numpy(a).ravel()
    bn = _to_numpy(b).ravel()
    if an.size == 0:
        return 0.0
    return float(max(abs(an - bn)))


def mean_abs_error(a: Any, b: Any) -> float:
    """Mean absolute error (L1)."""
    an = _to_numpy(a).ravel()
    bn = _to_numpy(b).ravel()
    if an.size == 0:
        return 0.0
    return float(np.mean(np.abs(an - bn)))


def mse(a: Any, b: Any) -> float:
    """Mean squared error (L2)."""
    an = _to_numpy(a).ravel()
    bn = _to_numpy(b).ravel()
    if an.size == 0:
        return 0.0
    return float(np.mean((an - bn) ** 2))


def cosine_similarity(a: Any, b: Any) -> float:
    """Cosine similarity between flattened tensors."""
    an = _to_numpy(a).ravel()
    bn = _to_numpy(b).ravel()
    na = float(np.linalg.norm(an))
    nb = float(np.linalg.norm(bn))
    if na < 1e-30 or nb < 1e-30:
        return 1.0
    return float(np.dot(an, bn) / (na * nb))


def sqnr_db(a: Any, b: Any) -> float:
    """Signal-to-quantization-noise ratio in dB.

    SQNR = 10 * log10( signal_power / noise_power )
    where signal = a, noise = a - b.
    """
    an = _to_numpy(a).ravel()
    bn = _to_numpy(b).ravel()
    noise = an - bn
    signal_power = float(np.mean(an ** 2))
    noise_power = float(np.mean(noise ** 2))
    if noise_power < 1e-30:
        return float("inf")
    if signal_power < 1e-30:
        return 0.0
    return float(10.0 * np.log10(signal_power / noise_power))


# ════════════════════════════════════════════════════════════════════════════
#  Per-layer comparison
# ════════════════════════════════════════════════════════════════════════════

def compare_block_outputs(
    bf16_outputs: dict[int, Any],
    quant_outputs: dict[int, Any],
) -> dict[str, Any]:
    """Compare per-block hidden states between bf16 and quantized runs.

    Args:
        bf16_outputs:  {block_idx: mx.array} from bf16 run.
        quant_outputs: {block_idx: mx.array} from quantized run.

    Returns:
        Dict with per_layer details + aggregate summary.
    """
    per_layer: dict[int, dict] = {}
    max_abs_err_overall = 0.0
    mae_overall = 0.0
    mse_overall = 0.0
    cos_sim_overall = 1.0
    sqnr_overall = float("inf")

    common_indices = sorted(set(bf16_outputs) & set(quant_outputs))
    if not common_indices:
        return {
            "per_layer": {},
            "aggregate": {"error": "no common block indices"},
            "num_layers_compared": 0,
        }

    total_elements = 0
    total_abs_err = 0.0
    total_sq_err = 0.0
    total_signal_power = 0.0
    total_noise_power = 0.0

    for idx in common_indices:
        bf16_arr = _to_numpy(bf16_outputs[idx])
        quant_arr = _to_numpy(quant_outputs[idx])

        mae = mean_abs_error(bf16_arr, quant_arr)
        mse_val = mse(bf16_arr, quant_arr)
        cos_sim = cosine_similarity(bf16_arr, quant_arr)
        sqnr = sqnr_db(bf16_arr, quant_arr)
        max_err = max_abs_error(bf16_arr, quant_arr)

        per_layer[idx] = {
            "max_abs_err": float(max_err),
            "mean_abs_err": float(mae),
            "mse": float(mse_val),
            "cosine_similarity": float(cos_sim),
            "sqnr_db": float(sqnr) if math.isfinite(sqnr) else None,
            "shape": list(bf16_arr.shape),
        }

        # Accumulate for aggregate
        n = int(bf16_arr.size)
        total_elements += n
        total_abs_err += mae * n
        total_sq_err += mse_val * n

        noise = bf16_arr - quant_arr
        total_signal_power += float(np.sum(bf16_arr ** 2))
        total_noise_power += float(np.sum(noise ** 2))

        max_abs_err_overall = max(max_abs_err_overall, max_err)

    # Aggregate metrics
    aggregate = {
        "max_abs_err_worst": float(max_abs_err_overall),
        "mean_abs_err_weighted": float(total_abs_err / total_elements) if total_elements else 0.0,
        "mse_weighted": float(total_sq_err / total_elements) if total_elements else 0.0,
        "rmse_weighted": float(math.sqrt(total_sq_err / total_elements)) if total_elements else 0.0,
        "sqnr_db": (
            float(10.0 * np.log10(total_signal_power / total_noise_power))
            if total_noise_power > 1e-30 and total_signal_power > 1e-30
            else (float("inf") if total_noise_power < 1e-30 else 0.0)
        ),
    }

    return {
        "per_layer": per_layer,
        "aggregate": aggregate,
        "num_layers_compared": len(common_indices),
    }


# ════════════════════════════════════════════════════════════════════════════
#  Main orchestration
# ════════════════════════════════════════════════════════════════════════════

def measure_tower_quantization_error(
    model,
    test_input: dict,
    tower_name: str = "unknown",
) -> dict[str, Any]:
    """Measure quantization error for one DiT tower.

    1. Run bf16 forward pass with block-output capture.
    2. Quantize the model.
    3. Run quantized forward pass with block-output capture.
    4. Compare per-block outputs.
    5. Restore model to bf16.

    Args:
        model: WanModel instance with weights loaded.
        test_input: dict from generate_*_test_input().
        tower_name: human-readable label for reporting.

    Returns:
        Dict with comparison results, timing, and memory info.
    """
    from mlx_ovi.quantize import (
        quantize_dit_tower,
        dequantize_dit_tower,
        memory_report,
    )

    # ── Step 1: bf16 forward pass with capture ──
    t0 = time.perf_counter()
    capture_bf16 = BlockOutputCapture()
    _capture_forward_pass(model, test_input, capture=capture_bf16)
    bf16_outputs = capture_bf16.as_numpy()
    mx.eval(*bf16_outputs.values()) if bf16_outputs else None
    t_bf16 = time.perf_counter() - t0

    # ── Step 2: Quantize ──
    t_quant_start = time.perf_counter()
    n_quantized = quantize_dit_tower(model, group_size=32, bits=8)
    mem = memory_report(model)
    t_quant = time.perf_counter() - t_quant_start

    # ── Step 3: Quantized forward pass with capture ──
    t0 = time.perf_counter()
    capture_quant = BlockOutputCapture()
    _capture_forward_pass(model, test_input, capture=capture_quant)
    quant_outputs = capture_quant.as_numpy()
    mx.eval(*quant_outputs.values()) if quant_outputs else None
    t_quant_fwd = time.perf_counter() - t0

    # ── Step 4: Compare ──
    comparison = compare_block_outputs(bf16_outputs, quant_outputs)

    # ── Step 5: Restore ──
    n_restored = dequantize_dit_tower(model)

    return {
        "tower": tower_name,
        "layers_quantized": n_quantized,
        "layers_restored": n_restored,
        "memory_report": mem,
        "comparison": comparison,
        "timing": {
            "bf16_forward_s": round(t_bf16, 4),
            "quantize_s": round(t_quant, 4),
            "quantized_forward_s": round(t_quant_fwd, 4),
        },
        "test_config": test_input.get("grid_info", {}),
    }


def run_full_report(
    weights_path: str | Path,
    tower: str = "both",
    output_path: str | Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run quantization error measurement for one or both DiT towers.

    Args:
        weights_path: path to the converted MLX safetensors file.
        tower: "video", "audio", or "both".
        output_path: if set, write JSON report here.
        seed: random seed for reproducibility.

    Returns:
        Full report dict.
    """
    from mlx_ovi.dit import WanModel

    results: dict[str, Any] = {
        "weights_path": str(weights_path),
        "seed": seed,
        "towers": {},
    }

    # ── Video tower ──
    if tower in ("video", "both"):
        print(f"[1/2] Video tower: building model and loading weights from {weights_path} ...")
        video_model = WanModel(
            modality="video",
            dim=3072,
            ffn_dim=14336,
            num_heads=24,
            num_layers=30,
            freq_dim=256,
            in_dim=48,
            out_dim=48,
            text_len=512,
            patch_size=(1, 2, 2),
        )
        video_model.load_weights(str(weights_path), strict=False)
        print("       weights loaded.")

        test_input = generate_video_test_input(seed=seed)
        print(f"       test input: {test_input['grid_info']}")

        result = measure_tower_quantization_error(
            video_model, test_input, tower_name="video",
        )
        results["towers"]["video"] = result
        print(f"       done — {result['layers_quantized']} layers quantized, "
              f"aggregate SQNR: {result['comparison']['aggregate'].get('sqnr_db', 'N/A')} dB")

    # ── Audio tower ──
    if tower in ("audio", "both"):
        print(f"[{'2/2' if tower == 'both' else '1/1'}] Audio tower: building model and loading weights ...")
        audio_model = WanModel(
            modality="audio",
            dim=3072,
            ffn_dim=14336,
            num_heads=24,
            num_layers=30,
            freq_dim=256,
            in_dim=20,
            out_dim=20,
            text_len=512,
            patch_size=(1,),
        )
        audio_model.load_weights(str(weights_path), strict=False)
        print("       weights loaded.")

        test_input = generate_audio_test_input(seed=seed)
        print(f"       test input: {test_input['grid_info']}")

        result = measure_tower_quantization_error(
            audio_model, test_input, tower_name="audio",
        )
        results["towers"]["audio"] = result
        print(f"       done — {result['layers_quantized']} layers quantized, "
              f"aggregate SQNR: {result['comparison']['aggregate'].get('sqnr_db', 'N/A')} dB")

    # ── Write output ──
    if output_path:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\nReport written to {out_path}")

    return results


# ════════════════════════════════════════════════════════════════════════════
#  CLI
# ════════════════════════════════════════════════════════════════════════════

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Measure 8-bit DiT quantization error in isolation.",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        required=True,
        help="Path to the converted MLX safetensors file (e.g., ckpts/ovi_dit_mlx.safetensors).",
    )
    parser.add_argument(
        "--tower",
        choices=["video", "audio", "both"],
        default="both",
        help="Which DiT tower to measure (default: both).",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Path to write the JSON report (default: stdout summary only).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible test inputs (default: 42).",
    )
    args = parser.parse_args(argv)

    if not args.weights.is_file():
        print(f"ERROR: weights file not found: {args.weights}", file=sys.stderr)
        return 2

    report = run_full_report(
        weights_path=args.weights,
        tower=args.tower,
        output_path=args.output,
        seed=args.seed,
    )

    # Print summary to stdout
    print("\n" + "=" * 72)
    print("  Ovi DiT 8-bit Quantization Error Report")
    print("=" * 72)
    for tower_name, tower_result in report["towers"].items():
        comp = tower_result["comparison"]
        agg = comp.get("aggregate", {})
        mem = tower_result.get("memory_report", {})
        timing = tower_result.get("timing", {})

        print(f"\n  ── {tower_name} tower ──")
        print(f"    Layers quantized:       {tower_result['layers_quantized']}")
        print(f"    Layers compared:        {comp['num_layers_compared']}")
        print(f"    BF16 weight bytes:      {mem.get('bf16_bytes', 'N/A'):,}")
        print(f"    Quantized weight bytes: {mem.get('quantized_bytes', 'N/A'):,}")
        print(f"    Memory savings:         {mem.get('savings_percent', 'N/A')}%")
        print(f"    Aggregate metrics:")
        print(f"      Worst max_abs_err:    {agg.get('max_abs_err_worst', 'N/A')}")
        print(f"      Weighted mean_abs_err:{agg.get('mean_abs_err_weighted', 'N/A')}")
        print(f"      Weighted RMSE:        {agg.get('rmse_weighted', 'N/A')}")
        print(f"      Aggregate SQNR (dB):  {agg.get('sqnr_db', 'N/A')}")
        print(f"    Timing:")
        print(f"      BF16 forward:         {timing.get('bf16_forward_s', 'N/A')} s")
        print(f"      Quantize:             {timing.get('quantize_s', 'N/A')} s")
        print(f"      Quantized forward:    {timing.get('quantized_forward_s', 'N/A')} s")

        # Per-layer detail (first 3 + last 3)
        per_layer = comp.get("per_layer", {})
        if per_layer:
            indices = sorted(per_layer.keys())
            show_indices = indices[:3] + (indices[-3:] if len(indices) > 6 else [])
            print(f"\n    Per-layer SQNR (sample of {len(indices)} layers):")
            for idx in show_indices:
                layer = per_layer[idx]
                sqnr_str = f"{layer['sqnr_db']:.2f}" if layer['sqnr_db'] is not None else "inf"
                print(f"      block {idx:>2d}:  SQNR={sqnr_str:>8s} dB  "
                      f"max_err={layer['max_abs_err']:.2e}  "
                      f"cos_sim={layer['cosine_similarity']:.6f}")

    print("\n" + "=" * 72)
    print("  Note: This is a quantization error measurement ONLY.")
    print("  Do NOT apply quantization during fidelity validation (§12).")
    print("=" * 72)

    return 0


if __name__ == "__main__":
    sys.exit(main())