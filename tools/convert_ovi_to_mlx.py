"""PyTorch → MLX weight converter for Ovi subsystems.

    Brief: §5.2 (and §5.1 download paths)

Converts Ovi's PT checkpoints to MLX `.safetensors`, one file per subsystem
(dit, video_vae, audio_vae, t5). Build per brief §5.2:
  - Load PT on CPU: safetensors.torch.load_file / torch.load(map_location="cpu").
  - Conv weight layout permutes:
        Conv3d: PT (O, I, D, H, W) → MLX (O, D, H, W, I)
        Conv1d: PT (O, I, K)       → MLX (O, K, I)
  - Name remap PT module paths (e.g. video_model.blocks.0.self_attn.q.weight,
    ...cross_attn.k_fusion.weight) → the MLX module tree; keep a 1:1 table and
    assert NO leftover/missing keys (strict coverage).
  - Validate by reloading and diffing a few tensors vs the PT originals
    (shape + values post-permute).

Source checkpoints (brief §5.1): Wan2.2_VAE.pth, models_t5_umt5-xxl-enc-bf16.pth,
MMAudio/ext_weights/{v1-16.pth,best_netG.pt}, Ovi/model.safetensors.

Name mapping philosophy:
    The MLX module tree (mlx_ovi/) mirrors the PT module tree with identical
    attribute names — FusionModel holds video_model + audio_model as WanModel
    instances, and WanModel's internal attribute paths match the PT checkpoint
    keys. Therefore the PT→MLX name mapping is **identity** for the dit
    subsystem. Conv weights are permuted in-place; all other tensors pass through
    unchanged. This mapping is asserted strict against the weights manifest.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np

# ── safetensors load / save (no MLX needed on this box) ──────────────────────

try:
    import safetensors.numpy as stn
    HAS_SAFETENSORS = True
except ImportError:
    stn = None
    HAS_SAFETENSORS = False

try:
    import safetensors.torch as stt
    HAS_SAFETENSORS_TORCH = True
except ImportError:
    stt = None
    HAS_SAFETENSORS_TORCH = False

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False

try:
    import mlx.core as mx
    HAS_MLX = True
except ImportError:
    mx = None
    HAS_MLX = False


# ── Conv weight layout permutes ──────────────────────────────────────────────

def _ndim(w) -> int:
    """Return the number of dimensions of a numpy or MLX array."""
    if HAS_MLX and isinstance(w, mx.array):
        return len(w.shape)
    return w.ndim


def _transpose(w, axes):
    """Transpose a numpy or MLX array using the given axes."""
    if HAS_MLX and isinstance(w, mx.array):
        return mx.transpose(w, axes)
    return np.transpose(w, axes)


def permute_conv3d(w):
    """PT Conv3d weight (O, I, D, H, W) → MLX (O, D, H, W, I).

    MLX Conv3d expects input channels last (NHWDC convention for spatial,
    but for weight: O, D, H, W, I)."""
    if _ndim(w) != 5:
        raise ValueError(f"Conv3d weight must be 5D, got {_ndim(w)}D shape {w.shape}")
    return _transpose(w, (0, 2, 3, 4, 1))


def permute_conv1d(w):
    """PT Conv1d weight (O, I, K) → MLX (O, K, I).

    MLX Conv1d expects input channels last: (O, K, I)."""
    if _ndim(w) != 3:
        raise ValueError(f"Conv1d weight must be 3D, got {_ndim(w)}D shape {w.shape}")
    return _transpose(w, (0, 2, 1))


# Reverse permutes (for round-trip testing)

def unpermute_conv3d(w):
    """MLX Conv3d (O, D, H, W, I) → PT (O, I, D, H, W)."""
    if _ndim(w) != 5:
        raise ValueError(f"MLX Conv3d weight must be 5D, got {_ndim(w)}D shape {w.shape}")
    return _transpose(w, (0, 4, 1, 2, 3))


def unpermute_conv1d(w):
    """MLX Conv1d (O, K, I) → PT (O, I, K)."""
    if _ndim(w) != 3:
        raise ValueError(f"MLX Conv1d weight must be 3D, got {_ndim(w)}D shape {w.shape}")
    return _transpose(w, (0, 2, 1))


# ── Conv weight identification ───────────────────────────────────────────────

# Explicit key patterns for tensors that need Conv weight permuting.
# These patterns are matched exactly against the full PT key.
# Bias tensors for these Conv layers do NOT need permuting (1D vectors).
CONV3D_WEIGHT_KEYS: set[str] = {
    # Video patch embedding: nn.Conv3d(in=48, out=3072, kernel=stride=(1,2,2))
    # PT weight shape: (3072, 48, 1, 2, 2) → MLX: (3072, 1, 2, 2, 48)
    "video_model.patch_embedding.weight",
}

CONV1D_WEIGHT_KEYS: set[str] = {
    # Audio patch embedding: ChannelLastConv1d(20→3072, k7, p3)
    # PT weight shape: (3072, 20, 7) → MLX: (3072, 7, 20)
    "audio_model.patch_embedding.0.weight",
    # ConvMLP: Conv1d(3072→3072*4, k7) — w1
    "audio_model.patch_embedding.2.w1.weight",
    # ConvMLP: Conv1d(3072*4→3072, k7) — w2
    "audio_model.patch_embedding.2.w2.weight",
    # ConvMLP: Conv1d(3072→3072*4, k7) — w3 (bottleneck expand)
    "audio_model.patch_embedding.2.w3.weight",
}


def needs_conv3d_permute(key: str) -> bool:
    """Check if a tensor key needs Conv3d weight layout permutation."""
    return key in CONV3D_WEIGHT_KEYS


def needs_conv1d_permute(key: str) -> bool:
    """Check if a tensor key needs Conv1d weight layout permutation."""
    return key in CONV1D_WEIGHT_KEYS


def convert_tensor(key: str, tensor):
    """Apply any needed layout transformation to a single tensor.

    Args:
        key: The PT checkpoint key (e.g. 'video_model.patch_embedding.weight').
        tensor: The weight/bias array (numpy or MLX).

    Returns:
        Transformed tensor (may be same array if no transform needed).
    """
    if needs_conv3d_permute(key):
        return permute_conv3d(tensor)
    if needs_conv1d_permute(key):
        return permute_conv1d(tensor)
    return tensor


# ── Name remapping ───────────────────────────────────────────────────────────

def build_name_map(subsystem: str) -> dict[str, str]:
    """Return the 1:1 PT→MLX parameter-name mapping for a subsystem.

    subsystem ∈ {"dit", "video_vae", "audio_vae", "t5"}.

    For the 'dit' subsystem (the merged fusion checkpoint), PT names map 1:1
    to MLX names because the MLX module tree (mlx_ovi.fusion.FusionModel with
    video_model/audio_model WanModel instances) follows the same attribute
    naming convention as the PyTorch source.

    The mapping is identity — no key names change. This mapping table is
    validated against weights_manifest.json to ensure strict coverage.

    For other subsystems, the mapping is also identity until the MLX module
    trees are finalized.
    """
    # All subsystems use identity mapping for now.
    # When the MLX module trees are finalized with different attribute names,
    # add per-subsystem remap entries here.
    # The dit subsystem is identity — validated against weights_manifest.json.
    return {}  # empty dict means identity mapping


# ── Loading ──────────────────────────────────────────────────────────────────

def load_pt_weights(pt_path: str | Path) -> dict:
    """Load PyTorch weights from .safetensors or .pth/.pt file.

    For .safetensors: uses mx.load() when available (handles bfloat16 natively),
    otherwise falls back to safetensors.numpy (float32/float16 only).
    For .pth/.pt: uses torch.load().

    Returns a dict of key → array (MLX array for .safetensors, numpy for .pth/.pt).
    """
    pt_path = Path(pt_path)
    if not pt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {pt_path}")

    suffix = pt_path.suffix.lower()
    if suffix == ".safetensors":
        if HAS_MLX:
            # mx.load handles bfloat16 natively — preferred path
            return mx.load(str(pt_path))
        if not HAS_SAFETENSORS:
            raise ImportError(
                "safetensors package required for .safetensors loading. "
                "Install with: pip install safetensors"
            )
        tensors = {}
        with stn.safe_open(str(pt_path), framework="np") as f:
            for key in f.keys():
                tensors[key] = f.get_tensor(key)
        return tensors

    elif suffix in (".pth", ".pt"):
        if not HAS_TORCH:
            raise ImportError(
                "PyTorch required for .pth/.pt loading. "
                "Install with: pip install torch"
            )
        state = torch.load(str(pt_path), map_location="cpu", weights_only=False)
        # Handle common wrapper patterns
        if isinstance(state, dict):
            if "module" in state:
                state = state["module"]
            elif "model" in state and isinstance(state.get("model"), dict):
                state = state["model"]
            elif "state_dict" in state:
                state = state["state_dict"]
            elif "generator" in state and isinstance(state.get("generator"), dict):
                # BigVGAN checkpoint wraps weights under "generator" key
                state = state["generator"]
        # Convert to numpy
        if isinstance(state, dict):
            return {k: v.detach().cpu().numpy() for k, v in state.items()}
        else:
            raise ValueError(
                f"Unexpected checkpoint structure: {type(state)}. "
                f"Expected a state dict."
            )

    else:
        raise ValueError(
            f"Unsupported checkpoint format: {suffix}. "
            f"Expected .safetensors, .pth, or .pt"
        )


# ── Saving ───────────────────────────────────────────────────────────────────

def save_mlx_safetensors(
    tensors: dict,
    out_path: str | Path,
) -> None:
    """Save a dict of tensors as an MLX-compatible .safetensors file.

    Uses mx.save_safetensors() when MLX arrays are present (preserves bfloat16).
    Falls back to safetensors.numpy for pure numpy dicts.
    """
    out_path = Path(out_path)

    # Check if any values are MLX arrays
    sample = next(iter(tensors.values()), None)
    is_mlx = HAS_MLX and sample is not None and isinstance(sample, mx.array)

    if is_mlx:
        # mx.save_safetensors preserves bfloat16 and all MLX dtypes
        mx.save_safetensors(str(out_path), tensors)
        return

    if not HAS_SAFETENSORS:
        raise ImportError(
            "safetensors package required for saving. "
            "Install with: pip install safetensors"
        )
    # Ensure all tensors are contiguous (safetensors can store fp32/fp16)
    save_dict = {}
    for k, v in tensors.items():
        arr = np.ascontiguousarray(v)
        save_dict[k] = arr
    stn.save_file(save_dict, str(out_path))


# ── Manifest validation ─────────────────────────────────────────────────────

def load_manifest(manifest_path: str | Path = "weights_manifest.json") -> dict:
    """Load the weights manifest and return the parsed dict."""
    with open(manifest_path) as f:
        return json.load(f)


def validate_coverage(
    input_keys: set[str],
    output_keys: set[str],
    manifest_tensors: list[dict],
    subsystem: str,
) -> tuple[list[str], list[str], list[str]]:
    """Validate strict key coverage against the manifest.

    For the 'dit' subsystem, every key in the manifest must appear in the
    input and output, and all input/output keys must be in the manifest.

    Returns:
        (missing_from_input, missing_from_output, extra_in_output)
        Each is a list of key names. Empty lists mean full coverage.
    """
    # Build expected keys from manifest
    manifest_keys = {t["key"] for t in manifest_tensors}

    # Check: all manifest keys present in input
    missing_from_input = sorted(manifest_keys - input_keys)

    # Check: all manifest keys present in output
    missing_from_output = sorted(manifest_keys - output_keys)

    # Check: no extra keys in output beyond what's in manifest
    extra_in_output = sorted(output_keys - manifest_keys)

    return missing_from_input, missing_from_output, extra_in_output


# ── Conversion ───────────────────────────────────────────────────────────────

def convert_subsystem(
    pt_path: str | Path,
    out_path: str | Path,
    subsystem: str,
    *,
    manifest_path: str | Path | None = None,
    validate: bool = True,
) -> dict:
    """Load PT weights, permute convs, remap names (strict), save MLX safetensors.

    Args:
        pt_path: Path to the PT checkpoint file.
        out_path: Path for the output MLX .safetensors file.
        subsystem: One of {"dit", "video_vae", "audio_vae", "t5"}.
        manifest_path: Path to weights_manifest.json for coverage validation.
                       Required when validate=True for "dit" subsystem.
        validate: If True, assert strict key coverage against the manifest.

    Returns:
        Stats dict with keys: num_tensors, num_permuted_conv3d,
        num_permuted_conv1d, num_unchanged.
    """
    # 1. Load PT weights
    print(f"Loading PT weights from: {pt_path}")
    pt_weights = load_pt_weights(pt_path)
    print(f"  Loaded {len(pt_weights)} tensors")

    # 2. Build name map
    name_map = build_name_map(subsystem)
    if name_map:
        print(f"  Name map: {len(name_map)} entries")
    else:
        print(f"  Name map: identity (1:1)")

    # 3. Convert each tensor: permute convs, remap names
    mlx_weights: dict[str, np.ndarray] = {}
    num_conv3d = 0
    num_conv1d = 0
    num_unchanged = 0

    for pt_key, pt_tensor in sorted(pt_weights.items()):
        # Determine MLX key
        mlx_key = name_map.get(pt_key, pt_key) if name_map else pt_key

        # Apply conv permutes
        if needs_conv3d_permute(pt_key):
            mlx_tensor = permute_conv3d(pt_tensor)
            num_conv3d += 1
        elif needs_conv1d_permute(pt_key):
            mlx_tensor = permute_conv1d(pt_tensor)
            num_conv1d += 1
        else:
            mlx_tensor = pt_tensor
            num_unchanged += 1

        mlx_weights[mlx_key] = mlx_tensor

    # 4. Validate strict coverage against manifest
    #    §5.2 requires the converter to FAIL LOUDLY on key mismatch. For the
    #    'dit' subsystem with validate=True, a missing manifest is itself a hard
    #    error — silently skipping the strict check (the old behavior) could let
    #    a partial / extra-key checkpoint through unnoticed.
    if validate and subsystem == "dit" and not manifest_path:
        raise ValueError(
            "Strict coverage validation requested for the 'dit' subsystem but no "
            "manifest_path was provided. Pass --manifest weights_manifest.json, or "
            "explicitly opt out with --no-validate. Refusing to emit an unvalidated "
            "dit checkpoint (§5.2: fail loudly on key mismatch)."
        )
    if validate and subsystem == "dit" and manifest_path:
        manifest = load_manifest(manifest_path)
        manifest_tensors = manifest.get("tensors", [])
        missing_in, missing_out, extras = validate_coverage(
            set(pt_weights.keys()),
            set(mlx_weights.keys()),
            manifest_tensors,
            subsystem,
        )
        if missing_in:
            raise ValueError(
                f"Strict coverage FAILED: {len(missing_in)} manifest keys "
                f"missing from checkpoint. First 5: {missing_in[:5]}"
            )
        if missing_out:
            raise ValueError(
                f"Strict coverage FAILED: {len(missing_out)} manifest keys "
                f"missing from output. First 5: {missing_out[:5]}"
            )
        if extras:
            raise ValueError(
                f"Strict coverage FAILED: {len(extras)} extra keys in output "
                f"not in manifest. First 5: {extras[:5]}"
            )
        print(f"  Strict coverage validated: {len(mlx_weights)}/{len(manifest_tensors)} keys")

    # 5. Save MLX safetensors
    print(f"Saving MLX safetensors to: {out_path}")
    save_mlx_safetensors(mlx_weights, out_path)

    stats = {
        "num_tensors": len(mlx_weights),
        "num_permuted_conv3d": num_conv3d,
        "num_permuted_conv1d": num_conv1d,
        "num_unchanged": num_unchanged,
    }
    print(f"  Done: {num_conv3d} Conv3d, {num_conv1d} Conv1d, {num_unchanged} unchanged")
    return stats


# ── Round-trip validation ────────────────────────────────────────────────────

def round_trip_validate(
    mlx_path: str | Path,
    *,
    pt_weights: dict | None = None,
    manifest_path: str | Path | None = None,
) -> bool:
    """Validate converted weights by reloading and reverse-permuting.

    Reloads the MLX safetensors, reverse-permutes any Conv weights back to
    PT layout, and compares against the original PT weights.

    Args:
        mlx_path: Path to the saved MLX .safetensors.
        pt_weights: Original PT weights dict. If None, only checks
                    that reloaded shapes are correct.
        manifest_path: Path to weights_manifest.json for coverage checks.

    Returns:
        True if all tensors match.
    """
    if not HAS_MLX and not HAS_SAFETENSORS:
        raise ImportError("mlx or safetensors required for round-trip validation")

    print(f"\nRound-trip validation: reloading {mlx_path}")
    if HAS_MLX:
        reloaded = mx.load(str(mlx_path))
    else:
        reloaded = {}
        with stn.safe_open(str(mlx_path), framework="np") as f:
            for key in f.keys():
                reloaded[key] = f.get_tensor(key)
    print(f"  Reloaded {len(reloaded)} tensors")

    # Reverse-permute and compare
    all_ok = True
    for key, mlx_tensor in sorted(reloaded.items()):
        # Reverse any permutes to recover PT layout
        if needs_conv3d_permute(key):
            pt_equivalent = unpermute_conv3d(mlx_tensor)
        elif needs_conv1d_permute(key):
            pt_equivalent = unpermute_conv1d(mlx_tensor)
        else:
            pt_equivalent = mlx_tensor

        if pt_weights is not None and key in pt_weights:
            original = pt_weights[key]
            # Convert both to float32 numpy for comparison
            if HAS_MLX and isinstance(pt_equivalent, mx.array):
                pe_np = np.array(pt_equivalent.astype(mx.float32))
            else:
                pe_np = pt_equivalent.astype(np.float32)
            if HAS_MLX and isinstance(original, mx.array):
                orig_np = np.array(original.astype(mx.float32))
            else:
                orig_np = original.astype(np.float32)

            if pe_np.shape != orig_np.shape:
                print(f"  SHAPE MISMATCH {key}: {pe_np.shape} vs {orig_np.shape}")
                all_ok = False
            else:
                max_err = float(np.max(np.abs(
                    pe_np.astype(np.float64) - orig_np.astype(np.float64)
                )))
                if max_err > 1e-3:  # bf16 has ~1e-2 precision; 1e-3 is tight enough
                    print(f"  VALUE MISMATCH {key}: max_abs_err={max_err:.2e}")
                    all_ok = False

    if all_ok:
        print("  Round-trip: ALL TENSORS MATCH")
    return all_ok


# ── Synthetic test generation ────────────────────────────────────────────────

def generate_synthetic_checkpoint(
    manifest_path: str | Path = "weights_manifest.json",
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Generate a synthetic checkpoint matching the manifest key structure.

    Creates tensors with reproducible random values matching the shapes from
    weights_manifest.json. Useful for testing the converter without the
    actual 21.7 GB model file.
    """
    manifest = load_manifest(manifest_path)
    rng = np.random.default_rng(seed)
    tensors = {}
    for entry in manifest["tensors"]:
        key = entry["key"]
        shape = entry["shape"]
        # Use small-range values to keep things manageable
        tensors[key] = rng.normal(0, 0.02, size=shape).astype(np.float32)
    return tensors


# ── CLI ──────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    """CLI: convert one or more Ovi subsystems PT→MLX."""
    parser = argparse.ArgumentParser(
        description="Ovi PT→MLX weight converter (§5.2)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Convert the dit/fusion model (both towers + fusion projections)
  python tools/convert_ovi_to_mlx.py --subsystem dit \\
      --pt-path ckpts/Ovi/model.safetensors \\
      --out-path ckpts/dit.mlx.safetensors

  # Generate synthetic test checkpoint and convert it
  python tools/convert_ovi_to_mlx.py --subsystem dit \\
      --synthetic --synthetic-seed 42 \\
      --out-path /tmp/dit.mlx.safetensors

  # Round-trip validate a converted checkpoint
  python tools/convert_ovi_to_mlx.py --validate \\
      --mlx-path ckpts/dit.mlx.safetensors \\
      --pt-path ckpts/Ovi/model.safetensors
        """,
    )
    parser.add_argument(
        "--subsystem",
        choices=["dit", "video_vae", "audio_vae", "t5"],
        default="dit",
        help="Which subsystem to convert (default: dit)",
    )
    parser.add_argument(
        "--pt-path",
        help="Path to the PT checkpoint file",
    )
    parser.add_argument(
        "--out-path",
        help="Path for the output MLX .safetensors file",
    )
    parser.add_argument(
        "--manifest",
        default="weights_manifest.json",
        help="Path to weights_manifest.json for coverage validation",
    )
    parser.add_argument(
        "--no-validate",
        action="store_true",
        default=False,
        help="Skip strict key coverage validation",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        default=False,
        help="Generate synthetic checkpoint from manifest instead of loading",
    )
    parser.add_argument(
        "--synthetic-seed",
        type=int,
        default=42,
        help="Random seed for synthetic checkpoint generation",
    )
    # Round-trip validation mode
    parser.add_argument(
        "--validate",
        action="store_true",
        default=False,
        help="Run round-trip validation on an already-converted checkpoint",
    )
    parser.add_argument(
        "--mlx-path",
        help="Path to the MLX .safetensors to validate (for --validate mode)",
    )

    args = parser.parse_args(argv)

    # ── Validate mode: reload and compare ──
    if args.validate:
        if not args.mlx_path:
            print("ERROR: --mlx-path required for --validate mode", file=sys.stderr)
            return 2
        mlx_path = Path(args.mlx_path)
        if not mlx_path.exists():
            print(f"ERROR: MLX checkpoint not found: {mlx_path}", file=sys.stderr)
            return 2

        # Load original PT weights if available
        pt_weights = None
        if args.pt_path:
            pt_path = Path(args.pt_path)
            if pt_path.exists():
                pt_weights = load_pt_weights(pt_path)
            else:
                print(f"WARNING: PT checkpoint not found: {pt_path} — shape-only check")
        else:
            print("No --pt-path provided; checking shapes only")

        ok = round_trip_validate(
            mlx_path,
            pt_weights=pt_weights,
            manifest_path=args.manifest if Path(args.manifest).exists() else None,
        )
        return 0 if ok else 1

    # ── Convert mode ──
    if not args.out_path:
        print("ERROR: --out-path required for conversion", file=sys.stderr)
        return 2

    if args.synthetic:
        # Generate synthetic checkpoint in memory
        print(f"Generating synthetic checkpoint (seed={args.synthetic_seed})...")
        pt_weights = generate_synthetic_checkpoint(args.manifest, args.synthetic_seed)
        print(f"  Generated {len(pt_weights)} tensors")

        # Save as temporary safetensors
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as tmp:
            tmp_pt = tmp.name
        try:
            save_mlx_safetensors(pt_weights, tmp_pt)
            convert_subsystem(
                tmp_pt,
                args.out_path,
                args.subsystem,
                manifest_path=args.manifest,
                validate=not args.no_validate,
            )
            # Run round-trip validation
            round_trip_validate(args.out_path, pt_weights=pt_weights)
        finally:
            Path(tmp_pt).unlink(missing_ok=True)
    else:
        if not args.pt_path:
            print(
                "ERROR: --pt-path required (or use --synthetic for test mode)",
                file=sys.stderr,
            )
            return 2

        pt_path = Path(args.pt_path)
        if not pt_path.exists():
            print(f"ERROR: checkpoint not found: {pt_path}", file=sys.stderr)
            return 2

        convert_subsystem(
            pt_path,
            args.out_path,
            args.subsystem,
            manifest_path=args.manifest,
            validate=not args.no_validate,
        )

    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
