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

SCAFFOLD ONLY: stubs with docstrings. No module bodies — see brief §5.2.
"""

from __future__ import annotations

import argparse


def permute_conv3d(w):
    """PT Conv3d weight (O, I, D, H, W) → MLX (O, D, H, W, I)."""
    # TODO(brief §5.2): np.transpose to MLX Conv3d layout.
    raise NotImplementedError("permute_conv3d: see brief §5.2")


def permute_conv1d(w):
    """PT Conv1d weight (O, I, K) → MLX (O, K, I)."""
    # TODO(brief §5.2): np.transpose to MLX Conv1d layout.
    raise NotImplementedError("permute_conv1d: see brief §5.2")


def build_name_map(subsystem: str) -> dict:
    """Return the 1:1 PT→MLX parameter-name mapping for a subsystem.

    subsystem ∈ {"dit", "video_vae", "audio_vae", "t5"}.
    """
    # TODO(brief §5.2): per-subsystem name remap table.
    raise NotImplementedError("build_name_map: see brief §5.2")


def convert_subsystem(pt_path: str, out_path: str, subsystem: str) -> None:
    """Load PT weights, permute convs, remap names (strict), save MLX safetensors."""
    # TODO(brief §5.2): load → permute → remap → assert strict coverage → save.
    raise NotImplementedError("convert_subsystem: see brief §5.2")


def main(argv=None) -> int:
    """CLI: convert one or more Ovi subsystems PT→MLX."""
    parser = argparse.ArgumentParser(description="Ovi PT→MLX weight converter (§5.2)")
    parser.add_argument("--subsystem", choices=["dit", "video_vae", "audio_vae", "t5"])
    parser.add_argument("--pt-path")
    parser.add_argument("--out-path")
    # TODO(brief §5.2): parse args and dispatch to convert_subsystem.
    raise NotImplementedError("main: see brief §5.2")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
