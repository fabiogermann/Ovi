"""PyTorch CPU oracle: dump Ovi intermediates to .npz for parity gating.

    Brief: §8 (parity harness), §9 (per-phase acceptance gates)

Runs the ORIGINAL PyTorch Ovi modules on CPU (in a separate process so it does
not contend for the Mac GPU — brief §10) and dumps intermediate tensors to
`.npz`, which `tools/parity.py` compares against the MLX outputs.

Three tiers of dumps (brief §8):
  - Tier 1 (component): RoPE freq table, rope_apply_3d/1d, one self-attn, one
    fusion cross-attn block, modulation, one VAE decode. Seeded random inputs.
  - Tier 2 (tower/fusion): 30-layer tower / twin-tower, per-block hidden states
    + final latent, cached text embeds + random latent, few steps.
  - Tier 3 (end-to-end): one 720²/5s clip, fixed seed — decoded frames + audio.

Seeded inputs MUST be saved alongside outputs so MLX consumes identical inputs.
SCAFFOLD ONLY: stubs with docstrings — see brief §8.
"""

from __future__ import annotations

import argparse


def dump_rope(out_path: str, seed: int = 0) -> None:
    """Dump RoPE freq table + rope_apply_3d/1d outputs (Gate 1a)."""
    # TODO(brief §8): run PT RoPE on seeded inputs; np.savez inputs+outputs.
    raise NotImplementedError("dump_rope: see brief §8")


def dump_self_attn_block(out_path: str, seed: int = 0) -> None:
    """Dump one WanAttentionBlock self-attn path (Gate 1b)."""
    # TODO(brief §8): run one PT self-attn block; savez inputs+outputs.
    raise NotImplementedError("dump_self_attn_block: see brief §8")


def dump_fusion_block(out_path: str, seed: int = 0) -> None:
    """Dump one fusion cross-attn block (Gate 3a)."""
    # TODO(brief §8): run PT single_fusion_block_forward; savez inputs+outputs.
    raise NotImplementedError("dump_fusion_block: see brief §8")


def dump_vae_decode(out_path: str, seed: int = 0) -> None:
    """Dump one video/audio VAE decode (Phase 0 / Phase 4 gates)."""
    # TODO(brief §8): run PT VAE decode on a seeded latent; savez.
    raise NotImplementedError("dump_vae_decode: see brief §8")


def main(argv=None) -> int:
    """CLI: select which oracle dump(s) to produce."""
    parser = argparse.ArgumentParser(description="Ovi PT CPU oracle dumper (§8)")
    parser.add_argument("--gate", choices=["rope", "self_attn", "fusion", "vae"])
    parser.add_argument("--out-path")
    parser.add_argument("--seed", type=int, default=0)
    # TODO(brief §8): parse args and dispatch to the matching dump_* function.
    raise NotImplementedError("main: see brief §8")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
