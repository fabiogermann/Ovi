"""Pure-numpy parity comparator for MLX-vs-PT-oracle tensors.

    Brief: §8 (parity harness + tolerances)

Loads oracle `.npz` dumps (from tools/pt_oracle.py) and the corresponding MLX
outputs, then computes the metrics that drive each phase's acceptance gate.
Pure numpy — no torch, no mlx — so it can run anywhere.

Tolerances (brief §8, pin with stakeholders):
  - fp32 path: max-abs-err ≤ 1e-4 per component.
  - bf16 path: max-abs-err ≤ ~1e-2; relative cosine similarity ≥ 0.999 on
    block outputs.
  - end-to-end video: PSNR ≥ 30 dB; audio: correlation ≥ 0.99 / no audible desync.

A component that fails its gate BLOCKS the phase (brief §8).
SCAFFOLD ONLY: stubs with docstrings — see brief §8.
"""

from __future__ import annotations

import argparse


def max_abs_err(a, b) -> float:
    """Maximum absolute element-wise error between two arrays."""
    # TODO(brief §8): np.max(np.abs(a - b)).
    raise NotImplementedError("max_abs_err: see brief §8")


def cosine_similarity(a, b) -> float:
    """Flattened cosine similarity (bf16 block-output gate)."""
    # TODO(brief §8): dot(a,b) / (||a|| ||b||) over flattened arrays.
    raise NotImplementedError("cosine_similarity: see brief §8")


def psnr(ref, test) -> float:
    """Peak signal-to-noise ratio in dB (end-to-end video gate, ≥30 dB)."""
    # TODO(brief §8): 20*log10(peak) - 10*log10(mse).
    raise NotImplementedError("psnr: see brief §8")


def waveform_correlation(ref, test) -> float:
    """Pearson correlation of two waveforms (audio gate, ≥0.99)."""
    # TODO(brief §8): np.corrcoef of aligned waveforms.
    raise NotImplementedError("waveform_correlation: see brief §8")


def compare_npz(oracle_path: str, mlx_path: str, *, mode: str = "fp32") -> dict:
    """Load two .npz dumps, compute metrics per key, return a pass/fail report.

    mode ∈ {"fp32", "bf16", "video", "audio"} selects the tolerance set (§8).
    """
    # TODO(brief §8): load both, match keys, compute metrics, apply tolerances.
    raise NotImplementedError("compare_npz: see brief §8")


def main(argv=None) -> int:
    """CLI: compare an oracle dump against an MLX dump and report gate status."""
    parser = argparse.ArgumentParser(description="Ovi MLX-vs-PT parity comparator (§8)")
    parser.add_argument("--oracle")
    parser.add_argument("--mlx")
    parser.add_argument("--mode", choices=["fp32", "bf16", "video", "audio"],
                        default="fp32")
    # TODO(brief §8): parse args, call compare_npz, print report, exit nonzero on fail.
    raise NotImplementedError("main: see brief §8")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
