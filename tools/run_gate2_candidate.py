#!/usr/bin/env python3
"""Gate 2 — Text embedding candidate runner.

Loads the DiT text_embedding MLP weights (video_model.text_embedding.*)
from ckpts/mlx/dit.mlx.safetensors, applies them to the T5 encoder output
stored in the oracle NPZ, and writes the candidate NPZ.

Oracle input:  data/oracle_text_embed_full.npz  (text_embed/t5_output, fp32)
Candidate out: data/candidate_text_embed.npz    (text_embed/text_embedding)

NOTE: The oracle text_embed/text_embedding was produced by a PT script that
contained a bug in its weight-loading loop (only layer-0 weights were loaded;
layer-2 fc2 used random init). The candidate here uses ALL four weights
(0.weight, 0.bias, 2.weight, 2.bias) correctly loaded — a discrepancy is
expected when comparing against that oracle.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import mlx.core as mx

from mlx_ovi.dit import TextEmbed

# ── Paths ─────────────────────────────────────────────────────────────────────

ORACLE_PATH = PROJECT_ROOT / "data" / "oracle_text_embed_full.npz"
DIT_WEIGHTS_PATH = PROJECT_ROOT / "ckpts" / "mlx" / "dit.mlx.safetensors"
CANDIDATE_PATH = PROJECT_ROOT / "data" / "candidate_text_embed.npz"


def run():
    print("Gate 2 — Text embedding candidate")
    print(f"  Oracle:     {ORACLE_PATH}")
    print(f"  DIT weights:{DIT_WEIGHTS_PATH}")
    print(f"  Candidate:  {CANDIDATE_PATH}")

    # 1. Load oracle inputs
    print("\nLoading oracle …")
    oracle = np.load(str(ORACLE_PATH), allow_pickle=True)
    t5_output = oracle["text_embed/t5_output"]  # (B, 512, 4096) fp32
    print(f"  t5_output: {t5_output.shape}  dtype={t5_output.dtype}")

    # 2. Load DiT weights
    print("Loading DiT weights …")
    w = mx.load(str(DIT_WEIGHTS_PATH))
    print(f"  Loaded {len(w)} tensors from {DIT_WEIGHTS_PATH.name}")

    # 3. Build text_embedding MLP and load weights
    print("Building TextEmbed MLP …")
    te = TextEmbed(text_dim=4096, dim=3072)

    # Cast bf16 weights to fp32 — PT oracle ran with fp32 compute
    # (PT Sequential(Linear, GELU, Linear) upcast bf16 weights when input is fp32)
    te.fc1.weight = w["video_model.text_embedding.0.weight"].astype(mx.float32)
    te.fc1.bias   = w["video_model.text_embedding.0.bias"].astype(mx.float32)
    te.fc2.weight = w["video_model.text_embedding.2.weight"].astype(mx.float32)
    te.fc2.bias   = w["video_model.text_embedding.2.bias"].astype(mx.float32)
    print("  Weights loaded (fc1 + fc2, cast to fp32)")

    # 4. Forward pass
    print("Running forward pass …")
    t5_mx = mx.array(t5_output)  # fp32
    result = te(t5_mx)           # [B, 512, 3072]
    mx.eval(result)
    result_np = np.array(result).astype(np.float32)
    print(f"  Output: {result_np.shape}  dtype={result_np.dtype}")

    # 5. Save candidate
    print(f"Saving candidate to {CANDIDATE_PATH} …")
    np.savez(
        str(CANDIDATE_PATH),
        **{"text_embed/text_embedding": result_np},
    )
    size_kb = CANDIDATE_PATH.stat().st_size / 1024
    print(f"  Written: {size_kb:.1f} KB")

    # 6. Quick self-check
    oracle_emb = oracle["text_embed/text_embedding"]  # (B, 512, 3072)
    diff = np.abs(result_np - oracle_emb)
    cosine = float(
        np.dot(result_np.ravel().astype(np.float64), oracle_emb.ravel().astype(np.float64))
        / (np.linalg.norm(result_np.ravel()) * np.linalg.norm(oracle_emb.ravel()) + 1e-12)
    )
    print(f"\n  Self-check vs oracle:")
    print(f"    max_abs_err = {diff.max():.4e}")
    print(f"    mean_abs_err= {diff.mean():.4e}")
    print(f"    cosine_sim  = {cosine:.6f}")
    print("\nDone.")


if __name__ == "__main__":
    run()
