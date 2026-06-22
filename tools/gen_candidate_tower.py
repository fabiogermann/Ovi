#!/usr/bin/env python3
"""Generate Gate 1c MLX candidate: 30-layer tower self-attn-only.

This script replicates what pt_oracle.py's dump_tower_self_attn_only() does
but using the MLX implementation in mlx_ovi/dit.py.

The oracle uses random PT weights (seed=42) and iterates the SAME single block
30 times. To match, we:
  1. Rebuild the same PT WanModel (seed=42, 1-layer) to get the weights.
  2. Extract the block weights and convert to MLX-compatible format.
  3. Load them into a single MLX WanAttentionBlock.
  4. Run the oracle's tower/input through the block 30 times.
  5. Apply head on top.
  6. Save hidden states for blocks 0, 15, 29 and the final latent.

Steps 1-2 use the oracle venv's PyTorch. Steps 3-6 run in MLX.
Since this script must run in .venv-mlx (no torch), we do a two-phase approach:
  Phase A (extract_pt_weights.py): runs under .venv-oracle, writes weights.npz
  Phase B (this file): runs under .venv-mlx, loads weights.npz + oracle data,
           runs MLX forward, saves candidate.

Pass --phase A or --phase B to select which phase.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO))

ORACLE_PATH = REPO / "oracle_dumps" / "tower_self_attn_only.npz"
WEIGHTS_PATH = REPO / "oracle_dumps" / "tower_sa_block_weights.npz"
CANDIDATE_PATH = REPO / "data" / "candidate_tower.npz"

# ─── constants matching pt_oracle.py ─────────────────────────────────────────
VIDEO_DIM = 3072
VIDEO_NUM_HEADS = 24
VIDEO_HEAD_DIM = VIDEO_DIM // VIDEO_NUM_HEADS  # 128
VIDEO_IN_DIM = 48
VIDEO_OUT_DIM = 48
VIDEO_PATCH_SIZE = (1, 2, 2)
TEXT_LEN = 512
FREQ_DIM = 256
MAX_SEQ_LEN = 1024
SEED = 42
NUM_LAYERS = 30


def phase_a_extract():
    """Extract PT block weights with seed=42 and save to WEIGHTS_PATH."""
    import torch
    import numpy as np

    # Patch CUDA for CPU mode
    def _cpu_device():
        return 0
    torch.cuda.current_device = _cpu_device

    # Patch flash_attention BEFORE importing ovi
    ovi_root = str(REPO)
    if ovi_root not in sys.path:
        sys.path.insert(0, ovi_root)

    import ovi.modules.attention as attn_mod
    import ovi.modules.model as model_mod

    def _cpu_flash_attention(*args, **kwargs):
        return attn_mod.attention(*args, **kwargs)

    model_mod.flash_attention = _cpu_flash_attention
    attn_mod.flash_attention = _cpu_flash_attention

    from ovi.modules.model import WanModel, WanAttentionBlock

    torch.manual_seed(SEED)

    print("[extract] Building 1-layer WanModel with seed=42...", file=sys.stderr)
    model = WanModel(
        model_type="ti2v",
        patch_size=list(VIDEO_PATCH_SIZE),
        text_len=TEXT_LEN,
        in_dim=VIDEO_IN_DIM,
        dim=VIDEO_DIM,
        ffn_dim=14336,
        freq_dim=FREQ_DIM,
        text_dim=4096,
        out_dim=VIDEO_OUT_DIM,
        num_heads=VIDEO_NUM_HEADS,
        num_layers=1,
        qk_norm=True,
        cross_attn_norm=True,
        eps=1e-6,
    )
    model = model.to(torch.bfloat16).eval()

    # Get block 0 (the single reused block)
    block = model.blocks[0]

    # Extract all weights as float32 numpy arrays
    weights = {}
    for name, param in block.named_parameters():
        weights[name.replace(".", "/")] = param.detach().float().cpu().numpy()

    # Also extract model-level weights needed for head + time embedding
    for name, param in model.named_parameters():
        if not name.startswith("blocks."):
            key = "model/" + name.replace(".", "/")
            weights[key] = param.detach().float().cpu().numpy()

    print(f"[extract] Extracted {len(weights)} parameter tensors", file=sys.stderr)

    WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(WEIGHTS_PATH), **weights)
    print(f"[extract] Saved to {WEIGHTS_PATH}", file=sys.stderr)


def phase_b_mlx_candidate():
    """Run MLX forward using extracted weights + oracle input."""
    import numpy as np
    import mlx.core as mx
    import mlx.nn as nn

    sys.path.insert(0, str(REPO))
    from mlx_ovi.dit import (
        WanAttentionBlock, WanModel, WanLayerNorm, WanRMSNorm,
        ModulationAdd, sinusoidal_embedding_1d, Head,
    )
    from mlx_ovi.rope import build_video_freqs

    print("[mlx] Loading oracle and weights...", file=sys.stderr)
    oracle = np.load(str(ORACLE_PATH))
    weights = np.load(str(WEIGHTS_PATH))

    # ── Build a single WanAttentionBlock with matching architecture ──
    block = WanAttentionBlock(
        dim=VIDEO_DIM, ffn_dim=14336, num_heads=VIDEO_NUM_HEADS,
        qk_norm=True, cross_attn_norm=True, eps=1e-6,
    )

    # ── Map weights from PT naming to MLX block ──
    # PT block parameter names (after replacing . with /):
    #   norm1/weight, norm1/bias (if any) — WanLayerNorm has no params (elementwise_affine=False)
    #   norm2/weight, norm2/bias — same
    #   norm3/weight, norm3/bias — WanLayerNorm(elementwise_affine=True)
    #   self_attn/q/weight, self_attn/q/bias
    #   self_attn/k/weight, self_attn/k/bias
    #   self_attn/v/weight, self_attn/v/bias
    #   self_attn/o/weight, self_attn/o/bias
    #   self_attn/norm_q/weight
    #   self_attn/norm_k/weight
    #   cross_attn/q/weight ...
    #   ffn/0/weight, ffn/0/bias, ffn/2/weight, ffn/2/bias
    #   modulation/modulation  (parameter stored as 'modulation' in the module)

    def _w(key: str) -> mx.array:
        """Load a weight by PT flat-key (dots→slashes)."""
        arr = weights[key].astype(np.float32)
        return mx.array(arr)

    # Self-attention weights
    block.self_attn.q.weight = _w("self_attn/q/weight")
    block.self_attn.q.bias = _w("self_attn/q/bias")
    block.self_attn.k.weight = _w("self_attn/k/weight")
    block.self_attn.k.bias = _w("self_attn/k/bias")
    block.self_attn.v.weight = _w("self_attn/v/weight")
    block.self_attn.v.bias = _w("self_attn/v/bias")
    block.self_attn.o.weight = _w("self_attn/o/weight")
    block.self_attn.o.bias = _w("self_attn/o/bias")
    block.self_attn.norm_q.weight = _w("self_attn/norm_q/weight")
    block.self_attn.norm_k.weight = _w("self_attn/norm_k/weight")

    # Cross-attention weights (not used with stubbed cross-attn, but load anyway)
    block.cross_attn.q.weight = _w("cross_attn/q/weight")
    block.cross_attn.q.bias = _w("cross_attn/q/bias")
    block.cross_attn.k.weight = _w("cross_attn/k/weight")
    block.cross_attn.k.bias = _w("cross_attn/k/bias")
    block.cross_attn.v.weight = _w("cross_attn/v/weight")
    block.cross_attn.v.bias = _w("cross_attn/v/bias")
    block.cross_attn.o.weight = _w("cross_attn/o/weight")
    block.cross_attn.o.bias = _w("cross_attn/o/bias")
    block.cross_attn.norm_q.weight = _w("cross_attn/norm_q/weight")
    block.cross_attn.norm_k.weight = _w("cross_attn/norm_k/weight")

    # norm3 (cross_attn_norm, elementwise_affine=True)
    block.norm3.weight = _w("norm3/weight")
    block.norm3.bias = _w("norm3/bias")

    # FFN weights: PT ffn is Sequential(Linear, GELU, Linear)
    # PT key: ffn/0/weight, ffn/0/bias, ffn/2/weight, ffn/2/bias
    # MLX ffn[0] = Linear, ffn[2] = Linear
    block.ffn.layers[0].weight = _w("ffn/0/weight")
    block.ffn.layers[0].bias = _w("ffn/0/bias")
    block.ffn.layers[2].weight = _w("ffn/2/weight")
    block.ffn.layers[2].bias = _w("ffn/2/bias")

    # Modulation: PT stores as 'modulation' parameter name
    # PT: ModulationAdd has self.modulation = nn.Parameter(...)
    # MLX: ModulationAdd has self.modulation = mx.random.normal(...)
    block.modulation.modulation = _w("modulation/modulation")

    print("[mlx] Block weights loaded.", file=sys.stderr)

    # ── Load oracle inputs ──
    x_input = mx.array(oracle["tower/input"].astype(np.float32))  # [1, 1032, 3072]
    grid_sizes = mx.array(oracle["tower/grid_sizes"])  # [1, 3]
    seq_lens = mx.array(oracle["tower/seq_lens"])       # [1]

    B, L_full, D = x_input.shape
    seq_len = int(oracle["meta/seq_len"])  # 1024

    # ── Reconstruct e_mod (modulation tensor) ──
    # Oracle PT code (pt_oracle.py:1016-1021):
    #   t_expanded = t.unsqueeze(1).expand(B, seq_len + 8) → [1, 1032]
    #   te = sinusoidal_embedding_1d(freq_dim, t_expanded.reshape(-1)) → [1032, 256]
    #   te = te.reshape(1, 1032, freq_dim) → [1, 1032, 256]
    #   e_time = model.time_embedding(te.to(bfloat16)) → [1, 1032, 3072]
    #   e_mod = model.time_projection(e_time) → [1, 1032, 18432]
    #   e_mod = e_mod.unflatten(2, (6, model.dim)) → [1, 1032, 6, 3072]
    #
    # We need to replicate this with the same model weights.

    # Load time embedding weights
    def _mw(key: str) -> mx.array:
        arr = weights["model/" + key.replace(".", "/")].astype(np.float32)
        return mx.array(arr)

    # time_embedding: Linear(256→3072) SiLU Linear(3072→3072)
    # PT: model.time_embedding is nn.Sequential(Linear, SiLU, Linear)
    # Keys: time_embedding/0/weight, time_embedding/0/bias,
    #        time_embedding/2/weight, time_embedding/2/bias
    te_w0 = _mw("time_embedding/0/weight")  # [3072, 256]
    te_b0 = _mw("time_embedding/0/bias")
    te_w2 = _mw("time_embedding/2/weight")  # [3072, 3072]
    te_b2 = _mw("time_embedding/2/bias")

    # time_projection: SiLU Linear(3072→18432)
    # PT: model.time_projection is nn.Sequential(SiLU, Linear)
    # Keys: time_projection/1/weight, time_projection/1/bias
    tp_w1 = _mw("time_projection/1/weight")  # [18432, 3072]
    tp_b1 = _mw("time_projection/1/bias")

    # Sinusoidal embedding at t=500 (matching oracle)
    t_val = 500
    t_expanded = mx.full((B, L_full), t_val, dtype=mx.float32)  # [1, 1032]
    t_flat = t_expanded.reshape(-1)  # [1032]
    sin_t = sinusoidal_embedding_1d(FREQ_DIM, t_flat)  # [1032, 256]
    sin_t = sin_t.reshape(B, L_full, FREQ_DIM)         # [1, 1032, 256]
    sin_t_bf16 = sin_t.astype(mx.bfloat16)

    # time_embedding forward
    e_time = mx.matmul(sin_t_bf16, te_w0.T.astype(mx.bfloat16)) + te_b0.astype(mx.bfloat16)
    e_time = nn.silu(e_time)
    e_time = mx.matmul(e_time, te_w2.T.astype(mx.bfloat16)) + te_b2.astype(mx.bfloat16)
    # e_time: [1, 1032, 3072]

    # time_projection forward
    e_mod = nn.silu(e_time)
    e_mod = mx.matmul(e_mod, tp_w1.T.astype(mx.bfloat16)) + tp_b1.astype(mx.bfloat16)
    e_mod = e_mod.reshape(B, L_full, 6, VIDEO_DIM)  # [1, 1032, 6, 3072]

    print(f"[mlx] Reconstructed e_mod: {e_mod.shape}", file=sys.stderr)

    # ── Build RoPE freqs ──
    cos, sin = build_video_freqs()
    freqs = (mx.array(cos), mx.array(sin))

    # ── Stub context (cross-attn is identity in oracle) ──
    # Oracle stubs cross_attn, so the context doesn't matter. We pass zeros
    # but since the oracle runs with stubbed cross_attn (identity = returns x),
    # we need to match that behavior. The MLX block will run cross-attn.
    # To match the oracle (which adds x unchanged in cross-attn), we need to
    # stub cross-attn to return zeros (not x!), so the residual x + 0 = x.
    # Actually: looking at oracle code:
    #   class _MultiArgIdentity(torch.nn.Module):
    #       def forward(self, x, *args, **kwargs):
    #           return x
    #   new_block.cross_attn = _MultiArgIdentity()
    # Then in WanAttentionBlock forward:
    #   x = x + self.cross_attn(self.norm3(x), context, context_lens)
    # This means: x = x + norm3(x) = x + norm3(x)  NOT  x = x + x
    # Wait: norm3 is also stubbed to Identity:
    #   new_block.norm3 = torch.nn.Identity()
    # So: self.norm3(x) = x, self.cross_attn(x, ...) = x
    # Therefore: x = x + x = 2*x  ← but that seems wrong...
    # Re-reading: _MultiArgIdentity.forward returns its first arg = norm3_out = norm3(x) = x
    # So the residual is: x = x + cross_attn_output = x + x = 2x
    # UNLESS the PT WanAttentionBlock.forward has a different residual structure.
    #
    # Let's look at PT forward (from pt_oracle.py line 977-1048):
    # Actually pt_oracle.py uses model.blocks[0] which is WanAttentionBlock
    # but with cross_attn replaced by _MultiArgIdentity and norm3 by Identity.
    # In PT WanAttentionBlock.forward, cross_attn is called inside the residual:
    #   x = block(x, e_mod, ..., context, context_lens)
    # We need to check what PT WanAttentionBlock forward actually does.
    #
    # From ovi/modules/model.py, looking at the cross-attn section of forward:
    # The PT code likely does: x = x + self.cross_attn(self.norm3(x), ...)
    # With norm3=Identity and cross_attn=_MultiArgIdentity:
    #   norm3_out = x  (identity)
    #   cross_attn_out = norm3_out = x  (_MultiArgIdentity returns first arg)
    #   x = x + cross_attn_out = x + x = 2*x
    #
    # BUT WAIT: actually look at pt_oracle.py line 944:
    # "Stub norm3 to identity (no cross-attn, no norm needed)"
    # This tells us norm3 outputs x, and cross_attn output = x (its first arg).
    # So residual: x += x → x = 2x
    #
    # That means we need to REPLICATE this same behavior in MLX:
    # x = x + x (where cross_attn returns x unchanged, not zero!)
    #
    # In MLX WanAttentionBlock.__call__:
    #   x = x + self.cross_attn(self.norm3(x) if cross_attn_norm else x, context, context_lens)
    # To match oracle: we need cross_attn to return norm3(x), and norm3 to return x.
    # The easiest way: temporarily override cross_attn to return its first input.

    print("[mlx] Using stubbed cross_attn (identity, matching oracle)...", file=sys.stderr)

    # Monkey-patch cross_attn to return x unchanged
    class _MLXIdentityCrossAttn:
        def __call__(self, x, context, context_lens):
            return x
    block.cross_attn = _MLXIdentityCrossAttn()

    # Also stub norm3 to identity (matching oracle's norm3 = Identity)
    class _MLXIdentityNorm:
        def __call__(self, x):
            return x
    block.norm3 = _MLXIdentityNorm()
    block.cross_attn_norm = False  # prevent norm3 from being called via if-branch

    x = x_input.astype(mx.bfloat16)
    context = mx.zeros((B, TEXT_LEN, VIDEO_DIM), dtype=mx.bfloat16)
    context_lens = mx.array([TEXT_LEN], dtype=mx.int64)

    results = {}
    results["tower/input"] = np.array(x_input)

    print(f"[mlx] Running 30-block forward pass (seq_len={seq_len})...", file=sys.stderr)

    import time
    t_start = time.time()

    for i in range(NUM_LAYERS):
        x = block(x, e_mod, seq_lens, grid_sizes, freqs, context, context_lens)
        mx.eval(x)  # force evaluation so we can get the numpy value
        hs = np.array(x.astype(mx.float32))
        results[f"block_{i}/self_attn_hidden_state"] = hs
        if (i + 1) % 5 == 0 or i == NUM_LAYERS - 1:
            print(f"[mlx]   block {i+1}/{NUM_LAYERS} done ({time.time()-t_start:.1f}s)",
                  file=sys.stderr)

    # ── Head forward ──
    # Load head weights
    head = Head(dim=VIDEO_DIM, out_dim=VIDEO_OUT_DIM, patch_size=VIDEO_PATCH_SIZE)
    head.head.weight = _mw("head/head/weight")
    head.head.bias = _mw("head/head/bias")
    # Head.modulation is a raw mx.array (not ModulationAdd), shape [1, 2, dim]
    head.modulation = _mw("head/modulation")
    # Note: head.norm = WanLayerNorm (no params since elementwise_affine=False)

    # e_time for head: the oracle code uses e_time (not e_mod), shape [1, 1032, 3072]
    x_final = head(x.astype(mx.float32), e_time.astype(mx.float32))
    mx.eval(x_final)
    results["latent/video_final_self_attn"] = np.array(x_final.astype(mx.float32))

    print(f"[mlx] Head done. Output shape: {x_final.shape}", file=sys.stderr)

    # Save candidate
    CANDIDATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(CANDIDATE_PATH), **results)
    print(f"[mlx] Saved candidate to {CANDIDATE_PATH}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["A", "B"], required=True,
                        help="A=extract PT weights (oracle venv), B=run MLX (mlx venv)")
    args = parser.parse_args()

    if args.phase == "A":
        phase_a_extract()
    elif args.phase == "B":
        phase_b_mlx_candidate()


if __name__ == "__main__":
    main()
