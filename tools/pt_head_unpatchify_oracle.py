#!/usr/bin/env python3
"""Self-contained PT Head + unpatchify oracle generator.

Does NOT import Ovi modules — inlines the exact logic from:
  ovi/modules/model.py:
    class WanLayerNorm (L185-195): LayerNorm computed in bf16, no affine.
    class Head (L474-501): WanLayerNorm → modulate(2-way) → Linear(dim→prod(patch)*out)
    unpatchify (L880-905): einsum('fhwpqrc->cfphqwr')

Uses torch + numpy only (both available in .venv).
"""

import argparse
import math
import os
import sys

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description="Generate PT Head + unpatchify oracle")
    parser.add_argument("--out-path", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.RandomState(args.seed)
    torch.manual_seed(args.seed)
    device = "cpu"

    dim = 3072
    out_dim = 48
    patch_size = (1, 2, 2)  # (F, H, W) patch
    out_prod = math.prod(patch_size) * out_dim  # 192

    # ── Build Head weights ──
    # head.norm: WanLayerNorm(dim, eps, elementwise_affine=False) — no params
    head_weight = torch.from_numpy(
        rng.randn(out_prod, dim).astype(np.float32)
    )
    head_bias = torch.from_numpy(
        rng.randn(out_prod).astype(np.float32)
    )
    modulation = torch.from_numpy(
        rng.randn(1, 2, dim).astype(np.float32)
    )

    # ── Generate inputs ──
    B = 2
    f_vals, h_vals, w_vals = 2, 4, 4
    seq_len_per = f_vals * h_vals * w_vals  # 32
    total_seq_len = seq_len_per * B  # 64
    pad_len = 8
    max_seq_len = total_seq_len + pad_len  # 72

    x_input = torch.from_numpy(
        rng.randn(B, max_seq_len, dim).astype(np.float32)
    )
    e_input = torch.from_numpy(
        rng.randn(B, max_seq_len, dim).astype(np.float32)
    ).bfloat16()

    grid_sizes = torch.tensor([
        [f_vals, h_vals, w_vals],
        [f_vals, h_vals, w_vals],
    ], dtype=torch.long)

    # ── PT Head.forward (exact logic from model.py L491-501) ──
    with torch.no_grad():
        # WanLayerNorm.forward (L185-195):
        #   return super().forward(x.bfloat16()).type_as(x)
        # super() = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        # So: layer_norm in bf16, cast back to input dtype
        x_norm = torch.nn.functional.layer_norm(
            x_input.bfloat16(),
            (dim,),
            weight=None,  # elementwise_affine=False
            bias=None,
            eps=1e-6,
        ).type_as(x_input)

        # modulate (2-way): e = (modulation.unsqueeze(0) + e.unsqueeze(2)).chunk(2, dim=2)
        # modulation: [1, 2, dim] → unsqueeze(0) → [1, 1, 2, dim]
        # e: [B, L, dim] → unsqueeze(2) → [B, L, 1, dim]
        # sum: [B, L, 2, dim]
        # chunk(2, dim=2): e[0]: [B, L, 1, dim], e[1]: [B, L, 1, dim]
        e_mod = (modulation.bfloat16().unsqueeze(0) + e_input.unsqueeze(2))
        e_chunks = e_mod.chunk(2, dim=2)
        shift = e_chunks[0].squeeze(2)   # [B, L, dim]
        scale = e_chunks[1].squeeze(2)   # [B, L, dim]

        # x = head(norm(x) * (1 + scale) + shift)
        x_mod = x_norm * (1.0 + scale.bfloat16()) + shift.bfloat16()

        # nn.Linear forward: x @ weight.T + bias
        projected = torch.nn.functional.linear(
            x_mod, head_weight, head_bias
        )  # [B, L, out_prod]

    # ── PT unpatchify (exact logic from model.py L880-905) ──
    def pt_unpatchify(x_list, grid_sizes, c, patch_size):
        out = []
        for u, v in zip(x_list, grid_sizes.tolist()):
            u = u[:math.prod(v)].view(*v, *patch_size, c)
            u = torch.einsum('fhwpqrc->cfphqwr', u)
            u = u.reshape(c, *[i * j for i, j in zip(v, patch_size)])
            out.append(u)
        return out

    # PT unpatchify expects list of tensors
    x_list = [projected[i] for i in range(B)]
    unpatchified = pt_unpatchify(x_list, grid_sizes, out_dim, patch_size)

    # ── Save ──
    results = {
        "seed": np.array(args.seed, dtype=np.int64),
        "head/weights/head_weight": head_weight.numpy().astype(np.float32),
        "head/weights/head_bias": head_bias.numpy().astype(np.float32),
        "head/weights/modulation": modulation.numpy().astype(np.float32),
        "head/input/x": x_input.numpy().astype(np.float32),
        "head/input/e": e_input.float().numpy(),
        "head/input/grid_sizes": grid_sizes.numpy(),
        "head/output/projected": projected.numpy().astype(np.float32),
        "head/meta/out_dim": np.array(out_dim, dtype=np.int32),
        "head/meta/dim": np.array(dim, dtype=np.int32),
        "head/meta/out_prod": np.array(out_prod, dtype=np.int32),
        "head/meta/patch_size": np.array(patch_size, dtype=np.int32),
        "head/meta/seq_len_per": np.array(seq_len_per, dtype=np.int32),
        "head/meta/total_seq_len": np.array(total_seq_len, dtype=np.int32),
        "head/meta/pad_len": np.array(pad_len, dtype=np.int32),
        "meta/tier": np.array(1, dtype=np.int32),
        "meta/source": np.bytes_("pt_head_unpatchify_oracle.py / self-contained PT"),
    }
    for i, u in enumerate(unpatchified):
        results[f"head/output/unpatchified_{i}"] = u.numpy().astype(np.float32)

    out_dir = os.path.dirname(args.out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(args.out_path, **results)
    print(f"Saved {len(results)} arrays to {args.out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())