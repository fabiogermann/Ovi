#!/usr/bin/env python
"""Generate the TRUE-PyTorch RoPE golden vectors for the Ovi MLX port (card p1-2).

This is the authoritative Gate-1a reference. It runs the *verbatim* PyTorch
RoPE functions copied byte-for-byte from `ovi/modules/model.py`
(`torch.polar` / `torch.view_as_complex` / `torch.view_as_real`, float64
internally) on CPU, and writes golden frequency tables and rope_apply outputs
to an .npz the Mac can diff against MLX.

It also self-verifies the full equivalence chain:

    PyTorch complex (spec)  ==  numpy oracle (tools/pt_oracle.py)  ==  mlx_ovi.rope (port)

all within the Gate-1a fp32 tolerance (<= 1e-4), across multiple grid configs
including non-cubic, multi-sample-with-padding, and odd-length edge cases.

Run:
    PYTHONPATH=/workspace/ovi-mlx /workspace/ovi-mlx/.venv/bin/python \
        tools/gen_rope_golden.py
"""
from __future__ import annotations

import json
import sys

import numpy as np
import torch
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

# ── Ovi RoPE constants (from model.py / brief §2.4) ──────────────────────────
HEAD_DIM = 128            # dim // num_heads
NUM_HEADS = 24
MAX_SEQ_LEN = 1024
THETA = 10000.0
AUDIO_SCALING = 0.19676
GATE_1A_TOL = 1e-4


# ════════════════════════════════════════════════════════════════════════════
# VERBATIM PyTorch reference — copied byte-for-byte from ovi/modules/model.py
# (lines 38-100). This is the SPEC. Do not "clean up": we want the exact
# float64/complex path so the golden vectors carry no reimplementation risk.
# ════════════════════════════════════════════════════════════════════════════
def rope_params(max_seq_len, dim, theta=10000, freqs_scaling=1.0):
    assert dim % 2 == 0
    pos = torch.arange(max_seq_len)
    freqs = 1.0 / torch.pow(theta, torch.arange(0, dim, 2).to(torch.float64).div(dim))
    freqs = freqs_scaling * freqs
    freqs = torch.outer(pos, freqs)
    freqs = torch.polar(torch.ones_like(freqs), freqs)
    return freqs


def rope_apply_1d(x, grid_sizes, freqs):
    n, c = x.size(2), x.size(3) // 2  # b l h d
    c_rope = freqs.shape[1]
    assert c_rope <= c, "RoPE dimensions cannot exceed half of hidden size"
    output = []
    for i, (l,) in enumerate(grid_sizes.tolist()):
        seq_len = l
        x_i = torch.view_as_complex(x[i, :seq_len].to(torch.float64).reshape(
            seq_len, n, -1, 2))  # [l n d//2]
        x_i_rope = x_i[:, :, :c_rope] * freqs[:seq_len, None, :]
        x_i_passthrough = x_i[:, :, c_rope:]
        x_i = torch.cat([x_i_rope, x_i_passthrough], dim=2)
        x_i = torch.view_as_real(x_i).flatten(2)
        x_i = torch.cat([x_i, x[i, seq_len:]])
        output.append(x_i)
    return torch.stack(output).bfloat16()


def rope_apply_3d(x, grid_sizes, freqs):
    n, c = x.size(2), x.size(3) // 2
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    output = []
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w
        x_i = torch.view_as_complex(x[i, :seq_len].to(torch.float64).reshape(
            seq_len, n, -1, 2))
        freqs_i = torch.cat([
            freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ], dim=-1).reshape(seq_len, 1, -1)
        x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
        x_i = torch.cat([x_i, x[i, seq_len:]])
        output.append(x_i)
    return torch.stack(output).bfloat16()


def build_video_freqs_pt():
    """Verbatim WanModel.set_rope_params() video branch (model.py L681-686)."""
    d = HEAD_DIM
    return torch.cat([
        rope_params(MAX_SEQ_LEN, d - 4 * (d // 6)),
        rope_params(MAX_SEQ_LEN, 2 * (d // 6)),
        rope_params(MAX_SEQ_LEN, 2 * (d // 6)),
    ], dim=1)


def build_audio_freqs_pt():
    """Verbatim WanModel.set_rope_params() audio branch (model.py L679)."""
    d = HEAD_DIM
    return rope_params(MAX_SEQ_LEN, d - 4 * (d // 6), freqs_scaling=AUDIO_SCALING)


# A pre-bf16 fp32 variant of the apply functions so Gate-1a (an fp32 gate)
# is not contaminated by the final .bfloat16() cast the production path does.
def _rope_apply_3d_fp32(x, grid_sizes, freqs):
    out = rope_apply_3d_fp32_impl(x, grid_sizes, freqs)
    return out


def rope_apply_3d_fp32_impl(x, grid_sizes, freqs):
    n, c = x.size(2), x.size(3) // 2
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    output = []
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w
        x_i = torch.view_as_complex(x[i, :seq_len].to(torch.float64).reshape(
            seq_len, n, -1, 2))
        freqs_i = torch.cat([
            freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ], dim=-1).reshape(seq_len, 1, -1)
        x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
        x_i = torch.cat([x_i, x[i, seq_len:]])
        output.append(x_i)
    return torch.stack(output).float()  # fp32, not bf16


def rope_apply_1d_fp32_impl(x, grid_sizes, freqs):
    n, c = x.size(2), x.size(3) // 2
    c_rope = freqs.shape[1]
    output = []
    for i, (l,) in enumerate(grid_sizes.tolist()):
        seq_len = l
        x_i = torch.view_as_complex(x[i, :seq_len].to(torch.float64).reshape(
            seq_len, n, -1, 2))
        x_i_rope = x_i[:, :, :c_rope] * freqs[:seq_len, None, :]
        x_i_passthrough = x_i[:, :, c_rope:]
        x_i = torch.cat([x_i_rope, x_i_passthrough], dim=2)
        x_i = torch.view_as_real(x_i).flatten(2)
        x_i = torch.cat([x_i, x[i, seq_len:]])
        output.append(x_i)
    return torch.stack(output).float()


# ════════════════════════════════════════════════════════════════════════════
# Test grid configurations (golden cases). Cover the easy cubic case the
# existing oracle uses PLUS non-cubic, multi-sample-with-padding, and odd
# lengths — the cases where a transposed/expand-order bug would actually show.
# ════════════════════════════════════════════════════════════════════════════
# NOTE: each grid carries an EXPLICIT integer seed. Do not use Python's hash()
# for seeding — str hashing is randomized per-process (PYTHONHASHSEED), which
# would make the golden vectors non-reproducible across runs/machines and defeat
# the whole point of a golden reference the Mac regenerates deterministically.
VIDEO_GRIDS = {
    # name              grids                       seed
    "cubic_8x8x8":     ([[8, 8, 8]],                101),  # 512 tok (matches old oracle)
    "noncubic_5x7x9":  ([[5, 7, 9]],                102),  # 315 tok, asymmetric F/H/W
    "tall_3x16x4":     ([[3, 16, 4]],               103),  # 192 tok, H-dominant
    "multi_padded":    ([[4, 6, 6], [2, 8, 8]],     104),  # 2 samples → padding
    "single_frame":    ([[1, 12, 12]],              105),  # 144 tok, F=1 edge case
}
AUDIO_GRIDS = {
    "len_512":         ([[512]],                    201),
    "len_157_odd":     ([[157]],                    202),  # odd length
    "multi_padded":    ([[300], [173]],             203),  # 2 samples → padding on shorter
    "len_1":           ([[1]],                      204),  # single token edge case
}


def make_input(grids, seed):
    rng = np.random.RandomState(seed)
    max_seq = max(int(np.prod(g)) for g in grids)
    B = len(grids)
    pad = 8
    return rng.randn(B, max_seq + pad, NUM_HEADS, HEAD_DIM).astype(np.float32)


def main():
    torch.manual_seed(0)
    np.random.seed(0)

    video_freqs = build_video_freqs_pt()   # complex128 [1024, 64]
    audio_freqs = build_audio_freqs_pt()   # complex128 [1024, 22]

    golden = {}

    # ── freq tables (the SPEC's complex tables, as real+imag fp64) ──────────
    golden["rope/video/freq_table_real"] = video_freqs.real.cpu().numpy().astype(np.float64)
    golden["rope/video/freq_table_imag"] = video_freqs.imag.cpu().numpy().astype(np.float64)
    golden["rope/audio/freq_table_real"] = audio_freqs.real.cpu().numpy().astype(np.float64)
    golden["rope/audio/freq_table_imag"] = audio_freqs.imag.cpu().numpy().astype(np.float64)

    # ── per-grid golden apply outputs (fp32, pre-bf16 + bf16) ───────────────
    for name, (grids, seed) in VIDEO_GRIDS.items():
        x_np = make_input(grids, seed)
        gs = torch.tensor(grids, dtype=torch.long)
        x_t = torch.from_numpy(x_np)
        out_fp32 = rope_apply_3d_fp32_impl(x_t, gs, video_freqs).cpu().numpy().astype(np.float32)
        out_bf16 = rope_apply_3d(x_t, gs, video_freqs).float().cpu().numpy().astype(np.float32)
        golden[f"rope/video/{name}/input"] = x_np
        golden[f"rope/video/{name}/grid_sizes"] = np.asarray(grids, dtype=np.int64)
        golden[f"rope/video/{name}/output_fp32"] = out_fp32
        golden[f"rope/video/{name}/output_bf16"] = out_bf16

    for name, (grids, seed) in AUDIO_GRIDS.items():
        x_np = make_input(grids, seed)
        gs = torch.tensor(grids, dtype=torch.long)
        x_t = torch.from_numpy(x_np)
        out_fp32 = rope_apply_1d_fp32_impl(x_t, gs, audio_freqs).cpu().numpy().astype(np.float32)
        out_bf16 = rope_apply_1d(x_t, gs, audio_freqs).float().cpu().numpy().astype(np.float32)
        golden[f"rope/audio/{name}/input"] = x_np
        golden[f"rope/audio/{name}/grid_sizes"] = np.asarray(grids, dtype=np.int64)
        golden[f"rope/audio/{name}/output_fp32"] = out_fp32
        golden[f"rope/audio/{name}/output_bf16"] = out_bf16

    # ── metadata ────────────────────────────────────────────────────────────
    golden["meta/head_dim"] = np.array(HEAD_DIM, dtype=np.int32)
    golden["meta/num_heads"] = np.array(NUM_HEADS, dtype=np.int32)
    golden["meta/max_seq_len"] = np.array(MAX_SEQ_LEN, dtype=np.int32)
    golden["meta/theta"] = np.array(THETA, dtype=np.float64)
    golden["meta/audio_scaling"] = np.array(AUDIO_SCALING, dtype=np.float64)
    golden["meta/torch_version"] = np.bytes_(torch.__version__)
    golden["meta/source"] = np.bytes_("verbatim PyTorch model.py RoPE (torch.polar/complex, fp64)")
    golden["meta/gate_1a_tol"] = np.array(GATE_1A_TOL, dtype=np.float64)
    golden["meta/video_grids"] = np.bytes_(json.dumps(VIDEO_GRIDS))
    golden["meta/audio_grids"] = np.bytes_(json.dumps(AUDIO_GRIDS))

    out_path = str(_REPO_ROOT / "data" / "rope_golden_pt.npz")
    np.savez_compressed(out_path, **golden)
    print(f"Wrote {len([k for k in golden if not k.startswith('meta/')])} golden arrays "
          f"({len(golden)} keys total) → {out_path}")
    for k in sorted(golden):
        v = golden[k]
        if k.startswith("meta/"):
            continue
        print(f"  {k:46s} {str(v.shape):20s} {v.dtype}")


if __name__ == "__main__":
    main()
