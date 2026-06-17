#!/usr/bin/env python3
"""PyTorch oracle: dump Ovi intermediates to .npz for numerical parity gating.

Implements the three-tier parity harness from Ovi_MLX_port_plan.md §8:
  Tier 1 (component): RoPE freq tables, rope_apply_3d/1d, one self-attn block,
      one fusion cross-attn block, modulation, one VAE decode. Random seeded inputs.
  Tier 2 (tower/fusion): 30-layer tower/twin-tower, per-block hidden states +
      final video/audio latents. Cached text embeds + random latent, few steps.
  Tier 3 (end-to-end): one 720²/5s clip, fixed seed — decoded frames + audio.

When PyTorch is available, this runs the real Ovi modules. When only numpy is
available (no torch), the RoPE Tier 1 components run in pure numpy for
bootstrapping the parity harness itself.

Naming scheme: all keys use '/' as a namespace separator for grouping:
  rope/video/freq_table        — complex RoPE frequency table (video, 3D-split)
  rope/audio/freq_table        — complex RoPE frequency table (audio, 1D scaled)
  rope/video/rope_apply_3d/input,   /output
  rope/audio/rope_apply_1d/input,   /output
  block_{i}/hidden_state        — per-block hidden state (after FFN)
  block_{i}/self_attn/input, /output
  latent/video_final           — final video latent (pre-head, pre-unpatchify)
  latent/audio_final           — final audio latent
  vae/video_decode_frame_0     — decoded video frame 0 (float32, [-1,1])
  e2e/video_frames             — full decoded video [T,C,H,W] (first N frames)
  e2e/audio_waveform           — decoded audio waveform
  seed                         — int seed used (scalar array, for audit)
  shape_720x720_5s             — metadata: the canonical shape token
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

# ── constants (720x720_5s, Ovi configs) ─────────────────────────────────────
VIDEO_DIM = 3072
VIDEO_NUM_HEADS = 24
VIDEO_NUM_LAYERS = 30
VIDEO_HEAD_DIM = VIDEO_DIM // VIDEO_NUM_HEADS  # 128
VIDEO_IN_DIM = 48
VIDEO_OUT_DIM = 48
VIDEO_PATCH_SIZE = (1, 2, 2)  # (F, H, W)
VIDEO_FPS = 24
VIDEO_DURATION_S = 5
VIDEO_NUM_FRAMES = VIDEO_FPS * VIDEO_DURATION_S  # 120
VIDEO_FRAME_H = 720
VIDEO_FRAME_W = 720
VIDEO_H_PATCHES = VIDEO_FRAME_H // 2   # 360
VIDEO_W_PATCHES = VIDEO_FRAME_W // 2   # 360
VIDEO_SEQ_LEN = VIDEO_NUM_FRAMES * VIDEO_H_PATCHES * VIDEO_W_PATCHES  # 120*360*360 = 15,552,000
MAX_SEQ_LEN = 1024
ROPE_THETA = 10000.0

AUDIO_DIM = 3072
AUDIO_NUM_HEADS = 24
AUDIO_NUM_LAYERS = 30
AUDIO_HEAD_DIM = AUDIO_DIM // AUDIO_NUM_HEADS  # 128
AUDIO_IN_DIM = 20
AUDIO_OUT_DIM = 20
AUDIO_PATCH_SIZE = (1,)
AUDIO_TEMPORAL_ROPE_SCALING = 0.19676
AUDIO_SAMPLE_RATE = 16000

TEXT_DIM = 4096
TEXT_LEN = 512
FREQ_DIM = 256

# ── pure-numpy RoPE (matches ovi/modules/model.py exactly) ──────────────────

def _np_rope_params(max_seq_len: int, dim: int, theta: float = 10000.0,
                    freqs_scaling: float = 1.0) -> np.ndarray:
    """Pure-numpy clone of rope_params(). Returns complex128 [max_seq_len, dim//2]."""
    pos = np.arange(max_seq_len, dtype=np.float64)
    i_vals = np.arange(0, dim, 2, dtype=np.float64)
    freqs = 1.0 / np.power(theta, i_vals / dim)  # [dim//2]
    freqs = freqs_scaling * freqs
    # outer product: [max_seq_len, 1] * [1, dim//2] = [max_seq_len, dim//2]
    angles = pos[:, None] * freqs[None, :]
    # torch.polar(ones, angles) → exp(i * angles) = cos + i*sin
    return np.cos(angles) + 1j * np.sin(angles)


def _np_rope_apply_1d(x: np.ndarray, grid_sizes: np.ndarray,
                      freqs: np.ndarray) -> np.ndarray:
    """Pure-numpy clone of rope_apply_1d(). Input x: [B, L, n, d] where d = head_dim."""
    n = x.shape[2]         # num_heads
    d = x.shape[3]          # head_dim (e.g., 128)
    c = d // 2              # complex dims (64)
    c_rope = freqs.shape[1]  # number of complex dims to rotate

    output = []
    for i, (l,) in enumerate(grid_sizes.astype(int).tolist()):
        seq_len = l
        # view as complex: [seq_len, n, c]
        x_i = x[i, :seq_len].astype(np.float64).reshape(seq_len, n, c, 2)
        x_i_c = x_i[..., 0] + 1j * x_i[..., 1]  # [seq_len, n, c]

        x_i_rope = x_i_c[:, :, :c_rope] * freqs[:seq_len, None, :]
        x_i_pass = x_i_c[:, :, c_rope:]
        x_i_c_out = np.concatenate([x_i_rope, x_i_pass], axis=2)

        # back to real → [seq_len, n, c, 2] → [seq_len, n, c*2] = [seq_len, n, d]
        x_i_out = np.stack([
            x_i_c_out.real.astype(np.float64),
            x_i_c_out.imag.astype(np.float64),
        ], axis=-1).reshape(seq_len, n, d)

        # append padding tokens unchanged
        if seq_len < x.shape[1]:
            x_i_out = np.concatenate([x_i_out, x[i, seq_len:]], axis=0)

        output.append(x_i_out)

    return np.stack(output).astype(np.float32)


def _np_rope_apply_3d(x: np.ndarray, grid_sizes: np.ndarray,
                      freqs: np.ndarray) -> np.ndarray:
    """Pure-numpy clone of rope_apply_3d(). Input x: [B, L, n, d] where d = head_dim."""
    n = x.shape[2]          # num_heads
    d = x.shape[3]          # head_dim (e.g., 128)
    c = d // 2              # complex dims (64)

    # Split freqs into 3 bands matching PT: [c-2*(c//3), c//3, c//3]
    c3 = c // 3
    split_sizes = [c - 2 * c3, c3, c3]
    freqs_split = [
        freqs[:, :split_sizes[0]],
        freqs[:, split_sizes[0]:split_sizes[0]+split_sizes[1]],
        freqs[:, split_sizes[0]+split_sizes[1]:split_sizes[0]+split_sizes[1]+split_sizes[2]],
    ]

    output = []
    for i, (f_val, h_val, w_val) in enumerate(grid_sizes.astype(int).tolist()):
        seq_len = f_val * h_val * w_val
        x_i = x[i, :seq_len].astype(np.float64).reshape(seq_len, n, c, 2)
        x_i_c = x_i[..., 0] + 1j * x_i[..., 1]  # [seq_len, n, c]

        # Expand freqs across spatial dims (F,H,W)
        freqs_f = freqs_split[0][:f_val]  # [f, c-2*c3]
        freqs_h = freqs_split[1][:h_val]  # [h, c3]
        freqs_w = freqs_split[2][:w_val]  # [w, c3]

        freqs_f_e = np.broadcast_to(freqs_f[:, None, None, :], (f_val, h_val, w_val, freqs_f.shape[1]))
        freqs_h_e = np.broadcast_to(freqs_h[None, :, None, :], (f_val, h_val, w_val, freqs_h.shape[1]))
        freqs_w_e = np.broadcast_to(freqs_w[None, None, :, :], (f_val, h_val, w_val, freqs_w.shape[1]))

        freqs_i = np.concatenate([freqs_f_e, freqs_h_e, freqs_w_e], axis=-1)
        freqs_i = freqs_i.reshape(seq_len, 1, -1)  # [seq_len, 1, c]

        x_i_c_out = x_i_c * freqs_i  # [seq_len, n, c]

        x_i_out = np.stack([
            x_i_c_out.real.astype(np.float64),
            x_i_c_out.imag.astype(np.float64),
        ], axis=-1).reshape(seq_len, n, d)

        if seq_len < x.shape[1]:
            x_i_out = np.concatenate([x_i_out, x[i, seq_len:]], axis=0)

        output.append(x_i_out)

    return np.stack(output).astype(np.float32)


# ── Tier 1: pure-numpy RoPE dumps (no torch needed) ─────────────────────────

def _dump_rope_numpy(out_path: str, seed: int = 0) -> dict[str, np.ndarray]:
    """Compute RoPE freq tables and rope_apply using pure numpy.

    Returns a dict of named arrays, also saves as .npz.
    """
    rng = np.random.RandomState(seed)

    d = VIDEO_HEAD_DIM  # 128
    d_div_3 = d // 3     # 42
    # Video: 3D-split freqs as in WanModel.set_rope_params():
    #   cat(rope_params(1024, d-4*(d//6)), rope_params(1024, 2*(d//6)), rope_params(1024, 2*(d//6)))
    d_div_6 = d // 6  # 21
    band0_dim = d - 4 * d_div_6  # 128 - 84 = 44
    band1_dim = 2 * d_div_6        # 42
    band2_dim = 2 * d_div_6        # 42

    video_freqs_0 = _np_rope_params(MAX_SEQ_LEN, band0_dim, ROPE_THETA)
    video_freqs_1 = _np_rope_params(MAX_SEQ_LEN, band1_dim, ROPE_THETA)
    video_freqs_2 = _np_rope_params(MAX_SEQ_LEN, band2_dim, ROPE_THETA)
    video_freqs = np.concatenate([video_freqs_0, video_freqs_1, video_freqs_2], axis=1)
    # video_freqs: [1024, d//2] = [1024, 64] (complex)

    # Audio: scaled 1D freqs
    audio_dim = d - 4 * d_div_6  # 44
    audio_freqs = _np_rope_params(MAX_SEQ_LEN, audio_dim, ROPE_THETA,
                                  freqs_scaling=AUDIO_TEMPORAL_ROPE_SCALING)
    # audio_freqs: [1024, 22] (complex)

    # --- rope_apply_3d test ---
    B = 1
    d = VIDEO_HEAD_DIM    # 128
    n = VIDEO_NUM_HEADS   # 24
    f, h, w = 8, 8, 8     # small grid for fast test
    seq_len = f * h * w   # 512
    grid_sizes_3d = np.array([[f, h, w]], dtype=np.int64)

    x_3d_input = rng.randn(B, seq_len + 8, n, d).astype(np.float32)
    x_3d_output = _np_rope_apply_3d(x_3d_input, grid_sizes_3d, video_freqs.astype(np.complex128))

    # --- rope_apply_1d test ---
    d_audio = AUDIO_HEAD_DIM  # 128
    n_audio = AUDIO_NUM_HEADS  # 24
    l = 512
    grid_sizes_1d = np.array([[l]], dtype=np.int64)

    x_1d_input = rng.randn(B, l + 8, n_audio, d_audio).astype(np.float32)
    x_1d_output = _np_rope_apply_1d(x_1d_input, grid_sizes_1d, audio_freqs.astype(np.complex128))

    # --- per-band freq tables for detailed inspection ---
    results = {
        "seed": np.array(seed, dtype=np.int64),
        # Video RoPE: full 3D-split freq table (complex128 as real+imag)
        "rope/video/freq_table_real": video_freqs.real.astype(np.float64),
        "rope/video/freq_table_imag": video_freqs.imag.astype(np.float64),
        # Audio RoPE: scaled 1D freq table
        "rope/audio/freq_table_real": audio_freqs.real.astype(np.float64),
        "rope/audio/freq_table_imag": audio_freqs.imag.astype(np.float64),
        # Video band0 (d-4*d//6) freq table
        "rope/video/band0_freq_table_real": video_freqs_0.real.astype(np.float64),
        "rope/video/band0_freq_table_imag": video_freqs_0.imag.astype(np.float64),
        # Video band1 (2*d//6) freq table
        "rope/video/band1_freq_table_real": video_freqs_1.real.astype(np.float64),
        "rope/video/band1_freq_table_imag": video_freqs_1.imag.astype(np.float64),
        # Video band2 (2*d//6) freq table
        "rope/video/band2_freq_table_real": video_freqs_2.real.astype(np.float64),
        "rope/video/band2_freq_table_imag": video_freqs_2.imag.astype(np.float64),
        # rope_apply_3d
        "rope/video/rope_apply_3d/input": x_3d_input,
        "rope/video/rope_apply_3d/output": x_3d_output,
        "rope/video/rope_apply_3d/grid_sizes": grid_sizes_3d,
        # rope_apply_1d
        "rope/audio/rope_apply_1d/input": x_1d_input,
        "rope/audio/rope_apply_1d/output": x_1d_output,
        "rope/audio/rope_apply_1d/grid_sizes": grid_sizes_1d,
        # metadata
        "meta/video_dim": np.array(VIDEO_DIM, dtype=np.int32),
        "meta/video_num_heads": np.array(VIDEO_NUM_HEADS, dtype=np.int32),
        "meta/video_head_dim": np.array(VIDEO_HEAD_DIM, dtype=np.int32),
        "meta/audio_dim": np.array(AUDIO_DIM, dtype=np.int32),
        "meta/audio_num_heads": np.array(AUDIO_NUM_HEADS, dtype=np.int32),
        "meta/audio_head_dim": np.array(AUDIO_HEAD_DIM, dtype=np.int32),
        "meta/rope_theta": np.array(ROPE_THETA, dtype=np.float64),
        "meta/audio_rope_scaling": np.array(AUDIO_TEMPORAL_ROPE_SCALING, dtype=np.float64),
        "meta/max_seq_len": np.array(MAX_SEQ_LEN, dtype=np.int32),
        "meta/tier": np.array(1, dtype=np.int32),
        "meta/source": np.bytes_("pt_oracle.py / pure-numpy RoPE"),
    }

    if out_path:
        np.savez_compressed(out_path, **results)
        _log(f"Saved {len(results)} arrays to {out_path} "
             f"(compressed, {_fmt_size(out_path)})")

    return results


# ── Tier 1/2/3: PyTorch model dumps (requires torch + Ovi) ──────────────────

def _import_ovi():
    """Import Ovi modules — may raise ImportError if torch/Ovi not installed."""
    try:
        import torch  # noqa: F401
    except ImportError:
        raise ImportError(
            "PyTorch is required for model-based oracle dumps. "
            "Install with: pip install torch"
        )

    # Add the parent Ovi repo to sys.path so we can import from ovi/
    ovi_root = os.environ.get("OVI_ROOT", "/workspace/Ovi")
    if ovi_root not in sys.path:
        sys.path.insert(0, ovi_root)

    try:
        from ovi.modules.model import (  # noqa: F401
            WanModel, WanAttentionBlock, WanSelfAttention,
            WanLayerNorm, WanRMSNorm, Head, ModulationAdd,
            rope_params, rope_apply, rope_apply_1d, rope_apply_3d,
            sinusoidal_embedding_1d,
        )
        from ovi.modules.fusion import FusionModel  # noqa: F401
    except ImportError as e:
        raise ImportError(
            f"Cannot import Ovi modules from {ovi_root}: {e}. "
            "Install Ovi dependencies with: pip install -r requirements.txt"
        )


def _torch_seed(seed: int):
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _torch_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def dump_rope_torch(out_path: str, seed: int = 0) -> dict[str, np.ndarray]:
    """Dump RoPE freq tables and rope_apply using the real PyTorch Ovi functions."""
    import torch
    from ovi.modules.model import rope_params, rope_apply

    _torch_seed(seed)
    device = _torch_device()

    d = VIDEO_HEAD_DIM  # 128
    d6 = d // 6          # 21

    # Video 3D-split freqs
    video_freqs = torch.cat([
        rope_params(MAX_SEQ_LEN, d - 4 * d6),
        rope_params(MAX_SEQ_LEN, 2 * d6),
        rope_params(MAX_SEQ_LEN, 2 * d6),
    ], dim=1)
    # Audio 1D scaled freqs
    audio_freqs = rope_params(MAX_SEQ_LEN, d - 4 * d6,
                              freqs_scaling=AUDIO_TEMPORAL_ROPE_SCALING)

    # rope_apply_3d test
    B, n = 1, VIDEO_NUM_HEADS
    f, h, w = 8, 8, 8
    seq_len = f * h * w
    grid_sizes_3d = torch.tensor([[f, h, w]], dtype=torch.long, device=device)
    x_3d = torch.randn(B, seq_len + 8, n, d * 2, device=device)
    x_3d_out = rope_apply(x_3d, grid_sizes_3d, video_freqs)

    # rope_apply_1d test
    l = 512
    grid_sizes_1d = torch.tensor([[l]], dtype=torch.long, device=device)
    x_1d = torch.randn(B, l + 8, n, d * 2, device=device)
    x_1d_out = rope_apply(x_1d, grid_sizes_1d, audio_freqs)

    results = {
        "seed": np.array(seed, dtype=np.int64),
        "rope/video/freq_table_real": video_freqs.real.cpu().numpy().astype(np.float64),
        "rope/video/freq_table_imag": video_freqs.imag.cpu().numpy().astype(np.float64),
        "rope/audio/freq_table_real": audio_freqs.real.cpu().numpy().astype(np.float64),
        "rope/audio/freq_table_imag": audio_freqs.imag.cpu().numpy().astype(np.float64),
        "rope/video/rope_apply_3d/input": x_3d.cpu().numpy().astype(np.float32),
        "rope/video/rope_apply_3d/output": x_3d_out.cpu().numpy().astype(np.float32),
        "rope/video/rope_apply_3d/grid_sizes": grid_sizes_3d.cpu().numpy(),
        "rope/audio/rope_apply_1d/input": x_1d.cpu().numpy().astype(np.float32),
        "rope/audio/rope_apply_1d/output": x_1d_out.cpu().numpy().astype(np.float32),
        "rope/audio/rope_apply_1d/grid_sizes": grid_sizes_1d.cpu().numpy(),
        "meta/tier": np.array(1, dtype=np.int32),
        "meta/source": np.bytes_("pt_oracle.py / PyTorch RoPE"),
    }

    if out_path:
        np.savez_compressed(out_path, **results)
        _log(f"Saved {len(results)} arrays to {out_path} "
             f"(compressed, {_fmt_size(out_path)})")

    return results


def dump_self_attn_block(out_path: str, seed: int = 0,
                         ckpt_path: str | None = None) -> dict[str, np.ndarray]:
    """Dump one WanAttentionBlock self-attn path (Gate 1b).

    Requires the Ovi model checkpoint at ckpt_path. Loads a single block
    with its weights, runs a forward pass with random seeded inputs, and
    dumps all intermediate tensors.
    """
    import torch
    from ovi.modules.model import WanAttentionBlock
    from ovi.modules.fusion import FusionModel

    _torch_seed(seed)
    device = _torch_device()

    # Build a minimal WanModel to get one block's weights loaded
    if ckpt_path and os.path.exists(ckpt_path):
        fusion = FusionModel(
            video_config={
                "model_type": "ti2v",
                "patch_size": list(VIDEO_PATCH_SIZE),
                "text_len": TEXT_LEN,
                "in_dim": VIDEO_IN_DIM,
                "dim": VIDEO_DIM,
                "ffn_dim": 14336,
                "freq_dim": FREQ_DIM,
                "text_dim": TEXT_DIM,
                "out_dim": VIDEO_OUT_DIM,
                "num_heads": VIDEO_NUM_HEADS,
                "num_layers": 1,  # only need one
                "qk_norm": True,
                "cross_attn_norm": True,
                "eps": 1e-6,
            },
            audio_config={
                "model_type": "t2a",
                "patch_size": [1],
                "text_len": TEXT_LEN,
                "in_dim": AUDIO_IN_DIM,
                "dim": AUDIO_DIM,
                "ffn_dim": 14336,
                "freq_dim": FREQ_DIM,
                "text_dim": TEXT_DIM,
                "out_dim": AUDIO_OUT_DIM,
                "num_heads": AUDIO_NUM_HEADS,
                "num_layers": 1,
                "qk_norm": True,
                "cross_attn_norm": True,
                "temporal_rope_scaling_factor": AUDIO_TEMPORAL_ROPE_SCALING,
                "eps": 1e-6,
            },
        )
        # Load weights
        import safetensors.torch
        state = safetensors.torch.load_file(ckpt_path, device="cpu")
        # Strip fusion prefixes for block-0 weights
        key_map = {}
        for full_key in state:
            # video_model.blocks.0.self_attn.q.weight → blocks.0.self_attn.q.weight
            if full_key.startswith("video_model."):
                key_map[full_key[len("video_model."):]] = full_key
        video_state = {k: state[v] for k, v in key_map.items()}
        fusion.video_model.load_state_dict(video_state, strict=False)
        block = fusion.video_model.blocks[0]
        block = block.to(device)
    else:
        # Fallback: create a single block with random weights (validates API shape)
        _log("WARNING: No checkpoint provided; using random weights (shapes only).")
        block = WanAttentionBlock(
            cross_attn_type='t2v_cross_attn',
            dim=VIDEO_DIM,
            ffn_dim=14336,
            num_heads=VIDEO_NUM_HEADS,
            window_size=(-1, -1),
            qk_norm=True,
            cross_attn_norm=True,
            eps=1e-6,
        ).to(device)

    block.eval()

    d = VIDEO_HEAD_DIM
    d6 = d // 6
    video_freqs = torch.cat([
        rope_params(MAX_SEQ_LEN, d - 4 * d6),
        rope_params(MAX_SEQ_LEN, 2 * d6),
        rope_params(MAX_SEQ_LEN, 2 * d6),
    ], dim=1).to(device)

    B = 1
    f, h, w = 4, 16, 16
    seq_len = f * h * w
    grid_sizes = torch.tensor([[f, h, w]], dtype=torch.long, device=device)
    seq_lens = torch.tensor([seq_len], dtype=torch.long, device=device)

    x = torch.randn(B, seq_len + 8, VIDEO_DIM, device=device)
    e = torch.randn(B, seq_len + 8, 6, VIDEO_DIM, dtype=torch.bfloat16, device=device)
    context = torch.randn(B, TEXT_LEN + 32, VIDEO_DIM, device=device)
    context_lens = torch.tensor([TEXT_LEN], dtype=torch.long, device=device)

    with torch.no_grad():
        x_input = x.clone()
        y = block(x, e, seq_lens, grid_sizes, video_freqs, context, context_lens)

    results = {
        "seed": np.array(seed, dtype=np.int64),
        "block_0/self_attn/input": x_input.cpu().numpy().astype(np.float32),
        "block_0/self_attn/output": y.cpu().numpy().astype(np.float32),
        "block_0/modulation_e": e.float().cpu().numpy(),
        "block_0/context": context.cpu().numpy().astype(np.float32),
        "block_0/grid_sizes": grid_sizes.cpu().numpy(),
        "block_0/seq_lens": seq_lens.cpu().numpy(),
        "meta/tier": np.array(1, dtype=np.int32),
        "meta/source": np.bytes_("pt_oracle.py / PyTorch self-attn block"),
    }

    if out_path:
        np.savez_compressed(out_path, **results)
        _log(f"Saved {len(results)} arrays to {out_path}")

    return results


def dump_fusion_block(out_path: str, seed: int = 0,
                      ckpt_path: str | None = None) -> dict[str, np.ndarray]:
    """Dump one fusion cross-attn block (Gate 3a).

    Requires Ovi checkpoint. Runs single_fusion_block_forward with random
    seeded inputs and dumps all cross-modal intermediates.
    """
    import torch
    from ovi.modules.model import WanModel, rope_params
    from ovi.modules.fusion import FusionModel

    _torch_seed(seed)
    device = _torch_device()

    if ckpt_path and os.path.exists(ckpt_path):
        fusion = FusionModel(
            video_config={
                "model_type": "ti2v", "patch_size": list(VIDEO_PATCH_SIZE),
                "text_len": TEXT_LEN, "in_dim": VIDEO_IN_DIM, "dim": VIDEO_DIM,
                "ffn_dim": 14336, "freq_dim": FREQ_DIM, "text_dim": TEXT_DIM,
                "out_dim": VIDEO_OUT_DIM, "num_heads": VIDEO_NUM_HEADS,
                "num_layers": 1, "qk_norm": True, "cross_attn_norm": True, "eps": 1e-6,
            },
            audio_config={
                "model_type": "t2a", "patch_size": [1], "text_len": TEXT_LEN,
                "in_dim": AUDIO_IN_DIM, "dim": AUDIO_DIM,
                "ffn_dim": 14336, "freq_dim": FREQ_DIM, "text_dim": TEXT_DIM,
                "out_dim": AUDIO_OUT_DIM, "num_heads": AUDIO_NUM_HEADS,
                "num_layers": 1, "qk_norm": True, "cross_attn_norm": True,
                "temporal_rope_scaling_factor": AUDIO_TEMPORAL_ROPE_SCALING, "eps": 1e-6,
            },
        )
        import safetensors.torch
        state = safetensors.torch.load_file(ckpt_path, device="cpu")
        fusion.load_state_dict(state, strict=False)
    else:
        _log("WARNING: No checkpoint; building empty fusion model (shapes only).")
        fusion = FusionModel(
            video_config={
                "model_type": "ti2v", "patch_size": list(VIDEO_PATCH_SIZE),
                "text_len": TEXT_LEN, "in_dim": VIDEO_IN_DIM, "dim": VIDEO_DIM,
                "ffn_dim": 14336, "freq_dim": FREQ_DIM, "text_dim": TEXT_DIM,
                "out_dim": VIDEO_OUT_DIM, "num_heads": VIDEO_NUM_HEADS,
                "num_layers": 1, "qk_norm": True, "cross_attn_norm": True, "eps": 1e-6,
            },
            audio_config={
                "model_type": "t2a", "patch_size": [1], "text_len": TEXT_LEN,
                "in_dim": AUDIO_IN_DIM, "dim": AUDIO_DIM,
                "ffn_dim": 14336, "freq_dim": FREQ_DIM, "text_dim": TEXT_DIM,
                "out_dim": AUDIO_OUT_DIM, "num_heads": AUDIO_NUM_HEADS,
                "num_layers": 1, "qk_norm": True, "cross_attn_norm": True,
                "temporal_rope_scaling_factor": AUDIO_TEMPORAL_ROPE_SCALING, "eps": 1e-6,
            },
        )
        # Override SP state (no distributed)
        fusion.use_sp = False
        for block in fusion.video_model.blocks:
            block.self_attn.use_sp = False
            block.cross_attn.use_sp = False

    fusion = fusion.to(device)
    fusion.eval()

    # Dummy inputs matching a small grid
    B = 1
    f, h, w = 4, 8, 8
    vid_seq_len = f * h * w
    audio_seq_len = 128

    vid = torch.randn(B, vid_seq_len, VIDEO_DIM, device=device)
    audio = torch.randn(B, audio_seq_len, AUDIO_DIM, device=device)
    t = torch.tensor([500], dtype=torch.long, device=device)  # timestep 500/1000

    vid_context = torch.randn(B, TEXT_LEN, VIDEO_DIM, device=device)
    audio_context = torch.randn(B, TEXT_LEN, AUDIO_DIM, device=device)

    vid_seq_len_t = torch.tensor([vid_seq_len], dtype=torch.long, device=device)
    audio_seq_len_t = torch.tensor([audio_seq_len], dtype=torch.long, device=device)

    # Build kwargs manually for one block
    vid_e, vid_kwargs = _build_block_kwargs(fusion.video_model, vid, t, vid_context,
                                              vid_seq_len_t, f, h, w, device)
    audio_e, audio_kwargs = _build_block_kwargs(fusion.audio_model, audio, t, audio_context,
                                                  audio_seq_len_t, 128, 1, 1, device)

    # Run one fusion block manually
    with torch.no_grad():
        vid_out, audio_out = fusion.single_fusion_block_forward(
            vid_block=fusion.video_model.blocks[0],
            audio_block=fusion.audio_model.blocks[0],
            vid=vid, audio=audio,
            vid_e=vid_e, audio_e=audio_e,
            vid_seq_lens=vid_seq_len_t,
            vid_grid_sizes=vid_kwargs["grid_sizes"],
            vid_freqs=vid_kwargs["freqs"],
            vid_context=vid_context,
            vid_context_lens=torch.tensor([TEXT_LEN], dtype=torch.long, device=device),
            audio_seq_lens=audio_seq_len_t,
            audio_grid_sizes=audio_kwargs["grid_sizes"],
            audio_freqs=audio_kwargs["freqs"],
            audio_context=audio_context,
            audio_context_lens=torch.tensor([TEXT_LEN], dtype=torch.long, device=device),
        )

    results = {
        "seed": np.array(seed, dtype=np.int64),
        "fusion/block_0/video_input": vid.cpu().numpy().astype(np.float32),
        "fusion/block_0/audio_input": audio.cpu().numpy().astype(np.float32),
        "fusion/block_0/video_output": vid_out.cpu().numpy().astype(np.float32),
        "fusion/block_0/audio_output": audio_out.cpu().numpy().astype(np.float32),
        "fusion/block_0/video_context": vid_context.cpu().numpy().astype(np.float32),
        "fusion/block_0/audio_context": audio_context.cpu().numpy().astype(np.float32),
        "meta/tier": np.array(1, dtype=np.int32),
        "meta/source": np.bytes_("pt_oracle.py / PyTorch fusion block"),
    }

    if out_path:
        np.savez_compressed(out_path, **results)
        _log(f"Saved {len(results)} arrays to {out_path}")

    return results


def _build_block_kwargs(model, x, t, context, seq_len, f, h, w, device):
    """Replicate the first half of prepare_transformer_block_kwargs for a single block."""
    import torch
    from ovi.modules.model import sinusoidal_embedding_1d

    # Time embedding
    te = sinusoidal_embedding_1d(model.freq_dim, t).to(device).bfloat16()
    te = model.time_embedding(te)
    e = model.time_projection(te).unflatten(1, (6, model.dim))
    # Context embedding
    context = model.text_embedding(context)
    # Grid sizes
    if model.is_audio_type:
        grid_sizes = torch.tensor([[seq_len.item()]], dtype=torch.long, device=device)
    else:
        grid_sizes = torch.tensor([[f, h, w]], dtype=torch.long, device=device)
    context_lens = torch.tensor([TEXT_LEN], dtype=torch.long, device=device)
    kwargs = {
        "grid_sizes": grid_sizes,
        "freqs": model.freqs.to(device),
        "context": context,
        "context_lens": context_lens,
        "seq_lens": seq_len,
    }
    return e, kwargs


def dump_tower_hidden_states(out_path: str, seed: int = 0,
                             ckpt_path: str | None = None,
                             num_layers: int = VIDEO_NUM_LAYERS,
                             num_steps: int = 2) -> dict[str, np.ndarray]:
    """Dump per-block hidden states for a full 30-layer tower (Tier 2).

    Runs the video tower forward with random latents + cached text embeddings.
    Saves hidden states after each block.
    """
    import torch
    from ovi.modules.model import WanModel, sinusoidal_embedding_1d

    _torch_seed(seed)
    device = _torch_device()

    if ckpt_path and os.path.exists(ckpt_path):
        model = WanModel(
            model_type="ti2v", patch_size=list(VIDEO_PATCH_SIZE),
            text_len=TEXT_LEN, in_dim=VIDEO_IN_DIM, dim=VIDEO_DIM,
            ffn_dim=14336, freq_dim=FREQ_DIM, text_dim=TEXT_DIM,
            out_dim=VIDEO_OUT_DIM, num_heads=VIDEO_NUM_HEADS,
            num_layers=num_layers, qk_norm=True, cross_attn_norm=True, eps=1e-6,
        )
        import safetensors.torch
        state = safetensors.torch.load_file(ckpt_path, device="cpu")
        video_state = {}
        for k, v in state.items():
            if k.startswith("video_model."):
                video_state[k[len("video_model."):]] = v
        model.load_state_dict(video_state, strict=False)
    else:
        _log("WARNING: No checkpoint; using random weights (shapes only).")
        model = WanModel(
            model_type="ti2v", patch_size=list(VIDEO_PATCH_SIZE),
            text_len=TEXT_LEN, in_dim=VIDEO_IN_DIM, dim=VIDEO_DIM,
            ffn_dim=14336, freq_dim=FREQ_DIM, text_dim=TEXT_DIM,
            out_dim=VIDEO_OUT_DIM, num_heads=VIDEO_NUM_HEADS,
            num_layers=num_layers, qk_norm=True, cross_attn_norm=True, eps=1e-6,
        )
    model = model.to(device)
    model.eval()

    B = 1
    f, h, w = VIDEO_NUM_FRAMES // 4, VIDEO_FRAME_H // 16, VIDEO_FRAME_W // 16  # smaller
    seq_len = f * h * w
    x = torch.randn(B, seq_len, VIDEO_DIM, device=device)
    t = torch.tensor([500], dtype=torch.long, device=device)
    context = torch.randn(B, TEXT_LEN, VIDEO_DIM, device=device)
    seq_len_t = torch.tensor([seq_len], dtype=torch.long, device=device)

    results = {
        "seed": np.array(seed, dtype=np.int64),
        "meta/tier": np.array(2, dtype=np.int32),
        "meta/num_layers": np.array(num_layers, dtype=np.int32),
    }

    # Use prepare_transformer_block_kwargs if model has it
    x, e, kwargs = model.prepare_transformer_block_kwargs(
        x=[x.squeeze(0)], t=t, context=context, seq_len=seq_len_t
    )
    # Re-batch
    if isinstance(x, list):
        x = x[0].unsqueeze(0) if x[0].dim() == 2 else x[0]

    results["tower/input"] = x.cpu().numpy().astype(np.float32)

    with torch.no_grad():
        for i, block in enumerate(model.blocks):
            x = block(x, e, kwargs["seq_lens"], kwargs["grid_sizes"],
                      kwargs["freqs"], kwargs["context"], kwargs["context_lens"])
            results[f"block_{i}/hidden_state"] = x.cpu().numpy().astype(np.float32)

    # Post-processing
    x_out = model.post_transformer_block_out(x, kwargs["grid_sizes"], e)
    results["latent/video_final"] = x_out.cpu().numpy().astype(np.float32)

    if out_path:
        np.savez_compressed(out_path, **results)
        _log(f"Saved {len(results)} arrays to {out_path} (tower, {num_layers} layers)")

    return results


def dump_vae_decode(out_path: str, seed: int = 0,
                    vae_ckpt: str | None = None) -> dict[str, np.ndarray]:
    """Dump one video VAE decode frame (Phase 0 / Phase 4 gate).

    Requires the Wan 2.2 VAE checkpoint.
    """
    _torch_seed(seed)
    try:
        _import_ovi()
    except ImportError as e:
        _log(f"VAE dump unavailable: {e}")
        # Fallback: generate a minimal npz with metadata only
        results = {
            "seed": np.array(seed, dtype=np.int64),
            "meta/tier": np.array(1, dtype=np.int32),
            "meta/error": np.bytes_(f"VAE not available: {e}"),
        }
        if out_path:
            np.savez_compressed(out_path, **results)
        return results

    import torch
    from ovi.modules.vae2_2 import Wan2_2_VAE

    device = _torch_device()
    vae = Wan2_2_VAE(z_dim=48)

    if vae_ckpt and os.path.exists(vae_ckpt):
        state = torch.load(vae_ckpt, map_location="cpu", weights_only=True)
        vae.load_state_dict(state, strict=False)
    else:
        _log("WARNING: No VAE checkpoint; using random weights (shapes only).")

    vae = vae.to(device)
    vae.eval()

    B, C, F, H, W = 1, 48, 4, 90, 90  # small test frame batch
    z = torch.randn(B, C, F, H, W, device=device)
    scale = [1.0]

    with torch.no_grad():
        decoded = vae.decode(z, scale)
        # decoded: [B, 3, F*4, H*16, W*16]
        frame_0 = decoded[0, :, 0]  # first decoded frame: [3, H_dec, W_dec]

    results = {
        "seed": np.array(seed, dtype=np.int64),
        "vae/latent_input": z.cpu().numpy().astype(np.float32),
        "vae/video_decode_frame_0": frame_0.cpu().numpy().astype(np.float32),
        "meta/tier": np.array(1, dtype=np.int32),
        "meta/source": np.bytes_("pt_oracle.py / PyTorch VAE decode"),
    }

    if out_path:
        np.savez_compressed(out_path, **results)
        _log(f"Saved {len(results)} arrays to {out_path}")

    return results


# ── End-to-end (Tier 3) ─────────────────────────────────────────────────────

def dump_e2e(out_path: str, seed: int = 0,
             ckpt_path: str | None = None) -> dict[str, np.ndarray]:
    """Run one 720x720_5s clip end-to-end and dump decoded frames + audio.

    This is slow and requires the full model, VAE, T5, and audio VAE checkpoints.
    Only runs when all checkpoints are available.
    """
    _torch_seed(seed)
    try:
        _import_ovi()
    except ImportError as e:
        results = {
            "seed": np.array(seed, dtype=np.int64),
            "meta/tier": np.array(3, dtype=np.int32),
            "meta/error": np.bytes_(f"E2E not available: {e}"),
        }
        if out_path:
            np.savez_compressed(out_path, **results)
        return results

    import torch
    from ovi.ovi_fusion_engine import OviFusionEngine

    device = _torch_device()

    if not ckpt_path or not os.path.exists(ckpt_path):
        results = {
            "seed": np.array(seed, dtype=np.int64),
            "meta/tier": np.array(3, dtype=np.int32),
            "meta/error": np.bytes_(
                "E2E dump requires full model checkpoint at --ckpt-path. "
                "Download with: python download_weights.py --models 720x720_5s"
            ),
            "meta/required_checkpoint": np.bytes_(ckpt_path or "N/A"),
        }
        if out_path:
            np.savez_compressed(out_path, **results)
        return results

    _log("Loading OviFusionEngine for end-to-end dump...")
    # This requires the full config - approximate
    from omegaconf import OmegaConf

    config = OmegaConf.create({
        "model_name": "720x720_5s",
        "mode": "t2v",
        "text_prompt": "A beautiful sunset over the ocean",
        "video_frame_height_width": [720, 720],
        "seed": seed,
        "sample_steps": 2,
        "solver_name": "unipc",
        "shift": 5.0,
        "video_guidance_scale": 4.0,
        "audio_guidance_scale": 3.0,
        "slg_layer": 0,
        "ckpt_dir": str(Path(ckpt_path).parent),
    })

    engine = OviFusionEngine(config=config, device=device, target_dtype=torch.bfloat16)

    generated_video, generated_audio, generated_image = engine.generate(
        text_prompt=config.text_prompt,
        image_path=None,
        video_frame_height_width=[720, 720],
        seed=seed,
        solver_name="unipc",
        sample_steps=2,
        shift=5.0,
        video_guidance_scale=4.0,
        audio_guidance_scale=3.0,
        slg_layer=0,
        video_negative_prompt="",
        audio_negative_prompt="",
    )

    results = {
        "seed": np.array(seed, dtype=np.int64),
        "e2e/video_frames": generated_video.cpu().numpy().astype(np.float32),
        "e2e/audio_waveform": generated_audio.cpu().numpy().astype(np.float32),
        "meta/tier": np.array(3, dtype=np.int32),
        "meta/source": np.bytes_("pt_oracle.py / PyTorch E2E"),
    }

    if out_path:
        np.savez_compressed(out_path, **results)
        _log(f"Saved {len(results)} arrays to {out_path} (E2E)")

    return results


# ── helpers ──────────────────────────────────────────────────────────────────

def _log(msg: str) -> None:
    print(f"[pt_oracle] {msg}", file=sys.stderr)


def _fmt_size(path: str) -> str:
    size = os.path.getsize(path)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024:
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} TB"


# ── CLI ──────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Ovi PyTorch oracle dumper — "
        "generates reference .npz files for parity validation (§8).",
    )
    sub = parser.add_subparsers(dest="command", help="Which dump to produce")

    def _add_common(p):
        p.add_argument("--out-path", required=True, help="Output .npz path")
        p.add_argument("--seed", type=int, default=42, help="Random seed")

    # Tier 1: RoPE (pure numpy — always available)
    p_rope = sub.add_parser("rope", help="Dump RoPE freq tables + rope_apply (Tier 1)")
    _add_common(p_rope)
    p_rope.add_argument("--torch", action="store_true",
                        help="Use PyTorch instead of pure numpy")

    # Tier 1: self-attn block
    p_self = sub.add_parser("self_attn", help="Dump one self-attention block (Gate 1b)")
    _add_common(p_self)
    p_self.add_argument("--ckpt-path", help="Path to model.safetensors")

    # Tier 1: fusion block
    p_fusion = sub.add_parser("fusion", help="Dump one fusion cross-attn block (Gate 3a)")
    _add_common(p_fusion)
    p_fusion.add_argument("--ckpt-path", help="Path to model.safetensors")

    # Tier 1: VAE decode
    p_vae = sub.add_parser("vae", help="Dump one VAE decode frame (Phase 0 gate)")
    _add_common(p_vae)
    p_vae.add_argument("--vae-ckpt", help="Path to Wan2.2_VAE.pth")

    # Tier 2: tower hidden states
    p_tower = sub.add_parser("tower", help="Dump per-block hidden states (Tier 2)")
    _add_common(p_tower)
    p_tower.add_argument("--ckpt-path", help="Path to model.safetensors")
    p_tower.add_argument("--num-layers", type=int, default=VIDEO_NUM_LAYERS,
                         help="Number of layers to dump")
    p_tower.add_argument("--num-steps", type=int, default=2,
                         help="Number of diffusion steps")

    # Tier 3: end-to-end
    p_e2e = sub.add_parser("e2e", help="End-to-end 720x720_5s clip (Tier 3)")
    _add_common(p_e2e)
    p_e2e.add_argument("--ckpt-path", help="Path to model.safetensors")

    # All gates
    p_all = sub.add_parser("all", help="Dump all available tiers")
    p_all.add_argument("--out-dir", required=True, help="Output directory for .npz files")
    p_all.add_argument("--seed", type=int, default=42, help="Random seed")
    p_all.add_argument("--ckpt-path", help="Path to model.safetensors")
    p_all.add_argument("--vae-ckpt", help="Path to Wan2.2_VAE.pth")
    p_all.add_argument("--torch", action="store_true",
                       help="Use PyTorch for RoPE instead of pure numpy")

    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 1

    out_dir = os.path.dirname(args.out_path if hasattr(args, "out_path") else
                              getattr(args, "out_dir", "."))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    try:
        if args.command == "rope":
            if getattr(args, "torch", False):
                dump_rope_torch(args.out_path, args.seed)
            else:
                _dump_rope_numpy(args.out_path, args.seed)
        elif args.command == "self_attn":
            dump_self_attn_block(args.out_path, args.seed, args.ckpt_path)
        elif args.command == "fusion":
            dump_fusion_block(args.out_path, args.seed, args.ckpt_path)
        elif args.command == "vae":
            dump_vae_decode(args.out_path, args.seed, args.vae_ckpt)
        elif args.command == "tower":
            dump_tower_hidden_states(args.out_path, args.seed, args.ckpt_path,
                                     args.num_layers, args.num_steps)
        elif args.command == "e2e":
            dump_e2e(args.out_path, args.seed, args.ckpt_path)
        elif args.command == "all":
            out_dir = args.out_dir
            os.makedirs(out_dir, exist_ok=True)
            # Tier 1: RoPE (always available)
            if getattr(args, "torch", False):
                dump_rope_torch(os.path.join(out_dir, "rope.npz"), args.seed)
            else:
                _dump_rope_numpy(os.path.join(out_dir, "rope.npz"), args.seed)

            # Tier 1: self-attn block (needs checkpoint)
            try:
                dump_self_attn_block(os.path.join(out_dir, "self_attn.npz"),
                                    args.seed, args.ckpt_path)
            except (ImportError, FileNotFoundError) as e:
                _log(f"Skipping self_attn: {e}")

            # Tier 1: fusion block (needs checkpoint)
            try:
                dump_fusion_block(os.path.join(out_dir, "fusion.npz"),
                                 args.seed, args.ckpt_path)
            except (ImportError, FileNotFoundError) as e:
                _log(f"Skipping fusion: {e}")

            # Tier 1: VAE decode (needs VAE checkpoint)
            try:
                dump_vae_decode(os.path.join(out_dir, "vae.npz"),
                               args.seed, args.vae_ckpt)
            except (ImportError, FileNotFoundError) as e:
                _log(f"Skipping vae: {e}")

            # Tier 2: tower
            try:
                dump_tower_hidden_states(os.path.join(out_dir, "tower.npz"),
                                        args.seed, args.ckpt_path)
            except (ImportError, FileNotFoundError) as e:
                _log(f"Skipping tower: {e}")

            # Tier 3: E2E
            try:
                dump_e2e(os.path.join(out_dir, "e2e.npz"), args.seed, args.ckpt_path)
            except (ImportError, FileNotFoundError) as e:
                _log(f"Skipping e2e: {e}")

            _log(f"All dumps complete → {out_dir}/")

        return 0

    except NotImplementedError as e:
        _log(f"ERROR: {e}")
        return 2
    except Exception as e:
        _log(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())