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

# ── CPU compatibility: monkey-patch flash_attention → attention fallback ────

_CPU_PATCHED = False


def _ensure_cpu_attention():
    """Monkey-patch flash_attention to use CPU-compatible scaled_dot_product_attention.

    The Ovi self-attn path calls flash_attention which asserts CUDA. On CPU
    we redirect to the attention() wrapper which falls back to PyTorch's
    scaled_dot_product_attention when flash-attn is not installed.
    """
    global _CPU_PATCHED
    if _CPU_PATCHED:
        return
    import torch
    if torch.cuda.is_available():
        _CPU_PATCHED = True
        return  # CUDA available, no patch needed

    # Ensure Ovi modules are importable
    ovi_root = os.environ.get("OVI_ROOT", "/workspace/ovi-mlx")
    if ovi_root not in sys.path:
        sys.path.insert(0, ovi_root)

    # Monkey-patch torch.cuda.current_device BEFORE importing Ovi modules
    # (ovi.modules.t5 calls torch.cuda.current_device() at class-def time)
    _real_cuda_device = getattr(torch.cuda, "current_device", None)
    def _cpu_device():
        return 0
    torch.cuda.current_device = _cpu_device

    # Must patch flash_attention BEFORE importing model — the function reference is captured at import time
    import ovi.modules.attention as attn_mod
    import ovi.modules.model as model_mod

    # Restore CUDA device function
    if _real_cuda_device is not None:
        torch.cuda.current_device = _real_cuda_device

    def _cpu_flash_attention(*args, **kwargs):
        return attn_mod.attention(*args, **kwargs)

    model_mod.flash_attention = _cpu_flash_attention
    attn_mod.flash_attention = _cpu_flash_attention
    _CPU_PATCHED = True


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


# ── Phase 1 Gate 1b: single block self-attn-only output ──────────────────────


def dump_self_attn_only_block(out_path: str, seed: int = 0,
                              ckpt_path: str | None = None) -> dict[str, np.ndarray]:
    """Dump one block's SELF-ATTENTION-ONLY intermediate (Gate 1b target).

    Runs the self-attention path of a single WanAttentionBlock (modulation,
    QK-norm, RoPE, scaled-dot-product attention) and captures the output
    AFTER the self-attn residual (``x + attn_out * gate``) but BEFORE the
    cross-attention and FFN paths. This provides the exact target for the
    Mac-side Gate 1b (cos >= 0.999) component-level parity check.

    On CPU (no flash-attn) we monkey-patch flash_attention to use PyTorch's
    scaled_dot_product_attention as a fallback. The numerical results are
    equivalent for the shapes/seed we use.

    Saved keys:
      block_0/self_attn/input         — [B, L, dim] input hidden states
      block_0/self_attn/qkv            — [B, L, n, d*3] Q,K,V after QK-norm
      block_0/self_attn/qkv_rope       — [B, L, n, d*3] Q,K,V after RoPE application
      block_0/self_attn/attn_out       — [B, L, n, d] attention output
      block_0/self_attn/output         — [B, L, dim] after attn * gate + x residual
      block_0/modulation_chunks        — 6× [B, L, dim] modulation splits
      block_0/grid_sizes               — [B, 3] grid sizes
      block_0/freqs_real, /freqs_imag  — RoPE freq table
    """
    _ensure_cpu_attention()
    import torch
    from ovi.modules.model import WanAttentionBlock, WanSelfAttention, rope_params, rope_apply

    _torch_seed(seed)
    device = "cpu"  # CPU-only for self-attn parity dump

    # Use random weights (shapes only — no checkpoint needed for component test)
    _log("Building single block with random weights (component-level parity)...")
    block = WanAttentionBlock(
        cross_attn_type='t2v_cross_attn',
        dim=VIDEO_DIM,
        ffn_dim=14336,
        num_heads=VIDEO_NUM_HEADS,
        window_size=(-1, -1),
        qk_norm=True,
        cross_attn_norm=True,
        eps=1e-6,
    )
    block = block.to(torch.bfloat16).to(device).eval()

    d = VIDEO_HEAD_DIM
    d6 = d // 6
    # Build RoPE freq table (complex, keep as float32 complex)
    freqs = torch.cat([
        rope_params(MAX_SEQ_LEN, d - 4 * d6),
        rope_params(MAX_SEQ_LEN, 2 * d6),
        rope_params(MAX_SEQ_LEN, 2 * d6),
    ], dim=1)  # [1024, d//2] complex64

    B = 1
    f, h, w = 4, 8, 8  # small grid
    seq_len = f * h * w  # 256
    grid_sizes = torch.tensor([[f, h, w]], dtype=torch.long, device=device)
    seq_lens = torch.tensor([seq_len], dtype=torch.long, device=device)

    x = torch.randn(B, seq_len + 8, VIDEO_DIM, dtype=torch.bfloat16, device=device)
    e = torch.randn(B, seq_len + 8, 6, VIDEO_DIM, dtype=torch.bfloat16, device=device)
    # Context not needed for self-attn-only, but we include it for completeness
    context = torch.randn(B, TEXT_LEN + 32, VIDEO_DIM, dtype=torch.bfloat16, device=device)

    x_input = x.clone()

    with torch.no_grad():
        # Split modulation exactly as WanAttentionBlock.forward does
        e_mod = block.modulation(e)
        e_chunks = e_mod.chunk(6, dim=2)  # e[0]..e[5], each [B, L, 1, dim]

        # Self-attention modulation: shift + scale
        norm1_out = block.norm1(x)
        sa_input = norm1_out * (1 + e_chunks[1].squeeze(2)) + e_chunks[0].squeeze(2)

        # Run self-attention with Q,K,V capture
        # Decompose self_attn.forward to capture intermediate Q,K,V
        n = VIDEO_NUM_HEADS  # 24
        d_head = VIDEO_HEAD_DIM  # 128
        # self_attn.qkv_fn returns (q, k, v) tuple
        q, k, v = block.self_attn.qkv_fn(sa_input)  # each [B, L, n, d]

        # Apply RoPE
        q_rope = rope_apply(q, grid_sizes, freqs.to(device))
        k_rope = rope_apply(k, grid_sizes, freqs.to(device))
        qkv_rope = torch.cat([q_rope, k_rope, v], dim=-1)  # [B, L, n, d*3]

        # Attention (via our patched flash_attention → CPU fallback)
        attn_out = block.self_attn(
            sa_input, seq_lens, grid_sizes, freqs.to(device)
        )  # [B, L, n, d]

        # Self-attn residual with gate
        x_sa = x + attn_out * e_chunks[2].squeeze(2)

    results = {
        "seed": np.array(seed, dtype=np.int64),
        "block_0/self_attn/input": x_input.float().cpu().numpy().astype(np.float32),
        "block_0/self_attn/q": q.float().cpu().numpy().astype(np.float32),
        "block_0/self_attn/k": k.float().cpu().numpy().astype(np.float32),
        "block_0/self_attn/v": v.float().cpu().numpy().astype(np.float32),
        "block_0/self_attn/qkv_rope": qkv_rope.float().cpu().numpy().astype(np.float32),
        "block_0/self_attn/attn_out": attn_out.float().cpu().numpy().astype(np.float32),
        "block_0/self_attn/output": x_sa.float().cpu().numpy().astype(np.float32),
        "block_0/modulation_chunk_0": e_chunks[0].float().cpu().numpy().astype(np.float32),
        "block_0/modulation_chunk_1": e_chunks[1].float().cpu().numpy().astype(np.float32),
        "block_0/modulation_chunk_2": e_chunks[2].float().cpu().numpy().astype(np.float32),
        "block_0/modulation_chunk_3": e_chunks[3].float().cpu().numpy().astype(np.float32),
        "block_0/modulation_chunk_4": e_chunks[4].float().cpu().numpy().astype(np.float32),
        "block_0/modulation_chunk_5": e_chunks[5].float().cpu().numpy().astype(np.float32),
        "block_0/grid_sizes": grid_sizes.cpu().numpy(),
        "block_0/seq_lens": seq_lens.cpu().numpy(),
        "block_0/freqs_real": freqs.real.cpu().numpy().astype(np.float32),
        "block_0/freqs_imag": freqs.imag.cpu().numpy().astype(np.float32),
        "meta/dim": np.array(VIDEO_DIM, dtype=np.int32),
        "meta/num_heads": np.array(VIDEO_NUM_HEADS, dtype=np.int32),
        "meta/head_dim": np.array(VIDEO_HEAD_DIM, dtype=np.int32),
        "meta/seq_len": np.array(seq_len, dtype=np.int32),
        "meta/f": np.array(f, dtype=np.int32),
        "meta/h": np.array(h, dtype=np.int32),
        "meta/w": np.array(w, dtype=np.int32),
        "meta/tier": np.array(1, dtype=np.int32),
        "meta/gate": np.bytes_("1b"),
        "meta/source": np.bytes_("pt_oracle.py / self-attn-only block (Gate 1b)"),
    }

    if out_path:
        np.savez_compressed(out_path, **results)
        _log(f"Saved {len(results)} arrays to {out_path} "
             f"(compressed, {_fmt_size(out_path)})")

    return results


# ── Phase 1 Gate 1c: full tower self-attn-only, cross-attn stubbed ───────────


def _build_self_attn_only_block(original_block):
    """Build a new WanAttentionBlock that skips cross-attention (identity).

    Returns a block where cross_attn is replaced with nn.Identity, so the
    forward pass runs self-attn + FFN but NOT cross-attn. This is the
    "cross-attn stubbed" mode needed for Gate 1c (pure self-attn tower).
    """
    import torch
    from ovi.modules.model import WanAttentionBlock

    # Deep-copy the block's state
    new_block = WanAttentionBlock(
        cross_attn_type='t2v_cross_attn',
        dim=original_block.dim,
        ffn_dim=original_block.ffn_dim,
        num_heads=original_block.num_heads,
        window_size=original_block.window_size,
        qk_norm=original_block.qk_norm,
        cross_attn_norm=original_block.cross_attn_norm,
        eps=original_block.eps,
    )
    # Copy weights from original block
    new_block.load_state_dict(original_block.state_dict())
    # Stub cross-attn to multi-arg identity (called as cross_attn(norm3(x), context, context_lens))
    class _MultiArgIdentity(torch.nn.Module):
        def forward(self, x, *args, **kwargs):
            return x
    new_block.cross_attn = _MultiArgIdentity()
    # Stub norm3 to identity (no cross-attn, no norm needed)
    new_block.norm3 = torch.nn.Identity()
    return new_block


def dump_tower_self_attn_only(out_path: str, seed: int = 0,
                               ckpt_path: str | None = None,
                               num_layers: int = VIDEO_NUM_LAYERS) -> dict[str, np.ndarray]:
    """Dump full 30-layer video tower with cross-attn stubbed (Gate 1c target).

    Runs the video tower forward with ONLY self-attention + FFN (cross-attn
    bypassed as identity). Captures per-block hidden states AND the final
    latent (after Head). This provides the Gate 1c reference for the Mac-side
    parity validation.

    Memory-constrained: iterates a single block 30 times instead of building
    all 30 blocks at once, staying within ~2 GB peak RSS (under 4 GB cgroup
    limit).

    The tower runs in bfloat16 on CPU using PyTorch's scaled_dot_product_attention
    as the attention backend (flash-attn is CUDA-only).

    Saved keys:
      tower/input                      — [B, L, dim] first block input
      block_{i}/self_attn_hidden_state — [B, L, dim] hidden state after block i
      latent/video_final_self_attn     — [B, L, out_prod] final latent after Head
    """
    _ensure_cpu_attention()
    import gc
    import torch
    from ovi.modules.model import WanModel, WanAttentionBlock, sinusoidal_embedding_1d

    _torch_seed(seed)
    device = "cpu"

    # Build a single-block model to get embeddings, then iterate one block
    _log(f"Building 1-layer model for embedding path (memory-constrained)...")
    model = WanModel(
        model_type="ti2v", patch_size=list(VIDEO_PATCH_SIZE),
        text_len=TEXT_LEN, in_dim=VIDEO_IN_DIM, dim=VIDEO_DIM,
        ffn_dim=14336, freq_dim=FREQ_DIM, text_dim=TEXT_DIM,
        out_dim=VIDEO_OUT_DIM, num_heads=VIDEO_NUM_HEADS,
        num_layers=1, qk_norm=True, cross_attn_norm=True, eps=1e-6,
    )

    # Stub the single block
    block_template = _build_self_attn_only_block(model.blocks[0])
    model.blocks[0] = block_template
    model = model.to(torch.bfloat16).to(device).eval()

    B = 1
    f, h, w = 4, 16, 16  # 1024 seq tokens
    seq_len = f * h * w
    x = torch.randn(B, seq_len + 8, VIDEO_DIM, dtype=torch.bfloat16, device=device)
    t = torch.tensor([500], dtype=torch.long, device=device)
    context = torch.randn(B, TEXT_LEN + 32, VIDEO_DIM, dtype=torch.bfloat16, device=device)
    seq_len_t = torch.tensor([seq_len], dtype=torch.long, device=device)

    # Skip text_embedding — cross-attn is stubbed (identity), so context doesn't
    # flow through the model. Pass 3072-dim context directly.

    # Grid sizes and freqs
    grid_sizes = torch.tensor([[f, h, w]], dtype=torch.long, device=device)
    freqs = model.freqs.to(device)

    # Time embedding — expand t to [B, seq_len] first, matching PT WanModel
    t_expanded = t.unsqueeze(1).expand(B, seq_len + 8).contiguous()  # [B, L_with_pad]
    te = sinusoidal_embedding_1d(model.freq_dim, t_expanded.reshape(-1)).to(device)
    te = te.reshape(1, seq_len + 8, model.freq_dim)              # [B, L, freq_dim]
    e_time = model.time_embedding(te.to(torch.bfloat16))         # [B, L, dim] for Head
    e_mod = model.time_projection(e_time)                         # [B, L, 18432]
    e_mod = e_mod.unflatten(2, (6, model.dim))                   # [B, L, 6, dim] for blocks

    results = {
        "seed": np.array(seed, dtype=np.int64),
        "meta/tier": np.array(1, dtype=np.int32),
        "meta/gate": np.bytes_("1c"),
        "meta/num_layers": np.array(num_layers, dtype=np.int32),
        "meta/seq_len": np.array(seq_len, dtype=np.int32),
        "tower/grid_sizes": grid_sizes.cpu().numpy(),
        "tower/seq_lens": seq_len_t.cpu().numpy(),
    }
    results["tower/input"] = x.float().cpu().numpy().astype(np.float32)

    _log(f"Running self-attn-only tower ({num_layers} iterations, seq_len={seq_len})...")
    import time as _time
    t_start = _time.time()

    # Detach the single block for iteration — avoid holding model refs
    block = model.blocks[0]
    # Free model references we no longer need
    del model.blocks[:]
    gc.collect()

    with torch.no_grad():
        for i in range(num_layers):
            x = block(x, e_mod, seq_len_t, grid_sizes, freqs, context,
                      torch.tensor([TEXT_LEN], dtype=torch.long, device=device))
            results[f"block_{i}/self_attn_hidden_state"] = x.float().cpu().numpy().astype(np.float32)
            if (i + 1) % 5 == 0 or i == num_layers - 1:
                _log(f"  block {i+1}/{num_layers} done "
                     f"({_time.time() - t_start:.1f}s)")

    # Post-processing: Head
    # Use the model's head directly (already bf16)
    with torch.no_grad():
        x_final = model.head(x, e_time.to(torch.bfloat16))
    results["latent/video_final_self_attn"] = x_final.float().cpu().numpy().astype(np.float32)

    del block, x
    gc.collect()

    elapsed = _time.time() - t_start
    _log(f"Tower forward done in {elapsed:.1f}s")

    results["meta/source"] = np.bytes_("pt_oracle.py / self-attn-only tower, cross-attn stubbed, single-block iterated (Gate 1c)")

    if out_path:
        np.savez_compressed(out_path, **results)
        _log(f"Saved {len(results)} arrays to {out_path} "
             f"(compressed, {_fmt_size(out_path)})")

    return results


# ── Tier 1: VAE decode ───────────────────────────────────────────────────────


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
    vae = Wan2_2_VAE(z_dim=48, device=device)

    if vae_ckpt and os.path.exists(vae_ckpt):
        state = torch.load(vae_ckpt, map_location="cpu", weights_only=True)
        vae.model.load_state_dict(state, strict=False)
    else:
        _log("WARNING: No VAE checkpoint; using random weights (shapes only).")

    vae.model.to(device)
    vae.model.eval()

    B, C, F, H, W = 1, 48, 1, 8, 8  # small test frame batch (CPU-safe)
    z = torch.randn(B, C, F, H, W, device=device)
    scale = vae.scale  # [mean_tensor, 1/std_tensor]

    with torch.no_grad():
        decoded = vae.model.decode(z, scale)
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


# ── Phase 4: Audio decode (TOD VAE + BigVGAN) ───────────────────────────────

def dump_audio_decode(
    out_path: str,
    seed: int = 0,
    vae_ckpt: str | None = None,
    bigvgan_ckpt: str | None = None,
    audio_latent_path: str | None = None,
    latent_len: int = 157,
) -> dict[str, np.ndarray]:
    """Phase 4-2 oracle: audio latent → mel → waveform (Gate 4 target).

    Dumps the full PT audio decode chain for parity validation:
      1. Random audio latent (or from file) [1, 20, L]
      2. TOD VAE decode → mel [1, 80, L_mel]
      3. BigVGAN vocode → waveform [1, 1, T_wav]

    When checkpoints are available (vae_ckpt, bigvgan_ckpt), loads real weights.
    Otherwise falls back to random weights for shape/API validation.

    Saved keys (naming convention uses '/' namespace separator):
      audio_decode/seed                     — random seed (int64)
      audio_decode/latent_input             — [1, 20, L] audio latent
      audio_decode/mel                      — [1, 80, L_mel] VAE decoder output
      audio_decode/waveform                 — [1, 1, T_wav] BigVGAN output
      audio_decode/vae/data_mean            — [1, 80, 1] VAE data_mean
      audio_decode/vae/data_std             — [1, 80, 1] VAE data_std
      audio_decode/vae/embed_dim            — 20
      audio_decode/vae/data_dim             — 80  
      audio_decode/bigvgan/num_upsamples    — 6
      audio_decode/meta/has_real_weights    — bool: whether real checkpoints used
      meta/tier                             — 4
      meta/gate                             — 4
      meta/source                           — description string
    """
    _torch_seed(seed)
    import torch
    device = "cpu"

    # Ensure OVI_ROOT is on sys.path before imports
    ovi_root = os.environ.get("OVI_ROOT", "/workspace/Ovi")
    if ovi_root not in sys.path:
        sys.path.insert(0, ovi_root)

    # ── 1. Monkey-patch torch.cuda for CPU import ─────────────────────────
    _real_cuda_device = getattr(torch, "current_device", None)
    def _cpu_device():
        return 0

    # Must patch BEFORE importing ovi.modules (t5.py default arg triggers it)
    torch.cuda.current_device = _cpu_device

    try:
        from ovi.modules.mmaudio.ext.autoencoder.vae import VAE_16k, Decoder1D
    except ImportError as e:
        _log(f"Audio VAE import unavailable: {e}")
        if _real_cuda_device is not None:
            torch.cuda.current_device = _real_cuda_device
        results = {
            "seed": np.array(seed, dtype=np.int64),
            "meta/tier": np.array(4, dtype=np.int32),
            "meta/error": np.bytes_(f"Audio VAE not available: {e}"),
        }
        if out_path:
            np.savez_compressed(out_path, **results)
        return results

    try:
        from ovi.modules.mmaudio.ext.bigvgan.models import BigVGANVocoder
    except ImportError as e:
        _log(f"BigVGAN import unavailable: {e}")
        if _real_cuda_device is not None:
            torch.cuda.current_device = _real_cuda_device
        results = {
            "seed": np.array(seed, dtype=np.int64),
            "meta/tier": np.array(4, dtype=np.int32),
            "meta/error": np.bytes_(f"BigVGAN not available: {e}"),
        }
        if out_path:
            np.savez_compressed(out_path, **results)
        return results

    # Restore CUDA device function
    if _real_cuda_device is not None:
        torch.cuda.current_device = _real_cuda_device

    has_real_weights = False

    # ── 2. Create VAE ─────────────────────────────────────────────────────
    vae = VAE_16k()
    if vae_ckpt and os.path.exists(vae_ckpt):
        _log(f"Loading VAE weights from {vae_ckpt} ...")
        state = torch.load(vae_ckpt, map_location="cpu", weights_only=True)
        vae.load_state_dict(state, strict=True)
        has_real_weights = True
    else:
        _log("WARNING: No VAE checkpoint; using random weights (shapes only).")
    vae.remove_weight_norm()
    vae = vae.to(device).eval()
    for p in vae.parameters():
        p.requires_grad_(False)

    # ── 3. Create BigVGAN ─────────────────────────────────────────────────
    from omegaconf import OmegaConf
    bigvgan_cfg_path = os.path.join(
        os.environ.get("OVI_ROOT", "/workspace/Ovi"),
        "ovi/modules/mmaudio/ext/bigvgan/bigvgan_vocoder.yml",
    )
    vocoder_cfg = OmegaConf.load(bigvgan_cfg_path)
    bigvgan = BigVGANVocoder(vocoder_cfg)
    if bigvgan_ckpt and os.path.exists(bigvgan_ckpt):
        _log(f"Loading BigVGAN weights from {bigvgan_ckpt} ...")
        ckpt = torch.load(bigvgan_ckpt, map_location="cpu", weights_only=True)
        bigvgan.load_state_dict(ckpt["generator"], strict=True)
        has_real_weights = has_real_weights and True
    else:
        _log("WARNING: No BigVGAN checkpoint; using random weights (shapes only).")
        has_real_weights = False
    bigvgan.remove_weight_norm()
    bigvgan = bigvgan.to(device).eval()
    for p in bigvgan.parameters():
        p.requires_grad_(False)

    # ── 4. Generate or load audio latent ──────────────────────────────────
    if audio_latent_path and os.path.exists(audio_latent_path):
        _log(f"Loading audio latent from {audio_latent_path} ...")
        latent_data = np.load(audio_latent_path)
        # Support various key names: 'latent/audio_final', 'z', or first array
        for key in ("latent/audio_final", "audio_latent", "z"):
            if key in latent_data:
                z = torch.from_numpy(latent_data[key].astype(np.float32))
                break
        else:
            # Take first numeric array
            for key in sorted(latent_data.files):
                arr = latent_data[key]
                if arr.dtype.kind in "fi":
                    z = torch.from_numpy(arr.astype(np.float32))
                    break
            else:
                z = torch.randn(1, 20, latent_len)
        if z.dim() == 2:
            # [L, 20] → transpose and batch
            z = z.T.unsqueeze(0)  # [1, 20, L]
        elif z.dim() == 3 and z.shape[1] != 20:
            z = z.permute(0, 2, 1)  # [B, L, 20] → [B, 20, L]
    else:
        _log("Generating random audio latent (seed fixed)...")
        rng = torch.Generator(device=device)
        rng.manual_seed(seed)
        z = torch.randn(1, 20, latent_len, generator=rng, device=device)

    z = z.to(device=device, dtype=torch.float32)
    _log(f"Audio latent shape: {z.shape}")

    # ── 5. VAE decode: latent → mel ───────────────────────────────────────
    _log("Running TOD VAE decode (latent → mel) ...")
    with torch.no_grad():
        mel = vae.decode(z, unnormalize=True)
    _log(f"Mel shape: {mel.shape} (expected [1, 80, L_mel])")

    # ── 6. BigVGAN vocode: mel → waveform ────────────────────────────────
    _log("Running BigVGAN vocode (mel → waveform) ...")
    with torch.no_grad():
        waveform = bigvgan(mel)
    _log(f"Waveform shape: {waveform.shape}, range: [{waveform.min():.4f}, {waveform.max():.4f}]")

    # ── 7. Validate output sanity ─────────────────────────────────────────
    # Latent should have reasonable magnitude
    lt_mean = float(z.abs().mean())
    lt_std = float(z.std())
    _log(f"Latent stats: mean_abs={lt_mean:.4f}, std={lt_std:.4f}")

    # Mel should be non-trivial
    mel_range = float(mel.max() - mel.min())
    _log(f"Mel range: {mel_range:.4f}")

    # Waveform should be in [-1, 1] range (tanh output)
    wav_min = float(waveform.min())
    wav_max = float(waveform.max())
    wav_ok = (-1.1 <= wav_min <= 1.1) and (-1.1 <= wav_max <= 1.1) and waveform.shape[1] == 1
    _log(f"Waveform sanity: min={wav_min:.4f}, max={wav_max:.4f}, "
         f"channels={waveform.shape[1]}, {'OK' if wav_ok else 'WARN'}")

    # ── 8. Pack results ───────────────────────────────────────────────────
    results = {
        "seed": np.array(seed, dtype=np.int64),
        "audio_decode/latent_input": z.cpu().numpy().astype(np.float32),
        "audio_decode/mel": mel.cpu().numpy().astype(np.float32),
        "audio_decode/waveform": waveform.cpu().numpy().astype(np.float32),
        "audio_decode/vae/data_mean": vae.data_mean.cpu().numpy().astype(np.float32),
        "audio_decode/vae/data_std": vae.data_std.cpu().numpy().astype(np.float32),
        "audio_decode/vae/embed_dim": np.array(20, dtype=np.int32),
        "audio_decode/vae/data_dim": np.array(80, dtype=np.int32),
        "audio_decode/bigvgan/num_upsamples": np.array(6, dtype=np.int32),
        "audio_decode/bigvgan/upsample_rates": np.array([4, 4, 2, 2, 2, 2], dtype=np.int32),
        "audio_decode/bigvgan/sample_rate": np.array(16000, dtype=np.int32),
        "audio_decode/meta/latent_len": np.array(latent_len, dtype=np.int32),
        "audio_decode/meta/mel_len": np.array(mel.shape[2], dtype=np.int32),
        "audio_decode/meta/waveform_len": np.array(waveform.shape[2], dtype=np.int32),
        "audio_decode/meta/has_real_weights": np.array(has_real_weights, dtype=bool),
        "meta/tier": np.array(4, dtype=np.int32),
        "meta/gate": np.bytes_("4"),
        "meta/source": np.bytes_(
            "pt_oracle.py / PyTorch audio decode (TOD VAE + BigVGAN v1/16k)"
        ),
    }

    if out_path:
        np.savez_compressed(out_path, **results)
        _log(f"Saved {len(results)} arrays to {out_path} "
             f"(compressed, {_fmt_size(out_path)})")

    return results


# ── End-to-end (Tier 3) ─────────────────────────────────────────────────────

def dump_e2e(out_path: str, seed: int = 0,
             ckpt_path: str | None = None) -> dict[str, np.ndarray]:
    """Run one 720x720_5s clip end-to-end and dump decoded frames + audio.

    This is slow and requires the full model, VAE, T5, and audio VAE checkpoints.
    Only runs when all checkpoints are available.
    """
    _torch_seed(seed)
    _ensure_cpu_attention()  # monkey-patch torch.cuda before any Ovi import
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
        "ckpt_dir": str(Path(ckpt_path).parent.parent),  # ckpts/ dir containing Ovi/, Wan2.2-TI2V-5B/, MMAudio/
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

# ── Tier 1: Head + unpatchify (Gate 1c) ──────────────────────────────────────

def dump_head_unpatchify(out_path: str, seed: int = 0) -> dict[str, np.ndarray]:
    """Dump PT Head forward + unpatchify outputs (Gate 1c).

    Creates a PT Head with fixed random weights, runs forward on random
    seeded inputs, then unpatchifies the video output. Saves weights,
    inputs, intermediates, and unpatchified results for MLX parity comparison.
    No checkpoint needed — uses random weights for component-level shape/API
    validation.

    Naming follows the established convention:
      head/weights/norm_weight          — (none, elementwise_affine=False)
      head/weights/head_weight          — [out_dim, dim]
      head/weights/head_bias            — [out_dim]
      head/weights/modulation           — [1, 2, dim]
      head/input/x                      — [B, L, dim] hidden states
      head/input/e                      — [B, L, dim] time embedding (bf16)
      head/output/projected             — [B, L, out_prod] after Head.forward
      head/output/unpatchified_0        — [C_out, F*pt, H*ph, W*pw] per-sample
      head/meta/out_dim                 — out_dim
      head/meta/patch_size              — patch_size tuple encoded as [pt,ph,pw]
    """
    import torch  # noqa: F811
    from ovi.modules.model import Head as PTHead

    rng = np.random.RandomState(seed)
    _torch_seed(seed)
    device = _torch_device()

    dim = VIDEO_DIM          # 3072
    out_dim = VIDEO_OUT_DIM  # 48
    patch_size = VIDEO_PATCH_SIZE  # (1, 2, 2)
    out_prod = int(math.prod(patch_size) * out_dim)  # 192

    # Build PT Head with fixed random weights
    head = PTHead(dim, out_dim, patch_size).to(device)
    head.eval()

    # Override weights with numpy-seeded values (deterministic, reproducible)
    # head.norm: WanLayerNorm(dim, eps) — elementwise_affine=False, no params
    # head.head: nn.Linear(dim, out_dim)
    head.head.weight.data = torch.from_numpy(
        rng.randn(out_prod, dim).astype(np.float32)
    ).to(device)
    head.head.bias.data = torch.from_numpy(
        rng.randn(out_prod).astype(np.float32)
    ).to(device)
    # head.modulation: [1, 2, dim]
    head.modulation.data = torch.from_numpy(
        rng.randn(1, 2, dim).astype(np.float32)
    ).to(device)

    # Generate inputs
    B = 2
    # Use a small grid: F=2, H=4, W=4 → 32 seq tokens per sample
    f_vals, h_vals, w_vals = 2, 4, 4
    seq_len_per = f_vals * h_vals * w_vals  # 32
    seq_len = seq_len_per * 2  # sum for padding test
    # Use max seq_len = sum of both so we can test padding behavior
    total_seq_len = seq_len_per * B  # 64
    # Add a few padding tokens to test padding handling
    pad_len = 8
    max_seq_len = total_seq_len + pad_len  # 72

    x_input = torch.from_numpy(
        rng.randn(B, max_seq_len, dim).astype(np.float32)
    ).to(device)
    e_input = torch.from_numpy(
        rng.randn(B, max_seq_len, dim).astype(np.float32)
    ).to(device).bfloat16()

    # grid_sizes for video: [B, 3] — (F, H_patches, W_patches)
    grid_sizes = torch.tensor([
        [f_vals, h_vals, w_vals],
        [f_vals, h_vals, w_vals],
    ], dtype=torch.long, device=device)

    with torch.no_grad():
        projected = head(x_input, e_input)  # [B, L, out_prod]
        # unpatchify: needs list of tensors
        x_list = [projected[i] for i in range(B)]
        unpatchified = _pt_unpatchify(x_list, grid_sizes, out_dim, patch_size)

    results = {
        "seed": np.array(seed, dtype=np.int64),
        # Weights
        "head/weights/head_weight": head.head.weight.data.cpu().numpy().astype(np.float32),
        "head/weights/head_bias": head.head.bias.data.cpu().numpy().astype(np.float32),
        "head/weights/modulation": head.modulation.data.cpu().numpy().astype(np.float32),
        # Inputs
        "head/input/x": x_input.cpu().numpy().astype(np.float32),
        "head/input/e": e_input.float().cpu().numpy(),
        "head/input/grid_sizes": grid_sizes.cpu().numpy(),
        # Outputs
        "head/output/projected": projected.cpu().numpy().astype(np.float32),
    }

    # Save each unpatchified sample
    for i, u in enumerate(unpatchified):
        results[f"head/output/unpatchified_{i}"] = u.cpu().numpy().astype(np.float32)

    # Metadata
    results["head/meta/out_dim"] = np.array(out_dim, dtype=np.int32)
    results["head/meta/dim"] = np.array(dim, dtype=np.int32)
    results["head/meta/out_prod"] = np.array(out_prod, dtype=np.int32)
    results["head/meta/patch_size"] = np.array(patch_size, dtype=np.int32)
    results["head/meta/seq_len_per"] = np.array(seq_len_per, dtype=np.int32)
    results["head/meta/total_seq_len"] = np.array(total_seq_len, dtype=np.int32)
    results["head/meta/pad_len"] = np.array(pad_len, dtype=np.int32)
    results["meta/tier"] = np.array(1, dtype=np.int32)
    results["meta/source"] = np.bytes_("pt_oracle.py / PyTorch Head + unpatchify")

    if out_path:
        np.savez_compressed(out_path, **results)
        _log(f"Saved {len(results)} arrays to {out_path} "
             f"(compressed, {_fmt_size(out_path)})")

    return results


def _pt_unpatchify(x_list, grid_sizes, out_dim, patch_size):
    """Pure-PyTorch unpatchify matching model.py:880-905 exactly."""
    import torch  # noqa: F811
    c = out_dim
    out = []
    for u, v in zip(x_list, grid_sizes.tolist()):
        u = u[:math.prod(v)].view(*v, *patch_size, c)
        u = torch.einsum('fhwpqrc->cfphqwr', u)
        u = u.reshape(c, *[i * j for i, j in zip(v, patch_size)])
        out.append(u)
    return out


# ── Phase 2: Text embedding (T5 encoder + DiT text_embedding) ────────────────

# Known good test prompts for validation (diverse styles, lengths)
_TEST_PROMPTS = [
    "A beautiful sunset over the ocean with waves gently crashing on the shore.",
    "A cat playing with a ball of yarn in a sunlit room.",
    "Rocket launch at Cape Canaveral with massive smoke clouds and flames.",
    "A chef preparing a gourmet meal in a professional kitchen, chopping vegetables with precision.",
    "Underwater footage of a coral reef teeming with colorful fish and sea turtles.",
    "Close-up of rain drops falling on a window pane, city lights blurred in the background.",
    "A majestic eagle soaring through a mountain valley at golden hour.",
]


def dump_text_embedding(
    out_path: str,
    seed: int = 0,
    t5_ckpt: str | None = None,
    tokenizer_path: str | None = None,
    dit_ckpt: str | None = None,
    prompts: list[str] | None = None,
) -> dict[str, np.ndarray]:
    """Phase 2 oracle: precompute umT5-xxl embeddings + DiT text_embedding.

    Loads the umT5-xxl encoder, tokenizes test prompts, pads to text_len=512,
    runs the encoder to produce text context [B, 512, 4096]. If the DiT
    checkpoint (model.safetensors) is available, also runs the DiT
    text_embedding (Linear→GELU(tanh)→Linear) to produce [B, 512, 3072].

    Saves:
      text_embed/token_ids       — [B, 512] int32 token IDs
      text_embed/t5_output       — [B, 512, 4096] T5 encoder output (bf16→fp32)
      text_embed/attention_mask  — [B, 512] bool mask
      text_embed/prompts         — raw prompt strings (np.bytes_ array)
      text_embed/text_embedding  — [B, 512, 3072] after DiT text_embedding (only if dit_ckpt)
      text_embed/meta/*          — shapes, dtypes, config

    Naming: keys use '/' as namespace separator matching the existing convention.
    """
    import torch

    _torch_seed(seed)
    device = "cpu"

    if prompts is None:
        prompts = _TEST_PROMPTS

    # Default paths
    if t5_ckpt is None:
        t5_ckpt = "/workspace/ovi-mlx/ckpts/Wan2.2-TI2V-5B/models_t5_umt5-xxl-enc-bf16.pth"
    if tokenizer_path is None:
        tokenizer_path = "/workspace/ovi-mlx/ckpts/Wan2.2-TI2V-5B/google/umt5-xxl"

    # ── 1. Load T5 encoder ──────────────────────────────────────────────

    # Ensure workspace is on sys.path so we can import ovi.*
    _ws = os.environ.get("HERMES_KANBAN_WORKSPACE", "/workspace/ovi-mlx")
    if _ws not in sys.path:
        sys.path.insert(0, _ws)

    # Monkey-patch torch.cuda for CPU-only import (T5EncoderModel default arg triggers it)
    _real_cuda_device = getattr(torch.cuda, "current_device", None)
    def _cpu_device():
        return 0
    torch.cuda.current_device = _cpu_device

    # Patch init_weights to avoid allocating fp32 random weights before state dict load
    import ovi.modules.t5 as _t5_mod
    _orig_init_weights = _t5_mod.init_weights
    _t5_mod.init_weights = lambda m: None

    from ovi.modules.t5 import T5Encoder

    _t5_mod.init_weights = _orig_init_weights  # restore

    if _real_cuda_device is not None:
        torch.cuda.current_device = _real_cuda_device

    _log("Creating T5Encoder on meta device (no real memory until state dict load)...")
    with torch.device('meta'):
        encoder = T5Encoder(
            vocab=256384,
            dim=4096,
            dim_attn=4096,
            dim_ffn=10240,
            num_heads=64,
            num_layers=24,
            num_buckets=32,
            shared_pos=False,
            dropout=0.1,
        )
    _log(f"Meta model created: {sum(p.numel() for p in encoder.parameters()):,} params")

    # Load weights (this materializes real tensors)
    _log(f"Loading T5 weights from {t5_ckpt} ...")
    state = torch.load(t5_ckpt, map_location="cpu", mmap=True)
    encoder.load_state_dict(state, strict=True, assign=True)
    del state
    encoder = encoder.to(dtype=torch.bfloat16).eval().requires_grad_(False)
    _log("T5 encoder loaded and frozen.")

    # ── 2. Tokenize ──────────────────────────────────────────────────────

    # Load tokenizer from local path
    from transformers import AutoTokenizer
    _log(f"Loading tokenizer from {tokenizer_path} ...")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

    # Tokenize with padding to text_len=512 (matching HuggingfaceTokenizer behavior)
    _log(f"Tokenizing {len(prompts)} prompts ...")
    enc = tokenizer(
        prompts,
        padding="max_length",
        truncation=True,
        max_length=TEXT_LEN,
        return_tensors="pt",
    )
    token_ids = enc["input_ids"].to(device)          # [B, 512]
    attention_mask = enc["attention_mask"].to(device)  # [B, 512]

    B = len(prompts)
    _log(f"Tokenized {B} prompts → {token_ids.shape} (text_len={TEXT_LEN})")

    # ── 3. Run encoder ──────────────────────────────────────────────────
    _log(f"Running T5 encoder on {B} prompts ...")
    with torch.no_grad():
        # encoder expects mask (1=valid, 0=pad)
        t5_output = encoder(token_ids, mask=attention_mask)  # [B, 512, 4096]
    _log(f"T5 output shape: {t5_output.shape}, dtype: {t5_output.dtype}")

    results: dict[str, np.ndarray] = {
        "seed": np.array(seed, dtype=np.int64),
        "text_embed/token_ids": token_ids.cpu().numpy().astype(np.int32),
        "text_embed/attention_mask": attention_mask.cpu().numpy().astype(bool),
        "text_embed/t5_output": t5_output.cpu().float().numpy().astype(np.float32),
        "text_embed/prompts": np.array([p.encode("utf-8") for p in prompts], dtype=object),
        "text_embed/meta/text_len": np.array(TEXT_LEN, dtype=np.int32),
        "text_embed/meta/t5_dim": np.array(4096, dtype=np.int32),
        "text_embed/meta/num_prompts": np.array(B, dtype=np.int32),
        "text_embed/meta/t5_dtype": np.bytes_(str(t5_output.dtype)),
        "meta/tier": np.array(2, dtype=np.int32),
        "meta/source": np.bytes_("pt_oracle.py / umT5-xxl encoder"),
    }

    # ── 4. DiT text_embedding (if available) ────────────────────────────
    if dit_ckpt and os.path.exists(dit_ckpt):
        _log(f"Loading DiT text_embedding weights from {dit_ckpt} ...")
        import safetensors.torch
        dit_state = safetensors.torch.load_file(dit_ckpt, device="cpu")

        # Build a minimal text_embedding module matching ovi/modules/model.py:627-629
        dit_text_embed = torch.nn.Sequential(
            torch.nn.Linear(4096, 3072, bias=True),    # text_embedding.0
            torch.nn.GELU(approximate="tanh"),          # GELU(tanh)
            torch.nn.Linear(3072, 3072, bias=True),     # text_embedding.2
        )

        # Load video_model.text_embedding weights (video and audio share identical text_embedding)
        tex_weights: dict[str, torch.Tensor] = {}
        for layer in (0, 2):
            for ptype in ("weight", "bias"):
                key_dst = f"{layer}.{ptype}"
                if key_dst in tex_weights:
                    continue
                # Try video_model first, fall back to audio_model
                for prefix in ("video_model.", "audio_model."):
                    key_src = f"{prefix}text_embedding.{layer}.{ptype}"
                    if key_src in dit_state:
                        tex_weights[key_dst] = dit_state[key_src]
                        break

        if tex_weights:
            dit_text_embed.load_state_dict(tex_weights, strict=False)
            _log(f"Loaded text_embedding weights: {list(tex_weights.keys())}")
        else:
            _log("WARNING: text_embedding weights not found in DiT checkpoint — "
                 "using random weights (shapes only).")

        dit_text_embed = dit_text_embed.to(device).eval()

        _log("Running DiT text_embedding on T5 output ...")
        with torch.no_grad():
            # text_embedding expects fp32 or bf16
            tex_out = dit_text_embed(t5_output.float())  # [B, 512, 3072]
        _log(f"DiT text_embedding output shape: {tex_out.shape}, dtype: {tex_out.dtype}")

        results["text_embed/text_embedding"] = tex_out.cpu().numpy().astype(np.float32)
        results["text_embed/meta/dit_dim"] = np.array(3072, dtype=np.int32)
        results["text_embed/meta/has_dit_embedding"] = np.array(True, dtype=bool)
    else:
        _log("DiT checkpoint not provided or not found — skipping text_embedding layer. "
             "The t5_output alone is the cached umT5 embedding (dim=4096).")
        results["text_embed/meta/dit_dim"] = np.array(3072, dtype=np.int32)
        results["text_embed/meta/has_dit_embedding"] = np.array(False, dtype=bool)

    # ── 5. Save ─────────────────────────────────────────────────────────
    if out_path:
        np.savez_compressed(out_path, **results)
        _log(f"Saved {len(results)} arrays to {out_path} "
             f"(compressed, {_fmt_size(out_path)})")

    return results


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
    p_self = sub.add_parser("self_attn", help="Dump one self-attention block (full block, Gate 1b)")
    _add_common(p_self)
    p_self.add_argument("--ckpt-path", help="Path to model.safetensors")

    # Phase 1: self-attn-only block (Gate 1b — SELF-ATTN ONLY intermediate)
    p_sa_only = sub.add_parser("self_attn_only", help="Dump one block's self-attn-only intermediate (Gate 1b)")
    _add_common(p_sa_only)
    p_sa_only.add_argument("--ckpt-path", help="Path to model.safetensors")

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

    # Phase 1: self-attn-only tower, cross-attn stubbed (Gate 1c)
    p_tower_sa = sub.add_parser("tower_self_attn_only",
                                help="Dump 30-layer tower self-attn-only, cross-attn stubbed (Gate 1c)")
    _add_common(p_tower_sa)
    p_tower_sa.add_argument("--ckpt-path", help="Path to model.safetensors")
    p_tower_sa.add_argument("--num-layers", type=int, default=VIDEO_NUM_LAYERS,
                            help="Number of layers to dump")

    # Tier 3: end-to-end
    p_e2e = sub.add_parser("e2e", help="End-to-end 720x720_5s clip (Tier 3)")
    _add_common(p_e2e)
    p_e2e.add_argument("--ckpt-path", help="Path to model.safetensors")

    # Phase 2: text embedding
    p_text = sub.add_parser("text_embedding", help="Precompute umT5 embeddings + DiT text_embedding (Phase 2)")
    _add_common(p_text)
    p_text.add_argument("--t5-ckpt", help="Path to models_t5_umt5-xxl-enc-bf16.pth")
    p_text.add_argument("--tokenizer-path", help="Path to umT5 tokenizer directory")
    p_text.add_argument("--dit-ckpt", help="Path to model.safetensors (for DiT text_embedding layer)")
    p_text.add_argument("--prompt", action="append", dest="prompts",
                        help="Prompt to encode (repeatable; defaults to built-in test prompts)")

    # Phase 4: audio decode
    p_audio = sub.add_parser("audio_decode", help="Audio latent → mel → waveform (Gate 4)")
    _add_common(p_audio)
    p_audio.add_argument("--vae-ckpt", help="Path to MMAudio VAE checkpoint (v1-16.pth)")
    p_audio.add_argument("--bigvgan-ckpt", help="Path to BigVGAN checkpoint (best_netG.pt)")
    p_audio.add_argument("--latent-path", help="Path to audio latent .npz (if absent, random)")
    p_audio.add_argument("--latent-len", type=int, default=157,
                         help="Length of random latent (default: 157)")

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
        elif args.command == "self_attn_only":
            dump_self_attn_only_block(args.out_path, args.seed, args.ckpt_path)
        elif args.command == "fusion":
            dump_fusion_block(args.out_path, args.seed, args.ckpt_path)
        elif args.command == "vae":
            dump_vae_decode(args.out_path, args.seed, args.vae_ckpt)
        elif args.command == "tower":
            dump_tower_hidden_states(args.out_path, args.seed, args.ckpt_path,
                                     args.num_layers, args.num_steps)
        elif args.command == "tower_self_attn_only":
            dump_tower_self_attn_only(args.out_path, args.seed, args.ckpt_path,
                                       args.num_layers)
        elif args.command == "e2e":
            dump_e2e(args.out_path, args.seed, args.ckpt_path)
        elif args.command == "text_embedding":
            dump_text_embedding(
                args.out_path, args.seed,
                t5_ckpt=getattr(args, "t5_ckpt", None),
                tokenizer_path=getattr(args, "tokenizer_path", None),
                dit_ckpt=getattr(args, "dit_ckpt", None),
                prompts=getattr(args, "prompts", None),
            )
        elif args.command == "audio_decode":
            dump_audio_decode(
                args.out_path, args.seed,
                vae_ckpt=getattr(args, "vae_ckpt", None),
                bigvgan_ckpt=getattr(args, "bigvgan_ckpt", None),
                audio_latent_path=getattr(args, "latent_path", None),
                latent_len=getattr(args, "latent_len", 157),
            )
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

            # Phase 1 Gate 1b: self-attn-only block
            try:
                dump_self_attn_only_block(os.path.join(out_dir, "self_attn_only.npz"),
                                         args.seed, args.ckpt_path)
            except (ImportError, FileNotFoundError) as e:
                _log(f"Skipping self_attn_only: {e}")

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

            # Phase 1 Gate 1c: self-attn-only tower
            try:
                dump_tower_self_attn_only(os.path.join(out_dir, "tower_self_attn_only.npz"),
                                         args.seed, args.ckpt_path)
            except (ImportError, FileNotFoundError) as e:
                _log(f"Skipping tower_self_attn_only: {e}")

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