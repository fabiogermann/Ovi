#!/usr/bin/env python3
"""PyTorch GOLDEN oracle for Phase 3 (Gates 3a/3b): fusion cross-attn block +
full twin-tower forward.

Card p3-3 (HIGHEST RISK). Produces self-contained reference dumps for the Ovi
fusion coupling so the Mac (MLX) port can confirm numerical parity.

WHY SEEDED-RANDOM WEIGHTS (not the real checkpoint):
  - The Ovi fusion checkpoint (chetwinlow1/Ovi model.safetensors) is 21.7 GB and
    is NOT present in this environment (only the JSON header was inventoried;
    full file never fit — see weights_manifest.json).
  - Gates 3a/3b validate the COUPLING (ordering / og_audio / fusion-k RoPE /
    attn-sum / the baked ÷10 fusion weights), NOT specific pretrained values.
  - So this oracle builds the REAL PyTorch FusionModel with SEEDED-RANDOM weights
    and emits them as a bf16 safetensors SIDECAR next to the npz. The Mac loads
    that exact sidecar into its MLX FusionModel, feeds the stored inputs, and
    diffs against the stored golden outputs. Fully reproducible, checkpoint-free.
  - If the real 21.7 GB checkpoint is ever downloaded, pass --ckpt-path and it is
    loaded instead (strict=False, fusion keys matched by name); the sidecar then
    captures exactly the weights used so the Mac stays in lock-step.

MEMORY: this container has a 4 GB cgroup memory cap. PyTorch's import baseline is
~1.4 GB, so the model is built directly in BF16 (the checkpoint's native dtype)
to halve the footprint, and weights are streamed to a safetensors sidecar rather
than upcast into a giant fp32 numpy blob. Keep --num-layers small for Gate 3b
(default 2) — building >3 coupled layers in bf16 exceeds the 4 GB cap.

The forward paths exercised are the REAL production code:
  - Gate 3a: FusionModel.single_fusion_block_forward(...) on one coupled layer.
  - Gate 3b: the FusionModel.forward(...) sequence — embed both towers, run N
    coupled layers, both output heads → final video + audio latents.

Outputs (per gate): <out>.npz  (I/O + intermediates + invariants, fp32, small)
                    <out>.weights.safetensors  (bf16 weights the Mac loads)

Usage (MUST use the CPU venv — system python3 has no torch):
    /workspace/ovi-mlx/.venv/bin/python tools/pt_fusion_oracle.py block \
        --out-path reference_oracle/oracle_fusion_block.npz --seed 42
    /workspace/ovi-mlx/.venv/bin/python tools/pt_fusion_oracle.py tower \
        --out-path reference_oracle/oracle_twin_tower.npz --seed 42 --num-layers 2
    /workspace/ovi-mlx/.venv/bin/python tools/pt_fusion_oracle.py all \
        --out-dir reference_oracle --seed 42 --num-layers 2

Key naming (1:1 with weights_manifest.json so the Mac maps weights directly):
    block/...   tower/...   block_{i}/...   invariant/...   meta/...
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

# ── canonical Ovi 720x720_5s configs (match weights_manifest.json) ──────────
VIDEO_DIM = 3072
VIDEO_NUM_HEADS = 24
VIDEO_NUM_LAYERS = 30
VIDEO_IN_DIM = 48
VIDEO_OUT_DIM = 48
VIDEO_PATCH_SIZE = (1, 2, 2)
VIDEO_FFN_DIM = 14336

AUDIO_DIM = 3072
AUDIO_NUM_HEADS = 24
AUDIO_NUM_LAYERS = 30
AUDIO_IN_DIM = 20
AUDIO_OUT_DIM = 20
AUDIO_PATCH_SIZE = (1,)
AUDIO_FFN_DIM = 14336
AUDIO_TEMPORAL_ROPE_SCALING = 0.19676

TEXT_DIM = 4096
TEXT_LEN = 512
FREQ_DIM = 256


def _log(msg: str) -> None:
    print(f"[pt_fusion_oracle] {msg}", file=sys.stderr, flush=True)


def _fmt_size(path: str) -> str:
    try:
        n = os.path.getsize(path)
    except OSError:
        return "?"
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


# ── CPU compatibility: flash_attention → SDPA fallback ──────────────────────
_CPU_PATCHED = False


def _ensure_cpu_attention():
    """Redirect Ovi's flash_attention (CUDA-only) to the SDPA fallback on CPU.

    Also stubs torch.cuda.current_device (called at import in ovi.modules.t5).
    Mirrors pt_oracle._ensure_cpu_attention.
    """
    global _CPU_PATCHED
    if _CPU_PATCHED:
        return
    import torch

    ovi_root = os.environ.get("OVI_ROOT", "/workspace/ovi-mlx")
    if ovi_root not in sys.path:
        sys.path.insert(0, ovi_root)

    if torch.cuda.is_available():
        _CPU_PATCHED = True
        return

    _real = getattr(torch.cuda, "current_device", None)
    torch.cuda.current_device = lambda: 0
    import ovi.modules.attention as attn_mod
    import ovi.modules.model as model_mod
    import ovi.modules.fusion as fusion_mod
    if _real is not None:
        torch.cuda.current_device = _real

    def _cpu_flash_attention(*args, **kwargs):
        return attn_mod.attention(*args, **kwargs)

    model_mod.flash_attention = _cpu_flash_attention
    attn_mod.flash_attention = _cpu_flash_attention
    fusion_mod.flash_attention = _cpu_flash_attention
    _CPU_PATCHED = True


def _video_config(num_layers: int) -> dict:
    return {
        "model_type": "ti2v", "patch_size": list(VIDEO_PATCH_SIZE),
        "text_len": TEXT_LEN, "in_dim": VIDEO_IN_DIM, "dim": VIDEO_DIM,
        "ffn_dim": VIDEO_FFN_DIM, "freq_dim": FREQ_DIM, "text_dim": TEXT_DIM,
        "out_dim": VIDEO_OUT_DIM, "num_heads": VIDEO_NUM_HEADS,
        "num_layers": num_layers, "qk_norm": True, "cross_attn_norm": True,
        "eps": 1e-6,
    }


def _audio_config(num_layers: int) -> dict:
    return {
        "model_type": "t2a", "patch_size": list(AUDIO_PATCH_SIZE),
        "text_len": TEXT_LEN, "in_dim": AUDIO_IN_DIM, "dim": AUDIO_DIM,
        "ffn_dim": AUDIO_FFN_DIM, "freq_dim": FREQ_DIM, "text_dim": TEXT_DIM,
        "out_dim": AUDIO_OUT_DIM, "num_heads": AUDIO_NUM_HEADS,
        "num_layers": num_layers, "qk_norm": True, "cross_attn_norm": True,
        "temporal_rope_scaling_factor": AUDIO_TEMPORAL_ROPE_SCALING, "eps": 1e-6,
    }


def _build_fusion(num_layers: int, seed: int, ckpt_path: str | None):
    """Build a real Ovi FusionModel (both towers, `num_layers` blocks) in BF16.

    BF16 build halves the construction footprint under the 4 GB cgroup cap and
    matches the checkpoint's native dtype. The FusionModel constructor calls
    init_weights() which applies the ÷10 fusion-Linear division. With a real
    --ckpt-path the weights are loaded (strict=False) over the random init.
    Returns (model.eval(), weight_source_str).
    """
    import torch
    from ovi.modules.fusion import FusionModel

    torch.set_default_dtype(torch.bfloat16)
    try:
        torch.manual_seed(seed)
        with torch.no_grad():
            fusion = FusionModel(
                video_config=_video_config(num_layers),
                audio_config=_audio_config(num_layers),
            )
    finally:
        torch.set_default_dtype(torch.float32)

    if ckpt_path and os.path.exists(ckpt_path):
        import safetensors.torch
        state = safetensors.torch.load_file(ckpt_path, device="cpu")
        missing, unexpected = fusion.load_state_dict(state, strict=False)
        _log(f"Loaded real ckpt {ckpt_path}: "
             f"{len(missing)} missing, {len(unexpected)} unexpected keys")
        weight_source = f"real_ckpt:{os.path.basename(ckpt_path)}"
    else:
        _log(f"No checkpoint — SEEDED-RANDOM weights (seed={seed}); "
             "÷10 fusion division applied by init_weights().")
        weight_source = f"seeded_random:seed={seed}"

    fusion.use_sp = False
    for blk in list(fusion.video_model.blocks) + list(fusion.audio_model.blocks):
        blk.self_attn.use_sp = False
        blk.cross_attn.use_sp = False

    fusion.eval()
    return fusion, weight_source


def _save_weights_sidecar(fusion, npz_path: str) -> str:
    """Stream the FusionModel state_dict to a bf16 safetensors sidecar.

    The Mac loads this directly into its MLX FusionModel (1:1 key naming per
    weights_manifest.json). Returns the sidecar path.
    """
    import safetensors.torch
    sidecar = npz_path.replace(".npz", "") + ".weights.safetensors"
    sd = {k: v.to("cpu") for k, v in fusion.state_dict().items()}
    safetensors.torch.save_file(sd, sidecar)
    _log(f"Saved {len(sd)} weight tensors → {sidecar} ({_fmt_size(sidecar)})")
    return sidecar


def _mk_inputs(seed, f, h, w, audio_len):
    """Random latents (bf16) + cached text contexts (bf16) for both towers."""
    import torch
    torch.manual_seed(seed + 1)
    vid_raw = torch.randn(VIDEO_IN_DIM, f, h * 2, w * 2).bfloat16()
    audio_raw = torch.randn(audio_len, AUDIO_IN_DIM).bfloat16()
    t = torch.tensor([500], dtype=torch.long)               # timestep 500/1000
    vid_text = torch.randn(TEXT_LEN, TEXT_DIM).bfloat16()    # cached umT5 ctx
    audio_text = torch.randn(TEXT_LEN, TEXT_DIM).bfloat16()
    return dict(vid_raw=vid_raw, audio_raw=audio_raw, t=t,
                vid_text=vid_text, audio_text=audio_text,
                vid_seq_len=f * h * w, audio_seq_len=audio_len, f=f, h=h, w=w)


def _np(x):
    """Detach → cpu → fp32 → numpy (bf16 has no numpy dtype; upcast for diff)."""
    return x.detach().cpu().float().numpy()


def _np_latent(x):
    if isinstance(x, (list, tuple)):
        return np.stack([_np(u) for u in x])
    return _np(x)


# ════════════════════════════════════════════════════════════════════════════
#  Gate 3a — one coupled fusion block
# ════════════════════════════════════════════════════════════════════════════

def dump_fusion_block(out_path: str, seed: int = 42,
                      ckpt_path: str | None = None,
                      f: int = 3, h: int = 4, w: int = 4,
                      audio_len: int = 32) -> dict[str, np.ndarray]:
    """Gate 3a: dump one real single_fusion_block_forward over both towers."""
    import torch

    _ensure_cpu_attention()
    fusion, weight_source = _build_fusion(1, seed, ckpt_path)
    inp = _mk_inputs(seed, f, h, w, audio_len)

    with torch.no_grad():
        vid, vid_e, vk = fusion.video_model.prepare_transformer_block_kwargs(
            x=[inp["vid_raw"]], t=inp["t"], context=[inp["vid_text"]],
            seq_len=inp["vid_seq_len"])
        audio, audio_e, ak = fusion.audio_model.prepare_transformer_block_kwargs(
            x=[inp["audio_raw"]], t=inp["t"], context=[inp["audio_text"]],
            seq_len=inp["audio_seq_len"])
        merged = fusion.merge_kwargs(vk, ak)

        vid_in = vid.clone()
        audio_in = audio.clone()

        vid_out, audio_out = fusion.single_fusion_block_forward(
            vid_block=fusion.video_model.blocks[0],
            audio_block=fusion.audio_model.blocks[0],
            vid=vid, audio=audio, **merged)

        og_changed = not torch.equal(audio_in, audio_out)
        vid_changed = not torch.equal(vid_in, vid_out)
        finite = bool(torch.isfinite(vid_out).all() and torch.isfinite(audio_out).all())

    sidecar = _save_weights_sidecar(fusion, out_path)

    results = {
        "seed": np.array(seed, dtype=np.int64),
        "block/video_input": _np(vid_in),
        "block/audio_input": _np(audio_in),
        "block/video_output": _np(vid_out),
        "block/audio_output": _np(audio_out),
        "block/vid_e0": _np(merged["vid_e"]),
        "block/audio_e0": _np(merged["audio_e"]),
        "block/vid_context": _np(merged["vid_context"]),
        "block/audio_context": _np(merged["audio_context"]),
        "block/vid_grid_sizes": merged["vid_grid_sizes"].cpu().numpy(),
        "block/audio_grid_sizes": merged["audio_grid_sizes"].cpu().numpy(),
        "block/vid_seq_lens": merged["vid_seq_lens"].cpu().numpy(),
        "block/audio_seq_lens": merged["audio_seq_lens"].cpu().numpy(),
        "block/vid_raw_latent": _np(inp["vid_raw"]),
        "block/audio_raw_latent": _np(inp["audio_raw"]),
        "block/vid_text": _np(inp["vid_text"]),
        "block/audio_text": _np(inp["audio_text"]),
        "block/timestep": inp["t"].cpu().numpy(),
        "invariant/og_audio_changed": np.array(og_changed, dtype=np.bool_),
        "invariant/video_changed": np.array(vid_changed, dtype=np.bool_),
        "invariant/all_finite": np.array(finite, dtype=np.bool_),
        "meta/gate": np.bytes_("3a"),
        "meta/weight_source": np.bytes_(weight_source),
        "meta/weights_sidecar": np.bytes_(os.path.basename(sidecar)),
        "meta/num_layers": np.array(1, dtype=np.int32),
        "meta/grid_fhw": np.array([f, h, w], dtype=np.int32),
        "meta/audio_len": np.array(audio_len, dtype=np.int32),
        "meta/source": np.bytes_("pt_fusion_oracle.py / single_fusion_block_forward (Gate 3a)"),
    }

    if not (og_changed and finite):
        raise AssertionError(
            f"INVARIANT VIOLATION (Gate 3a): og_audio_changed={og_changed}, "
            f"all_finite={finite}. Reference is broken — do NOT ship.")

    if out_path:
        np.savez_compressed(out_path, **results)
        _log(f"Gate 3a: {len(results)} arrays → {out_path} ({_fmt_size(out_path)}); "
             f"og_audio_changed={og_changed}, finite={finite}, src={weight_source}")
    return results


# ════════════════════════════════════════════════════════════════════════════
#  Gate 3b — full twin-tower forward
# ════════════════════════════════════════════════════════════════════════════

def dump_twin_tower(out_path: str, seed: int = 42,
                    ckpt_path: str | None = None,
                    num_layers: int = 2,
                    f: int = 3, h: int = 4, w: int = 4,
                    audio_len: int = 32) -> dict[str, np.ndarray]:
    """Gate 3b: dump the full FusionModel.forward sequence over `num_layers`
    coupled layers — both final latents + per-layer hidden states.

    Replays FusionModel.forward step-by-step (embed → N×single_fusion_block_forward
    → both heads) so per-layer states are snapshotted. Reduced grid + few layers
    per plan §9 ("cached text, random latents, few steps"); the Mac uses the SAME
    config + sidecar weights → exact parity.
    """
    import torch

    _ensure_cpu_attention()
    fusion, weight_source = _build_fusion(num_layers, seed, ckpt_path)
    inp = _mk_inputs(seed, f, h, w, audio_len)

    results: dict[str, np.ndarray] = {}

    with torch.no_grad():
        vid, vid_e, vk = fusion.video_model.prepare_transformer_block_kwargs(
            x=[inp["vid_raw"]], t=inp["t"], context=[inp["vid_text"]],
            seq_len=inp["vid_seq_len"])
        audio, audio_e, ak = fusion.audio_model.prepare_transformer_block_kwargs(
            x=[inp["audio_raw"]], t=inp["t"], context=[inp["audio_text"]],
            seq_len=inp["audio_seq_len"])
        merged = fusion.merge_kwargs(vk, ak)

        results["tower/video_embed_input"] = _np(vid)
        results["tower/audio_embed_input"] = _np(audio)

        for i in range(fusion.num_blocks):
            vid, audio = fusion.single_fusion_block_forward(
                vid_block=fusion.video_model.blocks[i],
                audio_block=fusion.audio_model.blocks[i],
                vid=vid, audio=audio, **merged)
            results[f"tower/block_{i}/video_hidden"] = _np(vid)
            results[f"tower/block_{i}/audio_hidden"] = _np(audio)

        vid_final = fusion.video_model.post_transformer_block_out(
            vid, vk["grid_sizes"], vid_e)
        audio_final = fusion.audio_model.post_transformer_block_out(
            audio, ak["grid_sizes"], audio_e)

        finite = bool(
            np.isfinite(_np_latent(vid_final)).all()
            and np.isfinite(_np_latent(audio_final)).all())

    sidecar = _save_weights_sidecar(fusion, out_path)

    results.update({
        "seed": np.array(seed, dtype=np.int64),
        "tower/video_latent_final": _np_latent(vid_final),
        "tower/audio_latent_final": _np_latent(audio_final),
        "tower/vid_raw_latent": _np(inp["vid_raw"]),
        "tower/audio_raw_latent": _np(inp["audio_raw"]),
        "tower/vid_text": _np(inp["vid_text"]),
        "tower/audio_text": _np(inp["audio_text"]),
        "tower/timestep": inp["t"].cpu().numpy(),
        "tower/vid_grid_sizes": vk["grid_sizes"].cpu().numpy(),
        "tower/audio_grid_sizes": ak["grid_sizes"].cpu().numpy(),
        "invariant/all_finite": np.array(finite, dtype=np.bool_),
        "meta/gate": np.bytes_("3b"),
        "meta/weight_source": np.bytes_(weight_source),
        "meta/weights_sidecar": np.bytes_(os.path.basename(sidecar)),
        "meta/num_layers": np.array(num_layers, dtype=np.int32),
        "meta/grid_fhw": np.array([f, h, w], dtype=np.int32),
        "meta/audio_len": np.array(audio_len, dtype=np.int32),
        "meta/source": np.bytes_("pt_fusion_oracle.py / FusionModel.forward (Gate 3b)"),
    })

    if not finite:
        raise AssertionError(
            "INVARIANT VIOLATION (Gate 3b): non-finite latents — do NOT ship.")

    if out_path:
        np.savez_compressed(out_path, **results)
        _log(f"Gate 3b: {len(results)} arrays → {out_path} ({_fmt_size(out_path)}); "
             f"{num_layers} layers, finite={finite}, src={weight_source}")
    return results


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command")

    def _common(sp):
        sp.add_argument("--out-path", required=True)
        sp.add_argument("--seed", type=int, default=42)
        sp.add_argument("--ckpt-path", default=None,
                        help="Optional real Ovi model.safetensors (else seeded-random)")
        sp.add_argument("--grid", default="3,4,4", help="Video grid f,h,w post-patchify")
        sp.add_argument("--audio-len", type=int, default=32)

    pb = sub.add_parser("block", help="Gate 3a — one fusion block")
    _common(pb)

    pt = sub.add_parser("tower", help="Gate 3b — full twin-tower forward")
    _common(pt)
    pt.add_argument("--num-layers", type=int, default=2)

    pa = sub.add_parser("all", help="Both gates into --out-dir")
    pa.add_argument("--out-dir", required=True)
    pa.add_argument("--seed", type=int, default=42)
    pa.add_argument("--ckpt-path", default=None)
    pa.add_argument("--grid", default="3,4,4")
    pa.add_argument("--audio-len", type=int, default=32)
    pa.add_argument("--num-layers", type=int, default=2)

    args = p.parse_args(argv)
    if args.command is None:
        p.print_help()
        return 1

    def _grid(s):
        parts = tuple(int(x) for x in s.split(","))
        assert len(parts) == 3, "grid must be f,h,w"
        return parts

    try:
        if args.command == "block":
            f, h, w = _grid(args.grid)
            os.makedirs(os.path.dirname(args.out_path) or ".", exist_ok=True)
            dump_fusion_block(args.out_path, args.seed, args.ckpt_path, f, h, w, args.audio_len)
        elif args.command == "tower":
            f, h, w = _grid(args.grid)
            os.makedirs(os.path.dirname(args.out_path) or ".", exist_ok=True)
            dump_twin_tower(args.out_path, args.seed, args.ckpt_path,
                            args.num_layers, f, h, w, args.audio_len)
        elif args.command == "all":
            f, h, w = _grid(args.grid)
            os.makedirs(args.out_dir, exist_ok=True)
            dump_fusion_block(os.path.join(args.out_dir, "oracle_fusion_block.npz"),
                              args.seed, args.ckpt_path, f, h, w, args.audio_len)
            dump_twin_tower(os.path.join(args.out_dir, "oracle_twin_tower.npz"),
                            args.seed, args.ckpt_path, args.num_layers, f, h, w, args.audio_len)
            _log(f"All Phase-3 dumps complete → {args.out_dir}/")
        return 0
    except Exception as e:  # noqa: BLE001
        _log(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
