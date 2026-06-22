#!/usr/bin/env python3
"""Gate 4 — Audio decode candidate runner (TOD VAE + BigVGAN).

Loads weights from:
  ckpts/mlx/audio_vae.mlx.safetensors  → VAE_16k model
  ckpts/mlx/bigvgan.mlx.safetensors    → BigVGAN model

Uses the oracle latent input:
  data/oracle_audio_decode_real.npz    (audio_decode/latent_input)

Produces the candidate NPZ:
  data/candidate_audio_decode.npz      (audio_decode/mel, audio_decode/waveform)

Weight-norm merging (BigVGAN):
  PT weights are stored with weight_v + weight_g (PyTorch weight_norm format).
  Merged: weight = weight_v / ||weight_v||_{O-axis} * weight_g
  Then permuted to MLX Conv1d (O,K,I) / ConvTranspose1d (out,K,in) layout.

Audio VAE key mapping (safetensors → model):
  decoder.mid.block_N    → decoder.mid_block_N
  decoder.mid.attn_1     → decoder.mid_attn_1
  decoder.up.N           → decoder.up_layers.(2-N)  (reversed order)
  .block.M               → .blocks.M
  nin_shortcut           → shortcut
  All .weight (O,I,K)    → .conv.weight (O,K,I)  [transpose axes 1,2]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import mlx.core as mx

from mlx_ovi.vae_decode import VAE_16k, wrapped_decode
from mlx_ovi.bigvgan import BigVGAN

# ── Paths ─────────────────────────────────────────────────────────────────────

ORACLE_PATH = PROJECT_ROOT / "data" / "oracle_audio_decode_real.npz"
AUDIO_VAE_WEIGHTS = PROJECT_ROOT / "ckpts" / "mlx" / "audio_vae.mlx.safetensors"
BIGVGAN_WEIGHTS   = PROJECT_ROOT / "ckpts" / "mlx" / "bigvgan.mlx.safetensors"
CANDIDATE_PATH    = PROJECT_ROOT / "data" / "candidate_audio_decode.npz"


# ═══════════════════════════════════════════════════════════════════════════════
# Weight loading helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _wv_wg_to_weight(wv: np.ndarray, wg: np.ndarray) -> np.ndarray:
    """Merge PyTorch weight_norm tensors.

    weight = weight_v / ||weight_v||_per_output_channel * weight_g
    Norm is taken along all dims except dim 0 (output channels).
    """
    wv = wv.astype(np.float32)
    wg = wg.astype(np.float32)
    axes = tuple(range(1, wv.ndim))
    norm = np.sqrt(np.sum(wv ** 2, axis=axes, keepdims=True))
    return wv / (norm + 1e-12) * wg


def _mp_normalize_weight(w: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Apply EDM2 magnitude-preserving weight normalization.

    Exactly matches ovi/modules/mmaudio/ext/autoencoder/edm2_utils.py:
        w = normalize(w)      # divides by (eps + alpha * per_channel_norm)
        w = w / sqrt(fan_in)  # divide by sqrt of elements per output filter

    where alpha = sqrt(norm.numel() / w.numel()) = sqrt(O / (O*I*K)) = 1/sqrt(I*K).

    The audio VAE checkpoint (v1-16.pth) stores raw (un-normalized) weights.
    remove_weight_norm() in PT applies this before inference.  We replicate it
    so loaded weights match what PT uses at inference.
    """
    w64 = w.astype(np.float64)
    dims = tuple(range(1, w64.ndim))
    # Per-output-channel L2 norm → shape (O, 1, ..., 1)
    norm = np.sqrt(np.sum(w64 ** 2, axis=dims, keepdims=True))
    # alpha = sqrt(norm.numel() / w.numel()) = sqrt(O / (O*I*K)) = 1/sqrt(I*K)
    norm_numel = w.shape[0]   # O
    w_numel = np.prod(w.shape)  # O * I * K
    alpha = np.sqrt(norm_numel / w_numel)
    # denominator = eps + alpha * norm  (matches torch.add(eps, norm, alpha=alpha))
    denom = eps + alpha * norm
    w_normalized = w64 / denom
    # remove_weight_norm also divides by sqrt(fan_in = product of non-output dims)
    fan_in = float(np.prod(w.shape[1:])) if w.ndim > 1 else 1.0
    w_normalized = w_normalized / np.sqrt(fan_in)
    return w_normalized.astype(np.float32)


def _permute_conv1d(w: np.ndarray) -> np.ndarray:
    """PT Conv1d (O, I, K) → MLX (O, K, I)."""
    return np.transpose(w, (0, 2, 1))


def _permute_conv_transpose1d(w: np.ndarray) -> np.ndarray:
    """PT ConvTranspose1d (in_ch, out_ch, K) → MLX (out_ch, K, in_ch)."""
    return np.transpose(w, (1, 2, 0))


def load_audio_vae_weights(vae: object) -> None:
    """Load audio_vae.mlx.safetensors into a VAE_16k model.

    Key mapping (safetensors → model parameter tree):
      decoder.conv_in.weight          → decoder.conv_in.conv.weight
      decoder.conv_out.weight         → decoder.conv_out.conv.weight  (+ gain)
      decoder.mid.block_{1,2}.convN   → decoder.mid_block_{1,2}.convN.conv.weight
      decoder.mid.attn_1.*            → decoder.mid_attn_1.*
      decoder.up.N.block.M.conv{1,2}  → decoder.up_layers.(2-N).blocks.M.conv{1,2}.conv.weight
      decoder.up.N.block.M.nin_shortcut→ decoder.up_layers.(2-N).blocks.M.shortcut.conv.weight
      decoder.up.1.upsample.conv      → decoder.up_layers.1.upsample.conv.conv.weight
      decoder.learnable_gain          → decoder.learnable_gain  (scalar)
    All .weight arrays are: EDM2-normalized then transposed (O,I,K)→(O,K,I).
    """
    w_raw = mx.load(str(AUDIO_VAE_WEIGHTS))
    # Convert to numpy for easier manipulation
    w: dict[str, np.ndarray] = {k: np.array(v.astype(mx.float32)) for k, v in w_raw.items()}

    def _t(arr: np.ndarray) -> mx.array:
        """EDM2-normalize conv weight, permute (O,I,K)→(O,K,I), return mx.array."""
        return mx.array(_permute_conv1d(_mp_normalize_weight(arr)))

    dec = vae.decoder

    # ── per-channel mel normalization constants ──────────────────────────────
    # Loaded from checkpoint (stored as (1, 80, 1)); overrides hardcoded constants.
    if "data_mean" in w:
        vae.data_mean = mx.array(w["data_mean"])   # (1, 80, 1)
        vae.data_std  = mx.array(w["data_std"])    # (1, 80, 1)

    # ── conv_in / conv_out ───────────────────────────────────────────────────
    dec.conv_in.conv.weight = _t(w["decoder.conv_in.weight"])
    dec.conv_out.conv.weight = _t(w["decoder.conv_out.weight"])
    dec.learnable_gain = mx.array(float(w["decoder.learnable_gain"].item()))

    # ── mid blocks ──────────────────────────────────────────────────────────
    for blk_id in (1, 2):
        blk = getattr(dec, f"mid_block_{blk_id}")
        blk.conv1.conv.weight = _t(w[f"decoder.mid.block_{blk_id}.conv1.weight"])
        blk.conv2.conv.weight = _t(w[f"decoder.mid.block_{blk_id}.conv2.weight"])

    # ── mid attention ────────────────────────────────────────────────────────
    dec.mid_attn_1.qkv.conv.weight     = _t(w["decoder.mid.attn_1.qkv.weight"])
    dec.mid_attn_1.proj_out.conv.weight = _t(w["decoder.mid.attn_1.proj_out.weight"])

    # ── up_layers (note: up.N in PT is reversed → up_layers.(2-N) in MLX) ──
    num_up = 3  # 0, 1, 2 in safetensors = up_layers 2, 1, 0
    for pt_up_idx in range(num_up):
        mlx_up_idx = (num_up - 1) - pt_up_idx  # reverse
        up_layer = dec.up_layers[mlx_up_idx]

        # residual blocks in this up-stage (up_layer is a dict)
        for blk_idx in range(3):
            blk = up_layer["blocks"][blk_idx]
            base = f"decoder.up.{pt_up_idx}.block.{blk_idx}"

            blk.conv1.conv.weight = _t(w[f"{base}.conv1.weight"])
            blk.conv2.conv.weight = _t(w[f"{base}.conv2.weight"])

            # nin_shortcut (only present when channel dims differ)
            sc_key = f"{base}.nin_shortcut.weight"
            if sc_key in w and hasattr(blk, "shortcut"):
                blk.shortcut.conv.weight = _t(w[sc_key])

        # upsample (only in up.1 → up_layers.1 after reversal)
        up_key = f"decoder.up.{pt_up_idx}.upsample.conv.weight"
        upsample = up_layer.get("upsample")
        if up_key in w and upsample is not None:
            upsample.conv.conv.weight = _t(w[up_key])


def load_bigvgan_weights(model: object) -> None:
    """Load bigvgan.mlx.safetensors into a BigVGAN model.

    Handles weight_norm merging (weight_v + weight_g → weight).
    All Conv1d weights are permuted (O,I,K)→(O,K,I).
    ConvTranspose1d weights are permuted (in_ch,out_ch,K)→(out_ch,K,in_ch).
    """
    w_raw = mx.load(str(BIGVGAN_WEIGHTS))
    w: dict[str, np.ndarray] = {k: np.array(v.astype(mx.float32)) for k, v in w_raw.items()}

    def _merge_conv1d(base_key: str) -> mx.array:
        wv = w[f"{base_key}.weight_v"]
        wg = w[f"{base_key}.weight_g"]
        merged = _wv_wg_to_weight(wv, wg)      # (O, I, K) PT format
        return mx.array(_permute_conv1d(merged))  # → (O, K, I) MLX

    def _merge_conv_transpose1d(base_key: str) -> mx.array:
        wv = w[f"{base_key}.weight_v"]
        wg = w[f"{base_key}.weight_g"]
        merged = _wv_wg_to_weight(wv, wg)            # (in_ch, out_ch, K) PT
        return mx.array(_permute_conv_transpose1d(merged))  # → (out_ch, K, in_ch)

    def _arr(key: str) -> mx.array:
        return mx.array(w[key])

    # ── conv_pre ─────────────────────────────────────────────────────────────
    model.conv_pre.weight = _merge_conv1d("conv_pre")
    model.conv_pre.bias   = _arr("conv_pre.bias")

    # ── ups (ConvTranspose1d, stored under ups.N.0.*) ────────────────────────
    for i in range(model.num_upsamples):
        base = f"ups.{i}.0"
        model.ups[i].weight = _merge_conv_transpose1d(base)
        model.ups[i].bias   = _arr(f"{base}.bias")

    # ── resblocks ─────────────────────────────────────────────────────────────
    for rb_i, rb in enumerate(model.resblocks):
        for convs_name in ("convs1", "convs2"):
            convs = getattr(rb, convs_name)
            for c_i, conv_same in enumerate(convs):
                base = f"resblocks.{rb_i}.{convs_name}.{c_i}"
                conv_same.conv.weight = _merge_conv1d(base)
                conv_same.conv.bias   = _arr(f"{base}.bias")

        # activations (SnakeBeta alpha/beta + anti-alias filters)
        for act_i, act_block in enumerate(rb.activations):
            base = f"resblocks.{rb_i}.activations.{act_i}"
            act_block.act.alpha = _arr(f"{base}.act.alpha")
            act_block.act.beta  = _arr(f"{base}.act.beta")
            act_block.upsample.filter         = _arr(f"{base}.upsample.filter")
            act_block.downsample.lowpass.filter = _arr(f"{base}.downsample.lowpass.filter")

    # ── activation_post ───────────────────────────────────────────────────────
    model.activation_post.act.alpha = _arr("activation_post.act.alpha")
    model.activation_post.act.beta  = _arr("activation_post.act.beta")
    model.activation_post.upsample.filter         = _arr("activation_post.upsample.filter")
    model.activation_post.downsample.lowpass.filter = _arr("activation_post.downsample.lowpass.filter")

    # ── conv_post ─────────────────────────────────────────────────────────────
    model.conv_post.weight = _merge_conv1d("conv_post")
    model.conv_post.bias   = _arr("conv_post.bias")


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def run():
    print("Gate 4 — Audio decode candidate (TOD VAE + BigVGAN)")
    print(f"  Oracle:       {ORACLE_PATH}")
    print(f"  Audio VAE wt: {AUDIO_VAE_WEIGHTS}")
    print(f"  BigVGAN wt:   {BIGVGAN_WEIGHTS}")
    print(f"  Candidate:    {CANDIDATE_PATH}")

    # 1. Load oracle inputs
    print("\nLoading oracle …")
    oracle = np.load(str(ORACLE_PATH), allow_pickle=True)
    latent_np = oracle["audio_decode/latent_input"]  # (1, 20, L_latent) fp32
    print(f"  latent_input: {latent_np.shape}  dtype={latent_np.dtype}")
    print(f"  has_real_weights: {oracle['audio_decode/meta/has_real_weights']}")

    # 2. Build models
    print("\nBuilding models …")
    vae = VAE_16k()
    bigvgan = BigVGAN()
    print("  VAE_16k and BigVGAN instantiated")

    # 3. Load weights
    print("Loading VAE weights …")
    load_audio_vae_weights(vae)
    print("  Audio VAE weights loaded")

    print("Loading BigVGAN weights …")
    load_bigvgan_weights(bigvgan)
    print("  BigVGAN weights loaded")

    # 4. Forward pass
    print("\nRunning forward pass …")
    latent_mx = mx.array(latent_np)  # (1, 20, L)

    # VAE decode: latent → mel
    mel = vae.decode(latent_mx, unnormalize=True)
    mx.eval(mel)
    mel_np = np.array(mel).astype(np.float32)
    print(f"  mel: {mel_np.shape}  dtype={mel_np.dtype}")

    # BigVGAN: mel → waveform
    waveform = bigvgan(mel)
    mx.eval(waveform)
    waveform_np = np.array(waveform).astype(np.float32)
    print(f"  waveform: {waveform_np.shape}  dtype={waveform_np.dtype}")

    # 5. Save candidate
    print(f"\nSaving candidate to {CANDIDATE_PATH} …")
    np.savez(
        str(CANDIDATE_PATH),
        **{
            "audio_decode/mel":      mel_np,
            "audio_decode/waveform": waveform_np,
        },
    )
    size_kb = CANDIDATE_PATH.stat().st_size / 1024
    print(f"  Written: {size_kb:.1f} KB")

    # 6. Quick self-check
    oracle_mel = oracle["audio_decode/mel"]
    oracle_wav = oracle["audio_decode/waveform"]
    diff_mel = np.abs(mel_np - oracle_mel.astype(np.float32))
    diff_wav = np.abs(waveform_np - oracle_wav.astype(np.float32))
    cos_mel = float(
        np.dot(mel_np.ravel().astype(np.float64), oracle_mel.ravel().astype(np.float64))
        / (np.linalg.norm(mel_np.ravel()) * np.linalg.norm(oracle_mel.ravel()) + 1e-12)
    )
    cos_wav = float(
        np.dot(waveform_np.ravel().astype(np.float64), oracle_wav.ravel().astype(np.float64))
        / (np.linalg.norm(waveform_np.ravel()) * np.linalg.norm(oracle_wav.ravel()) + 1e-12)
    )
    print(f"\n  Self-check vs oracle:")
    print(f"    mel   max_abs_err = {diff_mel.max():.4e}  cosine = {cos_mel:.6f}")
    print(f"    wave  max_abs_err = {diff_wav.max():.4e}  cosine = {cos_wav:.6f}")
    print("\nDone.")


if __name__ == "__main__":
    run()
