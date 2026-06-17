"""Twin-tower fusion coupling for Ovi (HIGHEST RISK subsystem).

    Source: ovi/modules/fusion.py (FusionModel; L72-130, L161-240)
    Brief:  §2.3 (and brief §0.6, §12: expected failure point)

!!! HIGHEST RISK !!!
The fusion coupling — ordering, the `og_audio` capture, and the rope_apply on
the fusion-k — is correctness-critical. A mismatch produces audio/video desync
that still "looks like a video," so it must be gated hard against the PT oracle
(Gate 3a/3b) before scaling to 30 layers.

Key facts to reproduce exactly (brief §2.3):
  - `inject_cross_attention_kv_projections()` adds to EVERY cross-attn block in
    BOTH towers: `k_fusion` (Linear), `v_fusion` (Linear),
    `pre_attn_norm_fusion` (affine WanLayerNorm), `norm_k_fusion` (WanRMSNorm).
    These weights are DIVIDED BY 10 at init and live in Ovi's fusion checkpoint
    (not in base Wan).
  - `single_fusion_block_forward` per layer:
      1. audio self-attn (modulated)
      2. video self-attn (modulated)
      3. audio cross-attends into video hidden state, then audio FFN
      4. video cross-attends into the PRE-cross-attn audio (`og_audio`), then video FFN
  - `single_fusion_cross_attention_forward`: text cross-attn (q from src, k/v
    from text context) PLUS a second attention where k/v come from the OTHER
    modality via k_fusion/v_fusion, with RoPE applied to both q and the
    fusion-k. The two attention outputs are SUMMED before `o`.

SCAFFOLD ONLY: stubs with docstrings. No module bodies — see brief §2.3.
"""

from __future__ import annotations

import mlx.nn as nn


def single_fusion_cross_attention_forward(block, x, context, grid_sizes,
                                          freqs, other_kv):
    """Fusion cross-attention for one block (text + cross-modality, summed).

    Computes two attentions and sums their outputs before the `o` projection
    (brief §2.3, fusion.py L72-130):
      (a) text cross-attn: q from `x`, k/v from the text `context`.
      (b) cross-modality attn: k/v from the OTHER tower via `k_fusion`/`v_fusion`
          (then `norm_k_fusion`), with RoPE applied to BOTH q and the fusion-k.

    Args:
        block: the WanAttentionBlock holding cross-attn + injected fusion proj.
        x: this tower's hidden state (after pre_attn_norm_fusion).
        context: text context (padded to text_len=512).
        grid_sizes: per-sample grid for RoPE on q and fusion-k.
        freqs: RoPE tables for this modality.
        other_kv: the other modality's hidden state feeding k_fusion/v_fusion.

    Returns:
        Cross-attn output for this block (pre-residual).
    """
    # TODO(brief §2.3): text-attn + fusion-attn, RoPE on q and fusion-k, sum, o-proj.
    raise NotImplementedError("single_fusion_cross_attention_forward: see brief §2.3")


def single_fusion_block_forward(video_block, audio_block,
                                video_x, audio_x,
                                video_e, audio_e,
                                video_kwargs, audio_kwargs,
                                text_context):
    """One coupled fusion layer over both towers (ordering is correctness-critical).

    Reproduces fusion.py L161-240 exactly (brief §2.3):
      1. audio self-attn (modulated)
      2. video self-attn (modulated)
      3. audio cross-attends into the video hidden state, then audio FFN
      4. video cross-attends into the PRE-cross-attn audio (`og_audio`), then video FFN

    The `og_audio` capture (audio state BEFORE step 3 mutates it) MUST feed
    step 4. Returns the updated (video_x, audio_x).
    """
    # TODO(brief §2.3): capture og_audio; run the 4-step coupling in exact order.
    raise NotImplementedError("single_fusion_block_forward: see brief §2.3")


class FusionModel(nn.Module):
    """Twin-tower fusion DiT: two WanModel backbones with per-layer cross-attn.

    Holds a video tower + an audio tower (mlx_ovi.dit.WanModel) and drives the
    coupled block stack via `single_fusion_block_forward`. Injects the fusion
    k/v projections into every cross-attn block of both towers (÷10 init,
    loaded from Ovi's fusion checkpoint). HIGHEST RISK — see brief §2.3.
    """

    def __init__(self, video_model=None, audio_model=None):
        super().__init__()
        # TODO(brief §2.3): hold both towers; call inject_cross_attention_kv_projections.
        raise NotImplementedError("FusionModel.__init__: see brief §2.3")

    def inject_cross_attention_kv_projections(self):
        """Add k_fusion/v_fusion/pre_attn_norm_fusion/norm_k_fusion to every block.

        Weights divided by 10 at init; populated from the fusion checkpoint
        (not present in base Wan). See brief §2.3.
        """
        # TODO(brief §2.3): inject the four projections into both towers' cross-attn.
        raise NotImplementedError(
            "FusionModel.inject_cross_attention_kv_projections: see brief §2.3"
        )

    def __call__(self, video_x, audio_x, t, text_context,
                 video_grid_sizes, audio_grid_sizes,
                 first_frame_is_clean: bool = False):
        # TODO(brief §2.3): embed both towers, run 30 coupled fusion layers, heads.
        raise NotImplementedError("FusionModel.__call__: see brief §2.3")
