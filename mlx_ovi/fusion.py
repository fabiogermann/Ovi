"""Twin-tower fusion coupling for Ovi (HIGHEST RISK subsystem).

    Source: ovi/modules/fusion.py (FusionModel; L10-323)
    Brief:  §2.3 (and brief §0.6, §12: expected failure point)

!!! HIGHEST RISK !!!
The fusion coupling — ordering, the `og_audio` capture, and the rope_apply on
the fusion-k — is correctness-critical. A mismatch produces audio/video desync
that still "looks like a video," so it must be gated hard against the PT oracle
(Gate 3a/3b) before scaling to 30 layers.

Key facts reproduced exactly from PT reference (brief §2.3):
  - `inject_cross_attention_kv_projections()` adds to EVERY cross-attn block in
    BOTH towers: `k_fusion` (Linear), `v_fusion` (Linear),
    pre_attn_norm_fusion (affine WanLayerNorm), norm_k_fusion (WanRMSNorm
    if qk_norm else Identity). At init in PT the fusion Linear weights are
    DIVIDED BY 10 *for the VIDEO tower only* (FusionModel.init_weights iterates
    self.video_model.named_modules() exclusively; the audio tower's k_fusion/
    v_fusion are NOT divided). This only shapes random init — the trained
    checkpoint stores final values, so the load path passes weights through
    UNMODIFIED. DO NOT divide again at load (see weights_manifest.json L53 and
    mlx_port_docs/p3-3_fusion_invariants_checklist.md §6).
  - `single_fusion_block_forward` per layer:
      1. audio self-attn (modulated)
      2. video self-attn (modulated)
      3. audio cross-attends into video hidden state, then audio FFN
      4. video cross-attends into the PRE-cross-attn audio (`og_audio`), then video FFN
  - `single_fusion_cross_attention_forward`: text cross-attn (q from src, k/v
    from text context) PLUS a second attention where k/v come from the OTHER
    modality via k_fusion/v_fusion, with RoPE applied to BOTH q and the
    fusion-k. The two attention outputs are SUMMED before `o`.

Weight naming convention (1:1 mapping from PT → MLX, weights_manifest.json):
    <tower>_model.blocks.N.cross_attn.k_fusion.weight      [dim, dim]
    <tower>_model.blocks.N.cross_attn.k_fusion.bias        [dim]
    <tower>_model.blocks.N.cross_attn.v_fusion.weight      [dim, dim]
    <tower>_model.blocks.N.cross_attn.v_fusion.bias        [dim]
    <tower>_model.blocks.N.cross_attn.pre_attn_norm_fusion.weight  [dim]
    <tower>_model.blocks.N.cross_attn.pre_attn_norm_fusion.bias    [dim]
    <tower>_model.blocks.N.cross_attn.norm_k_fusion.weight        [dim]

    where <tower> ∈ {video_model, audio_model}, N ∈ [0, 29].
    Total: 7 fusion tensors × 30 blocks × 2 towers = 420 fusion keys.

÷10 init: VIDEO-TOWER-ONLY, init-time only (weights_manifest.json §fusion_injection).
    The PT FusionModel.init_weights() calls mod.weight.div_(10.0) on the fusion
    nn.Linear layers of self.video_model ONLY — the audio tower's fusion Linears
    are left unscaled. This shapes random initialization only; the trained
    checkpoint stores final values. Our converter passes them through (identity
    mapping; no scaling). The MLX load path must NOT apply ÷10 (to either tower).
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from .dit import WanLayerNorm, WanRMSNorm, gelu_tanh
from .rope import mlx_rope_apply
from .attention import sdpa_attention


# ════════════════════════════════════════════════════════════════════════════
#  Fusion cross-attention (text + cross-modality, summed before o-proj)
# ════════════════════════════════════════════════════════════════════════════

def single_fusion_cross_attention_forward(
    cross_attn_block,
    src_seq: mx.array,
    src_grid_sizes: mx.array,
    src_freqs: tuple[mx.array, mx.array],
    target_seq: mx.array,
    target_seq_lens: mx.array,
    target_grid_sizes: mx.array,
    target_freqs: tuple[mx.array, mx.array],
    context: mx.array,
    context_lens: mx.array | None,
) -> mx.array:
    """Fusion cross-attention: text cross-attn + cross-modality attn, summed.

    Reproduces fusion.py L72-130 exactly.

    (a) Text cross-attn: q from `src_seq` (already norm3'd by caller),
        k/v from text `context`.  Uses the cross_attn's own q/k/v projections.
    (b) Cross-modality attn: k/v from the OTHER tower's hidden state via
        k_fusion → norm_k_fusion and v_fusion.  RoPE is applied to q and
        the fusion-k in fp32.

    The two attention outputs are summed, then flattened and projected
    through `cross_attn_block.o`.

    Args:
        cross_attn_block: WanT2VCrossAttention with injected fusion projections.
        src_seq:      this tower's hidden state, already norm3'd, [B, L, dim].
        src_grid_sizes: [B, 3] video or [B, 1] audio.
        src_freqs:    (cos, sin) RoPE tables for this tower.
        target_seq:   the OTHER tower's hidden state (NOT normed yet).
        target_seq_lens: [B] int — actual seq lengths of the target tower.
        target_grid_sizes: [B, 3] or [B, 1] for the target tower.
        target_freqs: (cos, sin) RoPE tables for the target tower.
        context:      text conditioning, [B, text_len, dim].
        context_lens: [B] int or None — text context lengths.

    Returns:
        Cross-attention output, shape [B, L, dim].
    """
    b = src_seq.shape[0]
    n = cross_attn_block.num_heads
    d = cross_attn_block.head_dim

    # ── (a) Text cross-attention ──
    # q from src (already norm3'd), k/v from text context
    q, k, v = cross_attn_block._qkv_fn(src_seq, context)
    x_text = sdpa_attention(q, k, v, k_lens=context_lens)

    # ── (b) Cross-modality (fusion) attention ──
    # Normalize target, then project through k_fusion / v_fusion
    target_normed = cross_attn_block.pre_attn_norm_fusion(target_seq)
    k_target = cross_attn_block.k_fusion(target_normed)       # [B, L_tgt, dim]
    k_target = cross_attn_block.norm_k_fusion(k_target)        # [B, L_tgt, dim]
    k_target = k_target.reshape(b, -1, n, d)                   # [B, L_tgt, n, d]

    v_target = cross_attn_block.v_fusion(target_normed)        # [B, L_tgt, dim]
    v_target = v_target.reshape(b, -1, n, d)                   # [B, L_tgt, n, d]

    # Apply RoPE to q and fusion-k (fp32 for rotation precision)
    q_rope = mlx_rope_apply(q.astype(mx.float32), src_grid_sizes, src_freqs)
    k_target = mlx_rope_apply(k_target.astype(mx.float32), target_grid_sizes,
                              target_freqs)

    # Fusion attention
    x_fusion = sdpa_attention(q_rope, k_target, v_target,
                              k_lens=target_seq_lens)

    # ── Sum both attention outputs ──
    x = x_text + x_fusion

    # ── Flatten heads and output projection ──
    x = x.reshape(b, x.shape[1], -1)  # [B, L, dim]
    x = cross_attn_block.o(x)
    return x


# ════════════════════════════════════════════════════════════════════════════
#  Fusion cross-attention + FFN (wraps the fusion cross-attn for one block)
# ════════════════════════════════════════════════════════════════════════════

def single_fusion_cross_attention_ffn_forward(
    attn_block,
    src_seq: mx.array,
    src_grid_sizes: mx.array,
    src_freqs: tuple[mx.array, mx.array],
    target_seq: mx.array,
    target_seq_lens: mx.array,
    target_grid_sizes: mx.array,
    target_freqs: tuple[mx.array, mx.array],
    context: mx.array,
    context_lens: mx.array | None,
    src_e: list[mx.array],  # 6 per-layer modulation channels [B,L,1,dim]
) -> mx.array:
    """Fusion cross-attention + FFN for one block.

    Reproduces fusion.py L132-159 exactly:
      1. norm3(src) → fusion cross-attn (text + cross-modality) → residual add
      2. norm2 → AdaLN → FFN → residual gate

    Args:
        attn_block: WanAttentionBlock (has cross_attn, ffn, norm2, norm3).
        src_seq:    hidden state [B, L, dim].
        src_grid_sizes, src_freqs: RoPE params for src tower.
        target_seq, target_seq_lens, target_grid_sizes, target_freqs:
            RoPE params for the other tower.
        context, context_lens: text conditioning.
        src_e: list of 6 tensors [B, L, 1, dim] — modulation channels
               (already through ModulationAdd + chunk(6, dim=2)).
               src_e[3], src_e[4], src_e[5] are used for FFN AdaLN.

    Returns:
        Updated hidden state, [B, L, dim].
    """
    # ── Fusion cross-attention ──
    src_seq = src_seq + single_fusion_cross_attention_forward(
        attn_block.cross_attn,
        attn_block.norm3(src_seq),
        src_grid_sizes=src_grid_sizes,
        src_freqs=src_freqs,
        target_seq=target_seq,
        target_seq_lens=target_seq_lens,
        target_grid_sizes=target_grid_sizes,
        target_freqs=target_freqs,
        context=context,
        context_lens=context_lens,
    )

    # ── FFN with AdaLN modulation ──
    # norm2 in bf16, then modulate with e[3] (shift) and e[4] (scale)
    y = attn_block.ffn(
        attn_block.norm2(src_seq).astype(mx.bfloat16)
        * (1.0 + src_e[4].squeeze(2))
        + src_e[3].squeeze(2)
    )
    # Residual gate: src_seq += y * e[5]
    src_seq = src_seq + y * src_e[5].squeeze(2).astype(src_seq.dtype)
    return src_seq


# ════════════════════════════════════════════════════════════════════════════
#  Single fusion block (4-step coupling — ordering is correctness-critical)
# ════════════════════════════════════════════════════════════════════════════

def single_fusion_block_forward(
    vid_block,
    audio_block,
    vid: mx.array,
    audio: mx.array,
    vid_e: mx.array,           # [B, Lv, 6, dim] — 6-channel time modulation
    vid_seq_lens: mx.array,
    vid_grid_sizes: mx.array,
    vid_freqs: tuple[mx.array, mx.array],
    vid_context: mx.array,
    vid_context_lens: mx.array | None,
    audio_e: mx.array,         # [B, La, 6, dim] — 6-channel time modulation
    audio_seq_lens: mx.array,
    audio_grid_sizes: mx.array,
    audio_freqs: tuple[mx.array, mx.array],
    audio_context: mx.array,
    audio_context_lens: mx.array | None,
) -> tuple[mx.array, mx.array]:
    """One coupled fusion layer over both towers.

    Reproduces fusion.py L161-240 exactly. The 4-step ordering is
    correctness-critical (brief §2.3):

      1. Audio self-attn (modulated)
      2. Video self-attn (modulated)
      3. Audio cross-attends into the video hidden state, then audio FFN
      4. Video cross-attends into the PRE-cross-attn audio (`og_audio`),
         then video FFN

    The `og_audio` capture (audio state BEFORE step 3 mutates it) MUST
    feed step 4.  Returns the updated (vid, audio).

    Args:
        vid_block, audio_block: WanAttentionBlock instances.
        vid, audio: hidden states [B, L, dim].
        vid_e, audio_e: 6-channel time modulation [B, L, 6, dim], bf16.
        *_seq_lens: [B] int actual sequence lengths.
        *_grid_sizes: [B, 3] or [B, 1].
        *_freqs: (cos, sin) mx arrays for RoPE.
        *_context: text conditioning [B, text_len, dim].
        *_context_lens: [B] int or None.

    Returns:
        (updated_vid, updated_audio) — both [B, L, dim].
    """
    # ── Step 1: Audio modulation + self-attention ──
    assert len(audio_e.shape) == 4 and audio_e.shape[2] == 6, (
        f"audio_e must be [B, L, 6, dim], got {audio_e.shape}"
    )
    assert audio_e.shape[1] == audio.shape[1], (
        f"audio_e seq dim {audio_e.shape[1]} != audio seq dim {audio.shape[1]}"
    )
    # Modulation + chunk into 6
    audio_e_mod = audio_block.modulation(audio_e)  # [B, L, 6, dim], bf16
    ae = [
        audio_e_mod[:, :, 0:1, :],  # shift for self-attn
        audio_e_mod[:, :, 1:2, :],  # scale for self-attn
        audio_e_mod[:, :, 2:3, :],  # gate for self-attn residual
        audio_e_mod[:, :, 3:4, :],  # shift for FFN
        audio_e_mod[:, :, 4:5, :],  # scale for FFN
        audio_e_mod[:, :, 5:6, :],  # gate for FFN residual
    ]

    # Audio self-attention (same formula as in WanAttentionBlock.__call__)
    audio_y = audio_block.self_attn(
        audio_block.norm1(audio).astype(mx.bfloat16)
        * (1.0 + ae[1].squeeze(2))
        + ae[0].squeeze(2),
        audio_seq_lens, audio_grid_sizes, audio_freqs,
    )
    audio = audio + audio_y * ae[2].squeeze(2).astype(audio.dtype)

    # ── Step 2: Video modulation + self-attention ──
    assert len(vid_e.shape) == 4 and vid_e.shape[2] == 6, (
        f"vid_e must be [B, L, 6, dim], got {vid_e.shape}"
    )
    assert vid_e.shape[1] == vid.shape[1], (
        f"vid_e seq dim {vid_e.shape[1]} != vid seq dim {vid.shape[1]}"
    )
    vid_e_mod = vid_block.modulation(vid_e)  # [B, L, 6, dim], bf16
    ve = [
        vid_e_mod[:, :, 0:1, :],
        vid_e_mod[:, :, 1:2, :],
        vid_e_mod[:, :, 2:3, :],
        vid_e_mod[:, :, 3:4, :],
        vid_e_mod[:, :, 4:5, :],
        vid_e_mod[:, :, 5:6, :],
    ]

    vid_y = vid_block.self_attn(
        vid_block.norm1(vid).astype(mx.bfloat16)
        * (1.0 + ve[1].squeeze(2))
        + ve[0].squeeze(2),
        vid_seq_lens, vid_grid_sizes, vid_freqs,
    )
    vid = vid + vid_y * ve[2].squeeze(2).astype(vid.dtype)

    # ── Capture og_audio BEFORE step 3 mutates it ──
    og_audio = audio

    # ── Step 3: Audio cross-attends into video, then audio FFN ──
    audio = single_fusion_cross_attention_ffn_forward(
        audio_block,
        audio,
        audio_grid_sizes,
        audio_freqs,
        vid,                 # audio cross-attends INTO vid's hidden state
        vid_seq_lens,
        vid_grid_sizes,
        vid_freqs,
        audio_context,
        audio_context_lens,
        ae,                  # audio's 6 modulation channels
    )

    # ── Step 4: Video cross-attends into og_audio, then video FFN ──
    vid = single_fusion_cross_attention_ffn_forward(
        vid_block,
        vid,
        vid_grid_sizes,
        vid_freqs,
        og_audio,            # video cross-attends INTO pre-cross-attn audio
        audio_seq_lens,
        audio_grid_sizes,
        audio_freqs,
        vid_context,
        vid_context_lens,
        ve,                  # video's 6 modulation channels
    )

    return vid, audio


# ════════════════════════════════════════════════════════════════════════════
#  FusionModel — twin-tower DiT with per-layer bidirectional cross-attention
# ════════════════════════════════════════════════════════════════════════════


class FusionModel(nn.Module):
    """Twin-tower fusion DiT: two WanModel backbones with per-layer cross-attn.

    Holds a video tower + an audio tower (mlx_ovi.dit.WanModel) and drives the
    coupled block stack via `single_fusion_block_forward`.  Injects the fusion
    k/v projections into every cross-attn block of both towers at construction
    time.  The ÷10 init is baked into the checkpoint weights; this class does
    NOT re-apply the division.

    HIGHEST RISK — see brief §2.3.

    Weight loading: after construction, call `fusion_model.load_weights(path)`
    with the converted dit safetensors.  The 1:1 key naming means MLX's built-
    in `load_weights` resolves all fusion-injected keys automatically.

    Usage:
        from mlx_ovi.dit import WanModel
        from mlx_ovi.fusion import FusionModel

        video_tower = WanModel(modality="video", in_dim=48, out_dim=48,
                               patch_size=(1, 2, 2))
        audio_tower = WanModel(modality="audio", in_dim=20, out_dim=20,
                               patch_size=(1,))
        model = FusionModel(video_tower, audio_tower)
        model.load_weights("ckpts/ovi_dit_mlx.safetensors")
    """

    def __init__(self, video_model=None, audio_model=None):
        """Initialize the fusion model with two WanModel towers.

        Injects fusion k/v projections into every cross-attn block of
        both towers.  See brief §2.3 and PT fusion.py L10-38.

        Args:
            video_model: WanModel instance for the video tower.
            audio_model: WanModel instance for the audio tower.
                At least one tower must be provided (single-tower inference
                is supported for debugging; in fusion mode both are needed).
        """
        super().__init__()
        self.video_model = video_model
        self.audio_model = audio_model

        if self.video_model is not None and self.audio_model is not None:
            assert len(self.video_model.blocks) == len(self.audio_model.blocks), (
                f"Tower block counts must match: "
                f"video={len(self.video_model.blocks)}, "
                f"audio={len(self.audio_model.blocks)}"
            )
            self.num_blocks = len(self.video_model.blocks)
            self.inject_cross_attention_kv_projections()

    def inject_cross_attention_kv_projections(self):
        """Add k_fusion/v_fusion/pre_attn_norm_fusion/norm_k_fusion to every block.

        Reproduces fusion.py L40-52.  For EVERY cross-attn block in BOTH
        towers, injects:

          - k_fusion:          nn.Linear(dim, dim)   [÷10 init — in checkpoint]
          - v_fusion:          nn.Linear(dim, dim)   [÷10 init — in checkpoint]
          - pre_attn_norm_fusion: WanLayerNorm(dim, elementwise_affine=True)
          - norm_k_fusion:     WanRMSNorm(dim, eps=1e-6)  (always — qk_norm=True)

        The ÷10 init is already baked into the checkpoint weights.  Do NOT
        re-apply division at load time (weights_manifest.json §fusion_injection).
        """
        dim = self.video_model.dim
        for vid_block in self.video_model.blocks:
            vid_block.cross_attn.k_fusion = nn.Linear(dim, dim)
            vid_block.cross_attn.v_fusion = nn.Linear(dim, dim)
            vid_block.cross_attn.pre_attn_norm_fusion = WanLayerNorm(
                dim, eps=1e-6, elementwise_affine=True,
            )
            vid_block.cross_attn.norm_k_fusion = WanRMSNorm(dim, eps=1e-6)

        dim_a = self.audio_model.dim
        for audio_block in self.audio_model.blocks:
            audio_block.cross_attn.k_fusion = nn.Linear(dim_a, dim_a)
            audio_block.cross_attn.v_fusion = nn.Linear(dim_a, dim_a)
            audio_block.cross_attn.pre_attn_norm_fusion = WanLayerNorm(
                dim_a, eps=1e-6, elementwise_affine=True,
            )
            audio_block.cross_attn.norm_k_fusion = WanRMSNorm(dim_a, eps=1e-6)

    def _merge_kwargs(
        self,
        vid_kwargs: dict,
        audio_kwargs: dict,
    ) -> dict:
        """Prefix video/audio kwargs so they survive ** unpacking to
        single_fusion_block_forward without name collisions.

        Reproduces fusion.py L55-70.
        """
        merged = {}
        for key in vid_kwargs:
            merged[f"vid_{key}"] = vid_kwargs[key]
        for key in audio_kwargs:
            merged[f"audio_{key}"] = audio_kwargs[key]
        return merged

    def __call__(
        self,
        video_x: list[mx.array],
        audio_x: list[mx.array],
        t: mx.array,
        vid_context: list[mx.array],
        audio_context: list[mx.array],
        vid_seq_len: int,
        audio_seq_len: int,
        first_frame_is_clean: bool = False,
    ) -> tuple[list[mx.array] | None, list[mx.array] | None]:
        """Full fusion forward: embed both towers, 30 coupled layers, heads.

        Reproduces fusion.py L242-307.

        Args:
            video_x: list of per-sample video inputs [C_in, F, H, W].
            audio_x: list of per-sample audio inputs [L, C_in].
            t: diffusion timesteps [B].
            vid_context: list of per-sample T5 hidden states for video.
            audio_context: list of per-sample T5 hidden states for audio.
            vid_seq_len: max video sequence length (padded).
            audio_seq_len: max audio sequence length (padded).
            first_frame_is_clean: i2v flag (video-only).

        Returns:
            (video_outputs, audio_outputs) — each a list of per-sample
            output tensors, or None if that tower is absent.
        """
        # ── Handle single-tower cases (PT L261-274) ──
        if video_x is None or all(x is None for x in video_x):
            assert self.audio_model is not None
            audio_out = self.audio_model(
                x=audio_x, t=t, context=audio_context,
                seq_len=audio_seq_len, y=None, first_frame_is_clean=False,
            )
            return None, audio_out

        if audio_x is None or all(x is None for x in audio_x):
            assert self.video_model is not None
            video_out = self.video_model(
                x=video_x, t=t, context=vid_context,
                seq_len=vid_seq_len, y=None,
                first_frame_is_clean=first_frame_is_clean,
            )
            return video_out, None

        # ── Prepare transformer block kwargs for both towers ──
        vid, vid_e_singleton, vid_kwargs = (
            self.video_model.prepare_transformer_block_kwargs(
                x=video_x, t=t, context=vid_context, seq_len=vid_seq_len,
                y=None, first_frame_is_clean=first_frame_is_clean,
            )
        )
        audio, audio_e_singleton, audio_kwargs = (
            self.audio_model.prepare_transformer_block_kwargs(
                x=audio_x, t=t, context=audio_context, seq_len=audio_seq_len,
                y=None, first_frame_is_clean=False,
            )
        )

        # Merge kwargs with prefixes for single_fusion_block_forward
        merged = self._merge_kwargs(vid_kwargs, audio_kwargs)

        # ── Run 30 coupled fusion layers ──
        for i in range(self.num_blocks):
            vid_block = self.video_model.blocks[i]
            audio_block = self.audio_model.blocks[i]
            vid, audio = single_fusion_block_forward(
                vid_block=vid_block,
                audio_block=audio_block,
                vid=vid,
                audio=audio,
                **merged,
            )

        # ── Output heads ──
        video_out = self.video_model.post_transformer_block_out(
            vid, vid_kwargs["grid_sizes"], vid_e_singleton,
        )
        audio_out = self.audio_model.post_transformer_block_out(
            audio, audio_kwargs["grid_sizes"], audio_e_singleton,
        )

        return video_out, audio_out
