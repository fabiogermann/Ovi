# Phase 3 Fusion Invariants Checklist (Gates 3a / 3b)

**Card:** p3-3 | **Risk:** HIGHEST | **Kind:** oracle
**Source of truth:** `ovi/modules/fusion.py` (`FusionModel`, L1–323) + `ovi/modules/model.py`
**MLX port under test:** `mlx_ovi/fusion.py`
**Reference dumps:** `reference_oracle/oracle_fusion_block.npz` (+`.weights.safetensors`),
`reference_oracle/oracle_twin_tower.npz` (+`.weights.safetensors`)
**Generator:** `tools/pt_fusion_oracle.py` (CPU venv: `/workspace/ovi-mlx/.venv/bin/python`)

> A fusion mismatch does **not** crash — it silently desyncs audio from video and
> still "looks like a video." Every item below must be confirmed by the Mac diff,
> not assumed. The reference was produced by the **real PyTorch `FusionModel`**
> code path (not a re-implementation), so it is authoritative for ordering.

---

## 0. How the Mac consumes these references

The Ovi fusion checkpoint (21.7 GB) is **not** in this environment, so the oracle
uses **seeded-random weights** and ships them as a **bf16 safetensors sidecar**
next to each `.npz`. Parity procedure on the Mac:

1. Build `mlx_ovi.fusion.FusionModel` with the **same reduced config** the oracle
   used (Gate 3a: 1 layer; Gate 3b: `meta/num_layers` layers; grid `meta/grid_fhw`;
   audio length `meta/audio_len`).
2. `load_weights(<the .weights.safetensors sidecar>)` — keys map 1:1
   (`weights_manifest.json`). **Do NOT** rebuild random weights from a seed on the
   Mac (RNG differs) and **do NOT** re-apply any ÷10 — the sidecar already contains
   the exact weights used (incl. the ÷10 asymmetry baked in; see §6).
3. Feed the stored inputs (`block/*` or `tower/*` arrays); diff outputs against the
   stored golden arrays with `tools/parity.py` at the bf16-component tolerance
   (`tools/parity_profiles/bf16_component.json`).

When the real checkpoint is eventually downloaded, regenerate with
`--ckpt-path <model.safetensors>`; the sidecar then captures exactly those weights.

---

## 1. Four-step block ordering (`single_fusion_block_forward`, fusion.py L161–240)

The coupled block MUST execute in this exact order. Reordering silently desyncs.

- [ ] **Step 1 — audio self-attn** (modulated) runs **first**, mutating `audio`.
- [ ] **Step 2 — video self-attn** (modulated) runs **second**, mutating `vid`.
- [ ] **Step 3 — audio cross-attends INTO `vid`** (the post-self-attn video), then
      audio FFN. `audio` is updated.
- [ ] **Step 4 — video cross-attends INTO `og_audio`** (see §2), then video FFN.
      `vid` is updated.
- [ ] Return order is `(vid, audio)`.

MLX port: `mlx_ovi/fusion.py` L251–336 — verified in source to match. The Mac diff
on **per-layer hidden states** (`tower/block_{i}/{video,audio}_hidden`) localizes any
ordering break to a specific layer.

## 2. `og_audio` capture timing — THE critical invariant (fusion.py L206)

- [ ] `og_audio = audio` is captured **AFTER** audio self-attn (Step 1) and
      video self-attn (Step 2), but **BEFORE** Step 3's audio cross-attn mutates
      `audio`. (PT L206 sits between Step 2 and Step 3.)
- [ ] Step 4's video cross-attn uses **`og_audio`** (the pre-cross-attn audio), NOT
      the post-cross-attn `audio` from Step 3.
- [ ] Sentinel: `audio != og_audio` after the block (PT asserts this at L223).
      Confirmed in the reference: `invariant/og_audio_changed == True`.

If the Mac feeds the Step-3-mutated audio into Step 4, video output drifts — this is
the single most likely silent-desync bug.

## 3. Fusion cross-attention internals (`single_fusion_cross_attention_forward`, L72–130)

For each cross-attn call there are **TWO** attentions whose outputs are summed:

- [ ] **(a) Text attention:** `q, k, v = cross_attn.qkv_fn(src_seq, context)`;
      `x_text = attention(q, k, v, k_lens=context_lens)`. `src_seq` is already
      `norm3`'d by the caller (L146 / MLX L179). `q/k/v` use the cross_attn's own
      `q`,`k`,`v` projections with `norm_q`/`norm_k` qk-norm.
- [ ] **(b) Fusion (cross-modality) attention:**
      `target_seq → pre_attn_norm_fusion → k_fusion → norm_k_fusion` gives `k_target`;
      `target_seq → pre_attn_norm_fusion → v_fusion` gives `v_target`.
      **Both k and v use the SAME `pre_attn_norm_fusion(target_seq)` output** (PT L111
      normalizes once, then L112/L113 project k and v from it).
- [ ] **`norm_k_fusion` applies ONLY to k_target, never to v_target.** (PT L112 wraps
      `k_fusion` in `norm_k_fusion`; L113 does not.)
- [ ] **attn-sum order:** `x = x_text + x_fusion` happens **BEFORE** the output
      projection `o` and **before** head-flatten→`o` (PT L103/L121/L123, then L127–129).
      (i2v adds a third `k_img/v_img` term too, but this is a t2v/t2a model → no k_img;
      MLX correctly drops that branch.)
- [ ] Output projection `o` is applied **once**, to the summed result (PT L129).

## 4. Fusion-k RoPE (fusion.py L118–119) — easy to get wrong

- [ ] **RoPE is applied to `q` AND to the fusion-`k_target`** — to nothing else.
      (PT L118: `q = rope_apply(q, src_grid_sizes, src_freqs)`;
      L119: `k_target = rope_apply(k_target, target_grid_sizes, target_freqs)`.)
- [ ] **`q` uses the SRC tower's** `grid_sizes` + `freqs`;
      **`k_target` uses the TARGET (other) tower's** `grid_sizes` + `freqs`.
      Swapping these silently desyncs (audio q rotated with video grid, etc.).
- [ ] The **text-attention `k`/`v` get NO RoPE** (only the fusion-k does).
- [ ] RoPE rotation is done in **fp32** real-valued cos/sin (per p1-2 proof), even
      though the model runs bf16. MLX port: `mlx_rope_apply(... .astype(float32) ...)`.
- [ ] RoPE happens **AFTER** the qkv projection + qk-norm and **AFTER** the
      `k_fusion`/`norm_k_fusion` projection of the target — i.e. on the projected,
      head-shaped tensors, not on the raw hidden states.

## 5. AdaLN modulation order (per modality, fusion.py L179–204, L156–158)

- [ ] `e0` (the 6-channel time modulation, shape `[B, L, 6, dim]`) is passed into the
      block **un-modulated**; the block calls `block.modulation(e0).chunk(6, dim=2)`
      internally (PT L183/L196; MLX L259/L285). `modulation` is `ModulationAdd`:
      `learned_param.bf16() + e0.bf16()` (model.py L368–374) — an **add**, not a mul.
- [ ] Self-attn input: `norm1(x).bf16() * (1 + e[1]) + e[0]`; residual gated by `e[2]`.
      (`e[0]`=shift, `e[1]`=scale, `e[2]`=gate for self-attn.)
- [ ] FFN input: `norm2(x).bf16() * (1 + e[4]) + e[3]`; residual gated by `e[5]`.
      (PT L156–158; MLX L192–198.) The `.squeeze(2)` on each chunk is required
      (chunks are `[B, L, 1, dim]`).
- [ ] All modulation arithmetic is in **bf16** (the PT path wraps these in
      `torch.amp.autocast('cuda', bf16)`; on CPU autocast is a no-op so the oracle
      casts explicitly via `.bfloat16()` inside the real modules). MLX uses
      `.astype(mx.bfloat16)` at the same points.
- [ ] `norm1`/`norm2` are `WanLayerNorm` with `elementwise_affine=False` → **no
      learnable params** (absent from checkpoint). `norm3` has affine params
      (`cross_attn_norm=True`). `pre_attn_norm_fusion` is affine.

## 6. ÷10 fusion-weight init — VIDEO TOWER ONLY (fusion.py L316–319) ⚠️

**This is an asymmetry that is easy to mis-document.**

- [ ] `FusionModel.init_weights()` divides fusion `nn.Linear` weights by 10 **only for
      `self.video_model`** — it iterates `self.video_model.named_modules()` exclusively
      (PT L316). The **audio tower's `k_fusion`/`v_fusion` are NOT divided.**
- [ ] Verified in the reference sidecar: video `k_fusion` weight std is 10× smaller
      than the regular `k` weight (ratio 10.00); audio `k_fusion` std equals the
      regular `k` std (ratio 1.00).
- [ ] **Runtime impact on the real-checkpoint path: NONE.** The ÷10 only shapes the
      *random initialization*; the trained checkpoint stores final values and the
      load path must pass them through **unmodified** (no ÷10 at load — `weights_manifest.json`
      §fusion_injection). The Mac confirms parity by **loading the sidecar weights
      verbatim**, so it inherits whatever asymmetry the reference baked in.
- [ ] **Doc correction:** `mlx_ovi/fusion.py` docstring (L42) previously read "÷10 …
      on all fusion nn.Linear layers" — corrected to note it is **video-tower-only at
      init** and irrelevant once weights are loaded from a checkpoint.

## 7. Embedding / I-O path (`prepare_transformer_block_kwargs`, `post_transformer_block_out`)

- [ ] Both towers run their **own** `prepare_transformer_block_kwargs` (video Conv3d
      patch-embed → flatten `[B,(F·H·W),C]`; audio ChannelLastConv1d+SiLU+ConvMLP,
      no patchify, grid `[B,1]`).
- [ ] kwargs are merged with `vid_`/`audio_` prefixes (`merge_kwargs`, L55–70) so they
      survive `**`-unpacking into `single_fusion_block_forward` without collision.
- [ ] `e0` (6-channel) feeds the blocks; the **pre-projection `e`** singleton feeds
      `post_transformer_block_out` (the head's 2-way AdaLN). Don't confuse the two.
- [ ] Final latents: **video** `post` → `head` → `unpatchify` → list of `[out_dim, F, H, W]`
      (reference: `[1, 48, 3, 8, 8]`); **audio** `post` → `head` → slice to seq len →
      list of `[L, out_dim]` (reference: `[1, 32, 20]`). Both returned **bf16**.
- [ ] Sequence-parallel (`use_sp`) and i2v (`k_img`/`y`/`clip_fea`) branches are
      intentionally dropped (plan §0.4); the oracle disables `use_sp` on all modules.

---

## Tolerances (bf16 component diff)

Use `tools/parity_profiles/bf16_component.json`. Fusion intermediates are bf16-heavy;
expect small max-abs error from the bf16 modulation/attention casts. Per-layer hidden
states (`tower/block_{i}/*`) drifting monotonically with layer index points at an
*ordering* bug; a single intermediate diverging while neighbors match points at a
*projection/norm* bug. The `og_audio_changed`, `video_changed`, `all_finite` boolean
invariants in each `.npz` must all be `True`.

## Quick reference: array keys

**Gate 3a (`oracle_fusion_block.npz`):** `block/{video,audio}_{input,output}`,
`block/{vid,audio}_e0` (`[B,L,6,dim]`), `block/{vid,audio}_context`,
`block/{vid,audio}_grid_sizes`, `block/{vid,audio}_seq_lens`, raw latents/text,
`invariant/{og_audio_changed,video_changed,all_finite}`.

**Gate 3b (`oracle_twin_tower.npz`):** `tower/{video,audio}_embed_input`,
`tower/block_{i}/{video,audio}_hidden` (i in 0..num_layers-1),
`tower/{video,audio}_latent_final`, raw latents/text/grids, `invariant/all_finite`.

Regenerate: `/workspace/ovi-mlx/.venv/bin/python tools/pt_fusion_oracle.py all
--out-dir reference_oracle --seed 42 --num-layers 2`
