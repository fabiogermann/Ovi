# p3-2b fusion forward independent review (GPT-5.5)

Verdict: APPROVED.

I reviewed the high-risk fusion coupling in `mlx_ovi/fusion.py` against the PyTorch reference in `ovi/modules/fusion.py` and the implementation brief §2.3. The three reviewed functions match the reference ordering and coupling invariants:

- `single_fusion_cross_attention_forward`
- `single_fusion_cross_attention_ffn_forward`
- `single_fusion_block_forward`

Scope note: this review was performed in the Linux/CPU workspace where `mlx.core` is intentionally unavailable. I therefore combined static source comparison with PyTorch-only numerical/formula checks for the isolable cross-attention computation. I did not modify `mlx_ovi/fusion.py`.

## Commands / checks run

```text
cd /workspace/ovi-mlx && .venv/bin/python -m pytest tests/test_p3_2b_fusion_forward.py -q
........                                                                 [100%]
8 passed in 0.13s
```

```text
cross_attn_equiv_max_abs 0.0
ordering_sentinel_audio_after_self 10.0
ordering_sentinel_vid_after_self 100.0
ordering_expected_video_uses_og_audio 110.0
ordering_wrong_if_video_used_mutated_audio 210.0
```

The first numeric line is a PyTorch-only reimplementation of the reference formula and the MLX-port formula with identical modules/weights and identity RoPE dispatch, confirming the non-RoPE algebra/order is identical for text attention + fusion attention + sum + output projection. The sentinel check demonstrates why using `og_audio` is distinguishable from incorrectly using mutated audio.

```text
mlx_ovi/fusion.py: no executable /10 or div_ scaling found
tools/convert_ovi_to_mlx.py: no executable /10 or div_ scaling found
```

That scan was an AST scan for executable division-by-10 or `div_`-style scaling in the fusion implementation and converter.

## Invariant-by-invariant review

### 1. Four-step block order: audio self-attn → video self-attn → audio cross/FFN → video cross/FFN

Reference:

- `ovi/modules/fusion.py:179-191`: audio modulation then audio self-attention and gated residual.
- `ovi/modules/fusion.py:193-204`: video modulation then video self-attention and gated residual.
- `ovi/modules/fusion.py:206-221`: capture `og_audio`, then audio cross-attention/FFN where target is `vid`.
- `ovi/modules/fusion.py:225-238`: video cross-attention/FFN where target is `og_audio`.

MLX port:

- `mlx_ovi/fusion.py:251-276`: audio modulation then audio self-attention and gated residual.
- `mlx_ovi/fusion.py:278-301`: video modulation then video self-attention and gated residual.
- `mlx_ovi/fusion.py:303-319`: capture `og_audio`, then audio calls `single_fusion_cross_attention_ffn_forward(..., target_seq=vid, target_seq_lens=vid_seq_lens, target_grid_sizes=vid_grid_sizes, target_freqs=vid_freqs, ...)`.
- `mlx_ovi/fusion.py:321-334`: video calls `single_fusion_cross_attention_ffn_forward(..., target_seq=og_audio, target_seq_lens=audio_seq_lens, target_grid_sizes=audio_grid_sizes, target_freqs=audio_freqs, ...)`.

Finding: correct. The MLX function preserves the exact four-step ordering and the modality direction of both cross-attention calls.

### 2. `og_audio` capture timing and use

Reference:

- `ovi/modules/fusion.py:206`: `og_audio = audio` occurs after video self-attention has updated `vid` at `ovi/modules/fusion.py:203-204`.
- `ovi/modules/fusion.py:209-221`: audio cross-attention then mutates `audio`.
- `ovi/modules/fusion.py:226-238`: video cross-attention receives `og_audio` as the target sequence.

MLX port:

- `mlx_ovi/fusion.py:303-304`: `og_audio = audio` occurs after `vid = vid + ...` at `mlx_ovi/fusion.py:301` and before the audio cross-attention call at `mlx_ovi/fusion.py:307-319`.
- `mlx_ovi/fusion.py:327-330`: the video cross-attention call uses `og_audio` with `audio_seq_lens`, `audio_grid_sizes`, and `audio_freqs`.

Finding: correct. The port captures the pre-cross-attention audio state at the correct point and uses it for the video tower. It does not accidentally feed the audio state after audio cross-attention/FFN.

### 3. Cross-attn dual attention: text attention + fusion attention, summed before `o`

Reference:

- `ovi/modules/fusion.py:84-91`: q/k/v are obtained from `qkv_fn(src_seq, context)`; q is from the source sequence, k/v from text context.
- `ovi/modules/fusion.py:103`: text cross-attention computes `x = flash_attention(q, k, v, k_lens=context_lens)`.
- `ovi/modules/fusion.py:111-113`: target modality is normalized by `pre_attn_norm_fusion`, then projected through `k_fusion`/`v_fusion`; `k_fusion` output is passed through `norm_k_fusion` and reshaped to heads.
- `ovi/modules/fusion.py:121-123`: fusion attention output is computed and added into the text attention output.
- `ovi/modules/fusion.py:127-129`: only after the sum does the code flatten and apply output projection `o`.

MLX port:

- `mlx_ovi/fusion.py:102-109`: q/k/v are obtained from `cross_attn_block._qkv_fn(src_seq, context)`, then text cross-attention is computed with `sdpa_attention(q, k, v, k_lens=context_lens)`.
- `mlx_ovi/fusion.py:113-119`: target modality is normalized, projected by `k_fusion`/`v_fusion`, `k_fusion` output is normalized by `norm_k_fusion`, and both k/v are reshaped to `[B, L_tgt, heads, head_dim]`.
- `mlx_ovi/fusion.py:127-131`: fusion attention is computed separately and summed with text attention.
- `mlx_ovi/fusion.py:134-135`: the sum is flattened and passed through `cross_attn_block.o`.

Finding: correct. The port has two attention computations and performs the required sum before the output projection. The PyTorch-only formula check produced `cross_attn_equiv_max_abs 0.0` for this algebra/order, excluding RoPE numerical details which were separately reviewed in p1-1 and are checked here by call-site/source-grid wiring.

### 4. Fusion-k RoPE: q uses source grid/freqs; fusion-k uses target grid/freqs; both fp32

Reference:

- `ovi/modules/fusion.py:118`: `q = rope_apply(q, src_grid_sizes, src_freqs)`.
- `ovi/modules/fusion.py:119`: `k_target = rope_apply(k_target, target_grid_sizes, target_freqs)`.
- `ovi/modules/model.py:37-45`, `ovi/modules/model.py:47-70`, and `ovi/modules/model.py:72-100`: RoPE is computed under autocast disabled, internally using float64/complex arithmetic, then returns bf16.

MLX port:

- `mlx_ovi/fusion.py:121-124`: `q.astype(mx.float32)` is passed to `mlx_rope_apply` with `src_grid_sizes, src_freqs`; `k_target.astype(mx.float32)` is passed to `mlx_rope_apply` with `target_grid_sizes, target_freqs`.
- `mlx_ovi/fusion.py:307-319`: the audio call passes audio grid/freqs as source and video grid/freqs as target, so audio q is audio-RoPE and fusion-k is video-RoPE.
- `mlx_ovi/fusion.py:321-334`: the video call passes video grid/freqs as source and audio grid/freqs as target, so video q is video-RoPE and fusion-k is audio-RoPE.
- `mlx_ovi/rope.py:477-484`: `mlx_rope_apply` dispatches by `grid_sizes.shape[-1]`, so `[B,3]` uses 3D video RoPE and `[B,1]` uses scaled 1D audio RoPE.

Finding: correct. The critical target-frequency wiring is not swapped: q always receives the current/source tower grid/freqs; fusion-k receives the other/target tower grid/freqs. Both are explicitly cast to fp32 before the MLX RoPE call.

### 5. Fusion ÷10 weights: no re-division in the MLX code path

Reference / spec:

- `mlx_port_docs/Ovi_MLX_port_plan.md:60-68`: injected fusion projections are checkpoint weights, and the coupling is highest risk.
- `weights_manifest.json:45-56`: records that fusion injected weights are already divided at initialization and checkpoint load must not divide again.
- `ovi/modules/fusion.py:309-319`: PyTorch initialization contains the original `mod.weight.div_(10.0)` logic for fusion `nn.Linear` modules.

MLX port:

- `mlx_ovi/fusion.py:396-427`: injection creates `nn.Linear`/norm modules only; there is no division/scaling call.
- `mlx_ovi/fusion.py:350-351` and `mlx_ovi/fusion.py:407-408`: comments explicitly state that the divided weights are baked into the checkpoint and must not be divided again.
- `tools/convert_ovi_to_mlx.py:158-161`: the DiT/fusion checkpoint name mapping is 1:1 for the merged fusion checkpoint.
- AST scan result: no executable `/10`, `div_`, `divide`, or `true_divide` scaling was found in `mlx_ovi/fusion.py` or `tools/convert_ovi_to_mlx.py`.

Finding: correct. The reviewed code does not re-divide fusion weights.

### 6. bf16 modulation casts at AdaLN points

Reference:

- `ovi/modules/fusion.py:180-184`: audio modulation path asserts/produces bf16 chunks.
- `ovi/modules/fusion.py:187-191`: audio self-attention AdaLN uses `norm1(audio).bfloat16()` and gated residual under bf16 autocast.
- `ovi/modules/fusion.py:195-204`: video modulation and self-attention follow the same bf16 pattern.
- `ovi/modules/fusion.py:156-158`: cross-attn/FFN wrapper uses `norm2(src_seq).bfloat16()` with `src_e[4]` scale and `src_e[3]` shift, then gated residual under bf16 autocast.

MLX port:

- `mlx_ovi/dit.py:201-228`: `ModulationAdd` returns `self.modulation.astype(mx.bfloat16) + e.astype(mx.bfloat16)`.
- `mlx_ovi/fusion.py:259-267` and `mlx_ovi/fusion.py:285-293`: modulation outputs are split into the six AdaLN channels for audio and video.
- `mlx_ovi/fusion.py:270-276`: audio self-attention AdaLN uses `audio_block.norm1(audio).astype(mx.bfloat16)` and gated residual.
- `mlx_ovi/fusion.py:295-301`: video self-attention AdaLN uses `vid_block.norm1(vid).astype(mx.bfloat16)` and gated residual.
- `mlx_ovi/fusion.py:192-198`: FFN AdaLN uses `attn_block.norm2(src_seq).astype(mx.bfloat16)` with `src_e[4]` scale and `src_e[3]` shift, then gates with `src_e[5]`.

Finding: correct. The AdaLN modulation points are bf16-cast in the same places as the PyTorch reference.

## Non-blocking observations

- The full `FusionModel.__call__` wrapper in `mlx_ovi/fusion.py` intentionally omits sequence parallelism, gradient checkpointing, CUDA/autocast mechanics, and the `slg_layer` skip knob from the PyTorch reference. Those omissions are outside the six invariants reviewed here and are consistent with the single-device MLX port constraints, but `slg_layer` may need a later scheduler/end-to-end integration card if sample-time layer skipping is required.
- The PyTorch reference contains an i2v-specific cross-attention branch (`k_img`/`v_img`) in `ovi/modules/fusion.py:85-107`. The current MLX fusion cross-attention uses the T2V-style `_qkv_fn` path only. This matches the currently targeted Ovi configs noted in the earlier WanAttentionBlock review and the port plan's decision to drop the t2i2v/FLUX first-frame path for this milestone; it is not a p3-2b coupling bug.

## Final verdict

APPROVED: the fusion forward pass preserves the required 4-step ordering, captures and uses `og_audio` at the correct time, implements dual text+fusion attention with the sum before output projection, applies RoPE to q and fusion-k with the correct source/target grid/freqs in fp32, does not re-divide fusion weights, and retains bf16 AdaLN modulation semantics.
