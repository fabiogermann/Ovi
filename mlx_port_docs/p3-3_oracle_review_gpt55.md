# p3-3 independent fusion oracle review (GPT-5.5)

Verdict: APPROVED — no blocking findings.

I reviewed `tools/pt_fusion_oracle.py`, `mlx_port_docs/p3-3_fusion_invariants_checklist.md`, `reference_oracle/README_p3-3_fusion.md`, `ovi/modules/fusion.py`, and `mlx_ovi/fusion.py`. The oracle is suitable as the Phase 3 Gate 3a/3b PyTorch reference: it builds the real PyTorch `FusionModel`, drives the real `single_fusion_block_forward` path, captures the needed block/tower tensors, ships the exact bf16 sidecar weights, and is seeded/reproducible.

## Scope and commands run

Repository: `/workspace/ovi-mlx` on branch `master`.

Commands/evidence:

```text
/workspace/ovi-mlx/.venv/bin/python tools/verify_fusion_dumps.py
/workspace/ovi-mlx/.venv/bin/python tools/verify_fusion_weights.py
```

Both passed. Key outputs:

```text
[OK] og_audio_changed, finite, shapes consistent
[OK] 2 layers, per-layer states distinct, finite, latents present
video_latent_final shape: (1, 48, 3, 8, 8)
audio_latent_final shape: (1, 32, 20)
video k: std(reg)=0.01804 std(fusion)=0.00180 ratio=10.00
audio k: std(reg)=0.01804 std(fusion)=0.01804 ratio=1.00
norm_k_fusion present: True shape (3072,)
pre_attn_norm_fusion present: True
```

I also regenerated Gate 3a into `/tmp/pt_fusion_oracle_review_run64` with the same seed and compared it to the checked-in reference. The fresh `.npz` was byte-identical to the checked-in reference and all arrays matched exactly:

```text
keys_equal True nkeys 28 28
maxdiff 0.0 worst None
sha256(reference_oracle/oracle_fusion_block.npz) = c15315ced9666f2680bd9c35834600abf29fe627a8ba5b0f9ba9eebf23630929
sha256(fresh/oracle_fusion_block.npz)              = c15315ced9666f2680bd9c35834600abf29fe627a8ba5b0f9ba9eebf23630929
```

I attempted a full Gate 3b regeneration with `--num-layers 2`, but this run was killed by the environment (`exit_code=-9`) after model construction, consistent with the memory-risk note in the oracle. I therefore treated Gate 3b with static review plus the existing dump/weight verifiers. To validate that the oracle's step-by-step Gate 3b replay is equivalent to the actual `FusionModel.forward` structure, I ran a reduced-dimension local equivalence test using the real PyTorch classes; direct `fusion(...)` and replayed `prepare -> single_fusion_block_forward loop -> post` produced exact output equality:

```text
video max abs diff 0.0
audio max abs diff 0.0
```

Temporary regeneration artifacts were removed after review.

## 1. Authoritativeness

Approved.

`tools/pt_fusion_oracle.py` does not implement an independent fusion math clone. It imports and instantiates the production PyTorch class:

- `_build_fusion()` imports `FusionModel` from `ovi.modules.fusion` and constructs it with the canonical video/audio configs.
- Gate 3a calls the production `fusion.single_fusion_block_forward(...)` with `fusion.video_model.blocks[0]` and `fusion.audio_model.blocks[0]`.
- Gate 3b uses the production `prepare_transformer_block_kwargs`, `merge_kwargs`, `single_fusion_block_forward`, and `post_transformer_block_out` methods. This is a step-by-step replay of `FusionModel.forward` so per-layer hidden states can be dumped; the reduced direct-vs-replay test above confirmed this replay is equivalent for the normal non-`slg_layer` path.
- CPU attention patching replaces only the CUDA-only `flash_attention` binding with the repository's own SDPA fallback (`ovi.modules.attention.attention`); it does not reimplement fusion ordering or projection logic.

The only caveat is wording: `meta/source` says `FusionModel.forward (Gate 3b)`, while the code replays that forward sequence rather than calling `fusion.forward()` directly. This is acceptable for the oracle because the replay uses the real production methods and is necessary to expose per-layer states; not a blocker.

## 2. Coverage of Gate 3a and Gate 3b dumps

Approved.

Gate 3a (`oracle_fusion_block.npz`) contains the required cross-attention block coverage:

- embedded block inputs and outputs: `block/video_input`, `block/audio_input`, `block/video_output`, `block/audio_output`
- raw latent/text inputs needed to reconstruct the run: `block/vid_raw_latent`, `block/audio_raw_latent`, `block/vid_text`, `block/audio_text`, `block/timestep`
- context and modulation inputs: `block/vid_context`, `block/audio_context`, `block/vid_e0`, `block/audio_e0`
- shape/length metadata: `block/vid_grid_sizes`, `block/audio_grid_sizes`, `block/vid_seq_lens`, `block/audio_seq_lens`, `meta/grid_fhw`, `meta/audio_len`
- safety/sentinel invariants: `invariant/og_audio_changed`, `invariant/video_changed`, `invariant/all_finite`
- exact bf16 sidecar weights: `oracle_fusion_block.weights.safetensors` with 101 tensors, including 14 fusion tensors for one video block and one audio block.

Gate 3b (`oracle_twin_tower.npz`) contains full twin-tower coverage for the reduced 2-layer config:

- embedded inputs: `tower/video_embed_input`, `tower/audio_embed_input`
- per-layer hidden states: `tower/block_0/{video,audio}_hidden`, `tower/block_1/{video,audio}_hidden`
- final latents for both modalities: `tower/video_latent_final` with shape `(1, 48, 3, 8, 8)` and `tower/audio_latent_final` with shape `(1, 32, 20)`
- raw latent/text inputs, timestep, grid metadata, finite invariant, and exact sidecar weights.

The arrays are sufficient for Mac-side Gate 3a/3b parity. Per-layer hidden states are especially important because they localize ordering/coupling bugs to a specific layer.

## 3. Seven-section invariants checklist review

Approved.

I checked the checklist against the current PyTorch source.

### Section 1 — four-step block ordering

Correct. `ovi/modules/fusion.py` lines 161–240 execute:

1. audio modulation + self-attention first (`audio_e` modulation and audio self-attn around lines 179–191),
2. video modulation + self-attention second (around lines 193–204),
3. audio cross-attention into post-self-attn `vid`, then audio FFN (around lines 208–221),
4. video cross-attention into `og_audio`, then video FFN (around lines 225–238),
5. return order `(vid, audio)` at line 240.

The MLX implementation follows the same ordering.

### Section 2 — `og_audio` capture timing

Correct and high-priority. PyTorch captures `og_audio = audio` at line 206 after both self-attention steps and before audio cross-attention mutates `audio`. Video cross-attention then uses `og_audio` at line 231, not the post-cross-attention `audio`. The PyTorch assertion at line 223 enforces that audio changed after cross-attention, and the checked reference has `invariant/og_audio_changed == True`.

### Section 3 — fusion cross-attention internals

Correct. The checklist matches `single_fusion_cross_attention_forward`:

- text attention is computed first from `cross_attn.qkv_fn(src_seq, context)` and `flash_attention(q, k, v, k_lens=context_lens)` (lines 84–103);
- target modality is normalized once with `pre_attn_norm_fusion(target_seq)` (line 111);
- `k_target` is `k_fusion -> norm_k_fusion -> view` (line 112);
- `v_target` is `v_fusion -> view` with no `norm_k_fusion` (line 113);
- fusion attention is added to text attention before flattening and the single output projection (lines 121–129).

### Section 4 — fusion-k RoPE

Correct. PyTorch applies RoPE to `q` with the source tower's grid/frequencies and to `k_target` with the target tower's grid/frequencies at lines 118–119. It does not apply RoPE to text `k/v` or to `v_target`. The MLX port mirrors this by rotating `q.astype(mx.float32)` and `k_target.astype(mx.float32)` before fusion attention.

### Section 5 — AdaLN modulation order

Correct. The checklist accurately distinguishes the 6-channel block modulation `e0` from the singleton head modulation `e`:

- block modulation calls `block.modulation(e0).chunk(6, dim=2)` inside the block (audio around line 183, video around line 196);
- self-attention uses `norm1(x).bfloat16() * (1 + e[1]) + e[0]`, gated by `e[2]`;
- FFN uses `norm2(x).bfloat16() * (1 + e[4]) + e[3]`, gated by `e[5]`;
- `ModulationAdd` is an add (`learned_param.bfloat16() + e.bfloat16()`) in `ovi/modules/model.py` lines 368–374.

### Section 6 — divide-by-10 fusion init asymmetry

Correct and important. PyTorch `FusionModel.init_weights()` initializes both towers, then iterates only `self.video_model.named_modules()` and divides matching fusion `nn.Linear` weights by 10 at lines 316–319. The audio tower fusion linears are not divided. The checked sidecar confirms the expected ratio:

```text
video regular/fusion k std ratio = 10.00
audio regular/fusion k std ratio = 1.00
```

The checklist and README correctly instruct the Mac to load sidecar/checkpoint weights verbatim and not apply another divide-by-10 during loading.

### Section 7 — embedding / I-O path

Correct. Both towers use their own `prepare_transformer_block_kwargs`; kwargs are prefix-merged through `merge_kwargs`; the block receives 6-channel `e0`, while `post_transformer_block_out` receives the singleton `e`. The final reference shapes match the described outputs:

- video final latent: `(1, 48, 3, 8, 8)`
- audio final latent: `(1, 32, 20)`

The oracle disables sequence parallelism, and the reviewed config/path is non-i2v, so dropping sequence-parallel and image-context branches from this gate is appropriate.

## 4. Determinism and reproducibility

Approved.

Evidence:

- Model weights are seeded with `torch.manual_seed(seed)` in `_build_fusion()`.
- Inputs/text contexts are seeded separately with `torch.manual_seed(seed + 1)` in `_mk_inputs()`.
- Sidecar weights are saved from the exact `FusionModel.state_dict()` used for the dump.
- Gate 3a regeneration with seed 42 produced an identical `.npz` SHA-256 to the checked-in reference.
- All checked invariants are finite and stable.

The current environment killed the full Gate 3b regeneration attempt (`exit_code=-9`) because it is memory-heavy, but the existing checked-in Gate 3b dump passed the verifier and the code path was statically reviewed.

## Non-blocking notes

1. `dump_twin_tower()` advertises Gate 3b as `FusionModel.forward` in metadata, but actually replays the forward sequence step-by-step to collect hidden states. This is acceptable and was equivalence-tested on a reduced config, but future maintainers should keep that replay synchronized with `FusionModel.forward` if the production forward grows new behavior.
2. Some MLX line-number references in prose are approximate after comments/docstrings shifted. The PyTorch line references that matter for the checklist are correct in the reviewed files.
3. If `--ckpt-path` is supplied but points to a missing file, the generator falls back to seeded-random weights. This is safe for the current no-checkpoint gate, but a future real-checkpoint regeneration should ensure the path exists before running.

## Final decision

APPROVED. The oracle and checklist are authoritative enough for Mac-side Gate 3a/3b MLX fusion validation. No changes required before using the generated references.
