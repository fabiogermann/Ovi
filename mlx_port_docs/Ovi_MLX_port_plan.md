# Ovi → Native Apple MLX Port — Implementation Brief

**Status:** Planning complete. This document is the **self-contained spec for the implementation agent.** No MLX code exists yet; this is a ground-up `mlx.core` / `mlx.nn` re-implementation with the PyTorch repo as the authoritative reference and weight source.

**Primary objective:** Produce a native-MLX Ovi pipeline (text→video+audio and image→video+audio) that **runs and is numerically validated on an Apple M1 Pro / 64 GB** at **low resolution (720×720, 5 s)**. Speed is explicitly a non-goal for this milestone; **correctness/parity is the goal.**

---

## 0. Hard rules for the implementation agent

1. **PyTorch is the spec, MLX is the runtime.** Never assume PT code "just runs." Re-implement every module in `mlx.nn`; load converted weights.
2. **Do not transliterate the RoPE.** Ovi's RoPE uses `float64` + complex tensors. MLX has neither natively in that form. Re-derive RoPE in **real-valued fp32 sin/cos** arithmetic that is *mathematically equivalent*. Validate it in isolation before anything else.
3. **Every phase has a numerical acceptance gate against a PyTorch CPU oracle.** Do not advance phases on "it looks plausible." Diff tensors.
4. **Drop these entirely** (not needed on a single Mac): `flash_attn`, all `torch.cuda.*`, NCCL / `distributed_comms/*` / sequence-parallel, `optimum.quanto` fp8/int8, the BigVGAN custom CUDA kernel (already off via `use_cuda_kernel=False`), and the **t2i2v / FLUX.1-Krea** first-frame path.
5. **Define tolerances up front** (see §8). bf16 will not be bit-identical between PT and MLX; chase *tolerance*, not bit-exactness.
6. When in doubt about a tensor shape/layout, **read the PT source listed per-module below** rather than guessing.

---

## 1. Source layout (reference repo at `/workspace/Ovi`)

| File | What it defines | Port relevance |
|---|---|---|
| `inference.py` | CLI entry, NCCL/CUDA init, sampling driver loop | Reference for the generate loop only; rewrite, drop CUDA/NCCL |
| `ovi/ovi_fusion_engine.py` | `OviFusionEngine`: loads models, runs CFG sampling, schedulers, VAE decode | Reference for end-to-end orchestration |
| `ovi/modules/model.py` | `WanModel` DiT, blocks, attention, RoPE, embeddings, (un)patchify | **Core port target** |
| `ovi/modules/fusion.py` | `FusionModel`: twin towers + per-layer bidirectional cross-attn | **Core port target (highest risk)** |
| `ovi/modules/attention.py` | flash / SDPA attention | Replace with `mx.fast.scaled_dot_product_attention` |
| `ovi/modules/vae2_2.py` | Wan 2.2 video VAE (3D causal conv) | Adopt community MLX port (see §3) |
| `ovi/modules/t5.py` | umT5-xxl encoder (relative-position-bias T5) | Port or precompute (see §6) |
| `ovi/modules/mmaudio/**` | mel/STFT → TOD VAE → BigVGAN v2 vocoder | Port the decode path (§7) |
| `ovi/utils/fm_solvers*.py` | UniPC + DPM++ schedulers | Reimplement (§8) |
| `ovi/utils/model_loading_utils.py` | checkpoint loading & model init | Reference for weight names |
| `download_weights.py` | weight repos/paths | Use as-is to fetch PT weights for conversion |

---

## 2. Architecture spec (what the MLX code must reproduce)

### 2.1 Twin-backbone fusion DiT (the model)
Two `WanModel` instances with **identical** hyperparameters (`ovi/configs/model/dit/video.json`, `audio.json`):

```
dim=3072  ffn_dim=14336  num_heads=24  head_dim=128  num_layers=30
freq_dim=256  text_len=512  qk_norm=True  cross_attn_norm=True  eps=1e-6
video: in_dim=out_dim=48, patch_size=(1,2,2), 3D RoPE
audio: in_dim=out_dim=20, patch_size=(1,),  1D RoPE, temporal_rope_scaling_factor=0.19676
```
≈5B params/tower → **~10–11B total**, bf16. Run **twice per step** (CFG: positive + negative), default 50 steps.

### 2.2 Per-tower block (`WanAttentionBlock`, model.py ~L376–471)
Order per layer:
1. `modulation` = `ModulationAdd` → splits timestep embed `e` into 6 chunks (shift/scale/gate ×2). **Forced bf16.**
2. **Self-attn**: `norm1` (WanLayerNorm, forced-bf16) → affine-modulate → QKV (`nn.Linear`) → RMSNorm on q,k (`WanRMSNorm`) → **RoPE on q,k** → SDPA → out proj `o`. Residual gated by `e[2]`.
3. **Cross-attn** (in fusion mode this is the *fusion* cross-attn — see 2.3) → residual.
4. **FFN**: `norm2` → affine-modulate → Linear→GELU(tanh)→Linear. Residual gated by `e[5]`.

Norms: `WanRMSNorm` (computes in bf16, scales by weight), `WanLayerNorm` (LayerNorm computed in bf16, optionally affine).

### 2.3 Fusion coupling (`fusion.py` — HIGHEST RISK)
- `inject_cross_attention_kv_projections()` adds to **every** cross-attn block in both towers: `k_fusion` (Linear), `v_fusion` (Linear), `pre_attn_norm_fusion` (affine WanLayerNorm), `norm_k_fusion` (WanRMSNorm). **These weights are divided by 10 at init** and are stored in Ovi's fusion checkpoint (not in base Wan).
- `single_fusion_block_forward` (fusion.py L161–240) per layer:
  1. audio self-attn (modulated)
  2. video self-attn (modulated)
  3. **audio cross-attends into video** hidden state (`single_fusion_cross_attention_ffn_forward`), then audio FFN
  4. **video cross-attends into the pre-cross-attn audio** (`og_audio`), then video FFN
- `single_fusion_cross_attention_forward` (L72–130): computes text cross-attn (q from src, k/v from text context) **plus** a second attention where k/v come from the *other modality* via `k_fusion`/`v_fusion`, with RoPE applied to both q and the fusion-k. The two attention outputs are summed before `o`.
- **Ordering, the `og_audio` capture, and the rope_apply on fusion-k are correctness-critical.** Mismatch → audio/video desync that still "looks like a video."

### 2.4 RoPE (`model.py` L24–108) — re-derive in real arithmetic
- `rope_params(max_seq_len, dim, theta=10000, freqs_scaling)` builds frequency table; PT uses `torch.polar`/complex. **MLX: build cos/sin tables in fp32.**
- Video uses **3D-split**: `freqs = cat([rope_params(1024, d - 4*(d//6)), rope_params(1024, 2*(d//6)), rope_params(1024, 2*(d//6))], dim=1)` where `d = dim//num_heads = 128`. Then `rope_apply_3d` splits per (F,H,W) grid and rotates.
- Audio uses **scaled 1D**: `rope_params(1024, d - 4*(d//6), freqs_scaling=0.19676)`.
- `grid_sizes` drive the per-sample rotation. Reproduce the exact dim split: with d=128, `d//6=21`, so the three bands are `128-84=44`, `42`, `42` → but **read the code and assert the split sums correctly at runtime.**

### 2.5 Embeddings & I/O (`model.py` `prepare_transformer_block_kwargs`, `post_transformer_block_out`, `unpatchify`)
- Video patch embed: `nn.Conv3d(in=48, out=3072, kernel=stride=(1,2,2))` → flatten to `[B, F*H'*W', C]`.
- Audio patch embed: `Sequential(ChannelLastConv1d(20→3072,k7,p3), SiLU, ConvMLP(3072, 3072*4, k7,p3))`.
- Text embed: `Linear(text_dim→3072) → GELU(tanh) → Linear(3072→3072)` over the umT5 context (padded to text_len=512).
- Time embed: `sinusoidal_embedding_1d(256, t) → Linear→SiLU→Linear` then `time_projection` → 6×dim. **`first_frame_is_clean` (i2v) zeroes timestep on first-frame tokens** — reproduce exactly.
- Head: `WanLayerNorm → modulate(2-way) → Linear(dim → prod(patch)*out_dim)`.
- `unpatchify` (video): `einsum('fhwpqrc->cfphqwr')` reshape — port the einsum precisely.

### 2.6 Video VAE (`vae2_2.py`, `Wan2_2_VAE`)
- `z_dim=48, c_dim=160, dim_mult=[1,2,4,4], temperal_downsample=[False,True,True]`, 16× spatial / 4× temporal.
- **Per-channel latent normalization**: a 48-element `mean` and `scale` (std) vector baked into the class (`mean=[-0.2289, ...]`, see L904+). `encode` subtracts mean / divides scale; `decode` reverses. **These constants must be copied exactly.**
- `wrapped_decode(zs)`: `model.decode(zs, scale).clamp(-1,1)`; `wrapped_encode(video)`: `model.encode(video, scale)`. Output video in `[-1,1]`.
- CausalConv3d uses an asymmetric temporal padding + a streaming `feat_cache` for T>1.

### 2.7 Audio VAE chain (`mmaudio/`)
- Decode path (what generation needs): audio latent `[L, 20]` → `wrapped_decode` (transpose to `[1,20,L]`) → TOD VAE decode → mel → **BigVGAN v2 vocoder** → 16 kHz waveform.
- BigVGAN with `use_cuda_kernel=False` → `TorchActivation1d` (Conv1d + Snake/SnakeBeta activations, upsample/downsample filters). No CUDA. Maps to MLX Conv1d cleanly.
- mel/STFT front-end only needed for the **encode** path (i2v doesn't need audio encode; t2v/i2v generate audio from noise, so only **decode** is on the critical path). STFT for decode is not required — confirm by tracing `vae_model_audio.wrapped_decode` (it goes latent→waveform, no STFT).

### 2.8 Text encoder (`t5.py`, umT5-xxl)
- T5 v1.1 family: `T5LayerNorm` (RMS-style, no bias, no mean-subtract), gated-GELU FF (`T5FeedForward`), **relative position bias** (`T5RelativeEmbedding`) — **NOT RoPE**. Encoder-only is used.
- Tokenizer: `google/umt5-xxl` (SentencePiece). text_len=512.

---

## 3. Prior art to adopt (de-risk)

- **`RockTalk/Wan2.2-VAE-MLX`** (HF, Apache-2.0): native MLX port of the **exact** Wan 2.2 video VAE Ovi uses (z=48, dim_mult [1,2,4,4], 16×/4×, NTHWC layout, streaming cache). Validated 35.6–38 dB PSNR vs PT on M3 Ultra/M4. Companion converter: `github.com/RockTalk/Lance-MLX` `tools/convert_wan22_vae.py`.
  → **Use this for subsystem #1.** Verify it loads Ovi's `Wan2.2_VAE.pth` and that the per-channel mean/scale match (§2.6). The Lance variant may differ slightly in normalization — diff against Ovi's constants.
- **MLX diffusion patterns**: `mlx-examples` (SD/SDXL), `mflux` (FLUX DiT) — reference for DiT blocks, AdaLN modulation, CFG loops, and PT→MLX weight conversion idioms.
- **MLX T5**: `mlx-examples/t5` — adapt for umT5-xxl (add relative-position-bias if the example lacks it).

No prior art for: the **fusion coupling**, the **audio DiT tower**, the **MMAudio VAE+BigVGAN**. Those are net-new.

---

## 4. MLX capability map (verified, MLX ≥ 0.29/0.31)

| Need | MLX primitive |
|---|---|
| 3D conv (video VAE, patch embed) | `mlx.nn.Conv3d`, `ConvTranspose3d` ✅ |
| 1D conv (audio embed, BigVGAN, ConvMLP) | `mlx.nn.Conv1d` ✅ |
| Attention (replaces flash_attn) | `mx.fast.scaled_dot_product_attention` ✅ |
| RoPE | custom real-valued (MLX `nn.RoPE` exists but Ovi needs 3D-split custom) ✅ |
| RMSNorm / LayerNorm / SiLU / GELU(tanh) | `mlx.nn.*` ✅ |
| bf16 | `mx.bfloat16` ✅ |
| FFT (if STFT ever needed) | `mx.fft` ✅ |
| Quantization (optional, NOT for validation) | `mlx.nn` 4/8-bit ✅ |

**The float64/complex RoPE blocker and the flash_attn CUDA blocker both vanish** in an MLX rebuild because we use real-valued RoPE and SDPA.

---

## 5. Weights: repos, paths, conversion

### 5.1 Download (use repo's `download_weights.py`)
```
python3 download_weights.py --models 720x720_5s   # smallest model for validation
```
Fetches into `./ckpts`:
- `Wan2.2-TI2V-5B/Wan2.2_VAE.pth` (video VAE), `models_t5_umt5-xxl-enc-bf16.pth` (T5), `google/umt5-xxl/` (tokenizer)
- `MMAudio/ext_weights/v1-16.pth` (TOD VAE), `MMAudio/ext_weights/best_netG.pt` (BigVGAN)
- `Ovi/model.safetensors` (the fusion DiT — contains both towers + injected fusion projections)

### 5.2 Converter (`tools/convert_ovi_to_mlx.py` — build this)
- Load PT `.safetensors`/`.pth` on CPU (`safetensors.torch.load_file`, `torch.load(map_location="cpu")`).
- **Conv weight layout**: PyTorch `Conv3d` weight is `(O, I, D, H, W)`; MLX expects `(O, D, H, W, I)`. `Conv1d`: PT `(O,I,K)` → MLX `(O,K,I)`. Permute accordingly.
- **Name remap**: PT module paths (`video_model.blocks.0.self_attn.q.weight`, `...cross_attn.k_fusion.weight`, etc.) → MLX module tree. Keep a 1:1 mapping table; assert no leftover/missing keys (`strict`).
- Save MLX `.safetensors` per subsystem (dit, video_vae, audio_vae, t5).
- **Validate the converter** by reloading and diffing a few tensors against the PT originals (shape + values post-permute).

---

## 6. Text-encoder strategy (pragmatic)

**Phase-2 shortcut (recommended for first end-to-end):** precompute umT5-xxl embeddings **in PyTorch on CPU**, cache to disk, and feed them into the MLX DiT. This unblocks the entire DiT/fusion validation without porting T5. The encoder is frozen — there's no quality loss from running it in PT for validation.

**Later (full self-containment):** port umT5-xxl to MLX (adapt `mlx-examples/t5`, add relative-position-bias). Lower priority; not on the validation critical path.

---

## 7. Audio path strategy

- Critical path for generation is **decode only**: audio latent → TOD VAE decode → BigVGAN → waveform. Port that chain.
- **Phase-4 shortcut:** like T5, the audio VAE decode can initially run in **PyTorch on CPU** to validate the DiT's audio *latent* output first (diff latents, not waveforms). Port BigVGAN to MLX afterward.
- BigVGAN: Conv1d stack + Snake/SnakeBeta (`x + sin²(αx)/α`) — implement Snake as an MLX elementwise op; keep `fused=False` semantics (the torch path).

---

## 8. Numerical parity harness (build in Phase 0 — this is the spine)

Three tiers, all diffing MLX vs a **PyTorch CPU oracle** (`tools/pt_oracle.py` that runs PT modules on CPU and dumps intermediates to `.npz`):

- **Tier 1 — component** (seconds, tiny tensors): RoPE freq table, `rope_apply_3d`/`1d`, one self-attn, one fusion cross-attn block, modulation, one VAE decode. Random seeded inputs.
- **Tier 2 — full tower / fusion** (minutes): 30-layer tower with cached text embeds + random latent, few steps. Compare hidden states per block and final latent.
- **Tier 3 — end-to-end** (slow, run rarely): one 720²/5s clip, same seed as a PT-CUDA reference clip (or PT-CPU if no GPU). Compare decoded frames + audio.

**Tolerances (proposal — pin with stakeholders):**
- fp32 path: max-abs-err ≤ 1e-4 per component.
- bf16 path: max-abs-err ≤ ~1e-2 per component; **relative cosine similarity ≥ 0.999** on block outputs.
- End-to-end decoded video: **PSNR ≥ 30 dB** vs PT reference (matches the Wan-VAE-MLX bar); audio: correlation ≥ 0.99 / no audible desync.

A component that fails its gate **blocks the phase.** RoPE and fusion are the expected failure points — budget debugging time there.

---

## 9. Phased plan with acceptance gates

### Phase 0 — Env + parity infra (target: M1 Pro/64GB) — ~1 wk
- MLX env (`pip install mlx numpy einops safetensors`), download `720x720_5s` weights, install PT (CPU) for the oracle.
- Build `pt_oracle.py` (dumps intermediates) + `parity.py` (loads `.npz`, computes tolerances) + `convert_ovi_to_mlx.py` skeleton.
- Bring up `RockTalk/Wan2.2-VAE-MLX`; confirm it loads Ovi's `Wan2.2_VAE.pth` and round-trips a single 720² frame. **Gate:** VAE decode PSNR ≥ 30 dB vs PT on one frame; converter round-trips tensors.

### Phase 1 — Single video DiT tower (no fusion) — ~2–3 wk
- Implement `WanModel` (video): embeddings, RoPE (3D-split, fp32), one `WanAttentionBlock` (self-attn + FFN + modulation, SDPA, RMS/LayerNorm), head, unpatchify.
- **Gate 1a:** RoPE table + `rope_apply_3d` match oracle (fp32 ≤1e-4).
- **Gate 1b:** single block self-attn path matches oracle (bf16 cos-sim ≥0.999).
- **Gate 1c:** full 30-layer tower (self-attn only, cross-attn stubbed) matches oracle latent.

### Phase 2 — Text conditioning via precompute — ~0.5 wk
- Precompute umT5 embeddings in PT; wire into the MLX text_embedding path. **Gate:** text_embedding output matches oracle.

### Phase 3 — Fusion coupling (twin towers) — ~2–3 wk — **critical path**
- Implement audio tower (Conv1d patch embed, 1D scaled RoPE) + the injected fusion projections + `single_fusion_block_forward` exactly (incl. `og_audio` capture, fusion-k RoPE, ÷10 weights from checkpoint).
- **Gate 3a:** fusion cross-attn block matches oracle (bf16).
- **Gate 3b:** full twin-tower forward (cached text, random latents, few steps) — both video and audio latents match oracle within tolerance.

### Phase 4 — Audio decode — ~2–3 wk (overlap)
- Validate audio *latent* first (PT decode). Then port TOD VAE decode + BigVGAN v2 to MLX. **Gate:** waveform correlation ≥0.99 vs PT.

### Phase 5 — Scheduler + end-to-end on M1 Pro — ~1–1.5 wk
- Reimplement **UniPC** (default) + FlowMatch Euler, CFG (pos/neg), **SLG layer-skip** (skip block `i==slg_layer`), timestep `shift`.
- First full **t2v** 720²/5s clip on the M1 Pro. **Gate (Tier 3):** decoded video PSNR ≥30 dB + audio sync vs PT reference, same seed.
- Add **i2v** (needs video VAE *encoder* + first-frame latent injection + `first_frame_is_clean` timestep zeroing).

### Phase 6 — Validation hardening — ~1 wk
- Run the full parity suite at 720²/5s on the M1 Pro. Document wall-clock (expect minutes/clip — acceptable). Optional: 8-bit DiT quantization as a *separate* experiment (validate quant error independently; do NOT use quant during fidelity validation).

**Totals:** ~6–8 wk to first correct low-res output; ~12–18 wk to full validated t2v+i2v parity.

---

## 10. M1 Pro / 64 GB execution notes (the validation target)

- **Memory staging** (peak < 64 GB): precompute & unload T5 (~0 GB resident during sampling); DiT towers bf16 ≈ 22 GB; load video/audio VAEs only at decode. PT oracle runs in a **separate process / CPU** so it doesn't contend for the GPU.
- **Bandwidth (~200 GB/s) limits speed, not correctness.** Expect **minutes per low-res clip**; this is fine for validation. Do NOT use 960²/10s for validation.
- **Validation config:** `model_name=720x720_5s`, smallest tolerated resolution snapped to /32, `sample_steps` 2–4 for parity / ~20–30 for "looks right", single forward (skip neg CFG) for early tower checks.
- **Metal JIT cold-start:** first call at each new resolution pays a few-second compile; warm once before timing.
- Keep everything **bf16** during fidelity validation (validate the real numerics, not a quantized approximation). Quantization is a later, separate experiment.

---

## 11. Deliverables the agent should produce

1. `mlx_ovi/` package: `dit.py` (WanModel), `fusion.py` (twin-tower), `rope.py`, `video_vae.py` (adopted), `audio_vae.py` + `bigvgan.py`, `t5.py` (later), `scheduler.py`, `engine.py`, `attention.py` (SDPA wrapper).
2. `tools/convert_ovi_to_mlx.py`, `tools/pt_oracle.py`, `tools/parity.py`.
3. `tests/` with the Tier-1/2/3 parity gates as runnable checks.
4. A short `VALIDATION.md` recording PSNR/cos-sim numbers per gate on the M1 Pro, plus wall-clock per low-res clip.

---

## 12. Bottom line for the agent

- Build the **parity harness + converter + adopt the Wan-VAE-MLX first** (Phase 0). Everything downstream depends on it.
- The two things that will break: **3D-split RoPE numerics** and the **fusion coupling**. Gate them hard against the oracle before scaling to 30 layers.
- Use PT-CPU shortcuts for **T5** and **audio decode** to reach end-to-end fast, then port them.
- Target is **correct low-res output on M1 Pro/64GB**, bf16, no quantization, speed irrelevant. Ship `VALIDATION.md` with the parity numbers.


---
## ⚠️ Mac/Metal revalidation TODO (added during off-Apple execution)

**p2-1 (umT5 precompute) — accepted with limitations:**
- Off-Apple run produced a VALID single-prompt umT5 oracle dump (`data/oracle_text_embed.npz`) + the MLX feed-format spec. This is sufficient to lock the feed format.
- NOT done off-Apple (deferred to Mac): (1) the full 7-prompt batch — CPU T5 encoding is ~10 min/prompt, exceeds the worker iteration budget; (2) the DiT `text_embedding` layer application — `model.safetensors` (DiT weights) was not on disk, so `has_dit_embedding=False` and MLX consumers must apply the DiT text_embedding layer themselves.

**ACTION on Mac (M1 Pro / Metal):** Re-run the umT5 precompute for the FULL prompt set with DiT weights present, and re-validate the text_embedding oracle end-to-end (Gate 2) against the real DiT text_embedding layer. Add this to MAC_RUNBOOK.md (p6-2) as an explicit Gate-2 revalidation step. The single-prompt off-Apple dump is the format reference, not the final validated artifact.


---
## ⚠️ Mac/Metal revalidation TODO — Tier-3 e2e reference (p5-3)

The full-resolution **720x720_5s e2e PyTorch reference dump is CPU-prohibitive** and was abandoned off-Apple:
a single video-tower forward pass at 16,399 tokens (720x720, 31 frames, dim 3072, 30 layers) ran 5+ hours on
CPU without completing (audio tower finished in ~9 min; video O(seq^2) attention does not finish in usable time).

**Off-Apple deliverable for p5-3:** engine.py (t2v + i2v) + a SMALL-SCALE e2e reference (minimal frames,
smallest /32 dims, sample_steps=2) proving the pipeline runs end-to-end. This is NOT the validation reference.

**ACTION on Mac (M1 Pro / Metal):** Generate the full 720x720_5s Tier-3 PyTorch e2e reference (latent trajectory +
decoded frames + waveform, fixed seed) and run Gate Tier-3 (PSNR>=30dB + audio sync) MLX-vs-PT there. Metal makes the
full video forward tractable; CPU does not. Fold into MAC_RUNBOOK.md (p6-2) as the Tier-3 step.
