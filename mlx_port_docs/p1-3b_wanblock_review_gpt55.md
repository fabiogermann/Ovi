# p1-3b WanAttentionBlock review (GPT-5.5 high)

Round 2 verdict: APPROVED.

The round-1 blocker in `WanRMSNorm` has been fixed. Current `mlx_ovi/dit.py` now implements the PyTorch RMSNorm formula directly as `x * rsqrt(mean(x^2) + eps)` with bf16 inputs, and I found no remaining numerical or structural deviation in the reviewed `WanAttentionBlock` path versus `ovi/modules/model.py` for the p1-3b scope.

Expected limitation: this Linux/CPU host cannot load `mlx.core` (`ImportError: libmlx.so`), so I did not execute MLX runtime smoke/parity here. I reviewed the MLX code statically against the PyTorch reference and ran CPU torch formula mirrors for isolatable math.

## Round 2 checks performed

- Re-read the current MLX implementation:
  - `mlx_ovi/dit.py:142-166` (`WanRMSNorm`)
  - `mlx_ovi/dit.py:169-198` (`WanLayerNorm`)
  - `mlx_ovi/dit.py:201-228` (`ModulationAdd`)
  - `mlx_ovi/dit.py:649-722` (`WanSelfAttention`)
  - `mlx_ovi/dit.py:725-788` (`WanT2VCrossAttention`)
  - `mlx_ovi/dit.py:791-906` (`WanAttentionBlock`)
  - `mlx_ovi/attention.py:25-81` (`sdpa_attention`)
  - `mlx_ovi/rope.py` RoPE call target, whose math was approved separately in `mlx_port_docs/p1-1_rope_review_gpt55.md`
- Compared against the PyTorch reference:
  - `ovi/modules/model.py:166-182` (`WanRMSNorm`)
  - `ovi/modules/model.py:185-195` (`WanLayerNorm`)
  - `ovi/modules/model.py:198-265` (`WanSelfAttention`)
  - `ovi/modules/model.py:268-294` (`WanT2VCrossAttention`)
  - `ovi/modules/model.py:368-374` (`ModulationAdd`)
  - `ovi/modules/model.py:376-471` (`WanAttentionBlock`)
  - `ovi/modules/attention.py:25-136` (`flash_attention` variable-length attention wrapper)
- Re-read the p1-3b spec in `mlx_port_docs/Ovi_MLX_port_plan.md:51-58`.
- Ran CPU torch mirrors for the RMSNorm formula and GELU(tanh) formula.
- Ran syntax compilation for the reviewed Python files.
- Ran `tests/test_wan_block_smoke.py` to confirm the expected MLX import blocker on this host.

## RMSNorm blocker re-review

### Current MLX implementation

`mlx_ovi/dit.py:158-166` now reads structurally as:

```python
x_bf16 = x.astype(mx.bfloat16)
var = mx.mean(x_bf16 * x_bf16, axis=-1, keepdims=True)
x_norm = x_bf16 * mx.rsqrt(var + self.eps)
out = x_norm.astype(x.dtype) * self.weight.astype(mx.bfloat16)
return out
```

This matches the reference `ovi/modules/model.py:179-182`:

```python
return self._norm(x.bfloat16()).type_as(x) * self.weight.bfloat16()

def _norm(self, x):
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
```

The previous extra `sqrt(...)` / fourth-root denominator is gone. A source scan found no remaining `rsqrt(sqrt(...))`, `rms = sqrt(mean(...))`, or equivalent old RMSNorm pattern under `mlx_ovi/`.

### q/k call-site coverage

The fixed `WanRMSNorm` is the implementation used at all current p1-3b q/k call sites:

- Self-attention constructor: `mlx_ovi/dit.py:677-678` creates `norm_q` and `norm_k` as `WanRMSNorm(dim, eps=eps)` when `qk_norm=True`.
- Self-attention q/k path: `mlx_ovi/dit.py:685-688` applies `norm_q(q(x))` and `norm_k(k(x))` before reshaping to `[B, L, num_heads, head_dim]`.
- Cross-attention constructor: `mlx_ovi/dit.py:752-753` creates `norm_q` and `norm_k` as `WanRMSNorm(dim, eps=eps)` when `qk_norm=True`.
- Cross-attention q/k path: `mlx_ovi/dit.py:762-765` applies `norm_q(q(x))` and `norm_k(k(context))` before reshaping.

These match the corresponding PyTorch reference sites:

- Self-attention q/k norm modules: `ovi/modules/model.py:220-221`
- Self-attention q/k use: `ovi/modules/model.py:234-236`
- T2V cross-attention q/k use: `ovi/modules/model.py:273-275`

CPU torch mirror result for the fixed formula:

```text
RMSNorm formula mirror:
  shape=(2, 5, 16) seed=0 fixed_max_abs=0.0 old_bad_max_abs=0.185302734375
  shape=(2, 5, 16) seed=1 fixed_max_abs=0.0 old_bad_max_abs=0.3094482421875
  shape=(2, 5, 16) seed=2 fixed_max_abs=0.0 old_bad_max_abs=0.4954833984375
  shape=(2, 5, 16) seed=3 fixed_max_abs=0.0 old_bad_max_abs=0.5531005859375
  shape=(2, 7, 3072) seed=0 fixed_max_abs=0.0 old_bad_max_abs=0.09765625
  shape=(2, 7, 3072) seed=1 fixed_max_abs=0.0 old_bad_max_abs=0.1552734375
  shape=(2, 7, 3072) seed=2 fixed_max_abs=0.0 old_bad_max_abs=0.099609375
  shape=(2, 7, 3072) seed=3 fixed_max_abs=0.0 old_bad_max_abs=0.12158203125
  shape=(1, 3, 3072) seed=0 fixed_max_abs=0.0 old_bad_max_abs=0.08056640625
  shape=(1, 3, 3072) seed=1 fixed_max_abs=0.0 old_bad_max_abs=0.1904296875
  shape=(1, 3, 3072) seed=2 fixed_max_abs=0.0 old_bad_max_abs=0.06201171875
  shape=(1, 3, 3072) seed=3 fixed_max_abs=0.0 old_bad_max_abs=0.0693359375
PASS: fixed RMSNorm formula matches PT formula exactly in torch bf16 mirror across checked q/k-like shapes.
```

The old bug remains materially different in the mirror; the fixed formula is exact against the reference formula under the same torch bf16 expression order.

## Structural comparison vs PyTorch reference

### Modulation and chunking

- Reference `ModulationAdd`: `ovi/modules/model.py:368-374` stores a learned `[1, 6, dim]` parameter and returns `self.modulation.bfloat16() + e.bfloat16()`.
- MLX `ModulationAdd`: `mlx_ovi/dit.py:201-228` stores `[1, 6, dim]` and returns `self.modulation.astype(mx.bfloat16) + e.astype(mx.bfloat16)`.
- Reference block: `ovi/modules/model.py:448-452` asserts bf16/6-way `e`, applies `self.modulation(e).chunk(6, dim=2)`, and uses chunks as shift/scale/gates.
- MLX block: `mlx_ovi/dit.py:870-881` asserts 6-way `e`, applies `self.modulation(e)`, and slices the same six channels as `e0..e5`.

Verdict: matches structurally. The chunk order is preserved: self-attn shift/scale/gate = `e0/e1/e2`; FFN shift/scale/gate = `e3/e4/e5`.

### Self-attention order and residual gate

Reference:

- `ovi/modules/model.py:455-457`: self-attn input is `norm1(x).bfloat16() * (1 + e[1].squeeze(2)) + e[0].squeeze(2)`.
- `ovi/modules/model.py:231-237`: q and k are projected, RMS-normalized, then reshaped; v is projected and reshaped.
- `ovi/modules/model.py:253-258`: RoPE is applied to q/k immediately before flash attention; attention uses `k_lens=seq_lens`.
- `ovi/modules/model.py:263-264`: heads are flattened and output projection `o` is applied.
- `ovi/modules/model.py:458-459`: residual is gated with `e[2]`.

MLX:

- `mlx_ovi/dit.py:883-888`: same `norm1` + affine modulation before `self_attn`.
- `mlx_ovi/dit.py:680-691`: q/k/v projection order matches, with fixed `WanRMSNorm` on q/k before reshape.
- `mlx_ovi/dit.py:709-717`: RoPE is applied to q/k before SDPA; SDPA receives `k_lens=seq_lens`.
- `mlx_ovi/dit.py:719-721`: heads are flattened and output projection `o` is applied.
- `mlx_ovi/dit.py:889-890`: residual is gated with `e2`.

Verdict: matches the PyTorch reference order and the p1-3b spec.

### RoPE application point

The reference applies RoPE after q/k RMSNorm and reshape, immediately before attention (`ovi/modules/model.py:247-258`). MLX applies `mlx_rope_apply` at the same point (`mlx_ovi/dit.py:709-717`). The block-level call point is correct.

The actual RoPE implementation was reviewed separately and approved in `mlx_port_docs/p1-1_rope_review_gpt55.md`; this review only re-checked that `WanAttentionBlock` calls it at the right point.

### SDPA replacement for flash attention

- Reference `flash_attention`: `ovi/modules/attention.py:25-136` consumes `[B, L, N, C]`, defaults scale through flash-attn when `softmax_scale=None`, and trims/packs valid keys according to `k_lens`.
- MLX `sdpa_attention`: `mlx_ovi/attention.py:25-81` accepts `[B, L, N, C]`, defaults `scale = q.shape[-1] ** -0.5`, builds an additive key-length mask, transposes to `[B, N, L, C]`, calls `mx.fast.scaled_dot_product_attention`, then transposes back.
- Self-attn: `mlx_ovi/dit.py:717` passes `k_lens=seq_lens`, matching `ovi/modules/model.py:253-258`.
- Cross-attn: `mlx_ovi/dit.py:785` passes `k_lens=context_lens`, matching `ovi/modules/model.py:286-289`.

Verdict: structurally correct replacement for the reviewed global-attention block calls. Ovi configs use `window_size=[-1,-1]` (`ovi/configs/model/dit/video.json:12`, `ovi/configs/model/dit/audio.json:12`), so dropping sliding-window flash-attn behavior is not a deviation for this target.

### Cross-attention and FFN order

Reference:

- `ovi/modules/model.py:461-470`: cross-attn residual first, then `norm2` + `e[3]/e[4]` affine modulation, FFN, and gated residual with `e[5]`.
- `ovi/modules/model.py:420-422`: FFN is `Linear -> GELU(approximate='tanh') -> Linear`.

MLX:

- `mlx_ovi/dit.py:892-896`: cross-attn residual first, with `norm3(x)` when `cross_attn_norm=True`.
- `mlx_ovi/dit.py:898-904`: `norm2` + `e3/e4` affine modulation, FFN, and gated residual with `e5`.
- `mlx_ovi/dit.py:837-841`: FFN is `Linear -> gelu_tanh -> Linear`.

CPU formula mirror for `gelu_tanh`:

```text
gelu_tanh seed=0 max_abs=0.0
gelu_tanh seed=1 max_abs=0.0
gelu_tanh seed=2 max_abs=0.0
PASS: manual GELU(tanh) formula matches torch.nn.functional.gelu approximate=tanh exactly for checked fp32 tensors.
```

Verdict: matches structurally and formula-wise for the checked FFN nonlinearity.

### Norm behavior

- `WanRMSNorm`: approved after the round-2 fix; see above.
- `WanLayerNorm`: PyTorch `ovi/modules/model.py:190-195` calls LayerNorm on `x.bfloat16()` and returns `type_as(x)`. MLX `mlx_ovi/dit.py:189-198` explicitly casts to bf16, computes mean/variance, casts the normalized output back to input dtype, and applies affine parameters if present. This is the intended forced-bf16 norm path in the port plan (`mlx_port_docs/Ovi_MLX_port_plan.md:58`). I did not find a line-order or placement deviation in the block's use of `norm1`, `norm2`, or `norm3`.

## Scope notes / non-blocking observations

- The current p1-3b MLX block implements `WanT2VCrossAttention`, matching the Ovi target configs in this repo (`video.json` model_type `ti2v` and `audio.json` model_type `t2a`, both routed to `t2v_cross_attn` in `ovi/modules/model.py:641-645`). The PyTorch reference also contains `WanI2VCrossAttention`, but that path is not used by these target configs and was not part of the p1-3b deliverable text.
- Fusion-injected cross-attention projections (`k_fusion`, `v_fusion`, `pre_attn_norm_fusion`, `norm_k_fusion`) are a later/higher-risk fusion task per `mlx_port_docs/Ovi_MLX_port_plan.md:60-72`; `mlx_ovi/fusion.py` is currently stubbed. I did not treat fusion implementation absence as a p1-3b block bug.

## Commands run

```bash
/workspace/ovi-mlx/.venv/bin/python - <<'PY'
# CPU torch mirror of WanRMSNorm fixed formula vs PyTorch formula
PY
```

Result: fixed formula max-abs error `0.0` for all checked shapes/seeds; old fourth-root formula still shows large errors.

```bash
/workspace/ovi-mlx/.venv/bin/python - <<'PY'
# CPU torch mirror of gelu_tanh vs F.gelu(..., approximate='tanh')
PY
```

Result: max-abs error `0.0` for seeds 0, 1, 2.

```bash
/workspace/ovi-mlx/.venv/bin/python -m py_compile mlx_ovi/dit.py mlx_ovi/attention.py mlx_ovi/rope.py
```

Result: exit code `0`.

```bash
/workspace/ovi-mlx/.venv/bin/python tests/test_wan_block_smoke.py
```

Result: expected host limitation:

```text
ImportError: libmlx.so: cannot open shared object file: No such file or directory
```

## Final verdict

APPROVED: the `WanRMSNorm` blocker has been corrected and is complete for the self-attention and cross-attention q/k call sites in the current p1-3b `WanAttentionBlock` implementation. The reviewed block order, modulation/gating, QK-norm placement, RoPE application point, SDPA replacement, cross-attention residual, and FFN residual structure match `ovi/modules/model.py` and the port-plan §2.2 requirements within the limits of this non-MLX Linux review host.
