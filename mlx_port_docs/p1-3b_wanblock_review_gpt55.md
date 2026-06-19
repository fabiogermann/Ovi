# p1-3b WanAttentionBlock review (GPT-5.5 high)

Verdict: CHANGES REQUIRED — not approved.

The overall WanAttentionBlock ordering in `mlx_ovi/dit.py` closely follows the PyTorch reference, but the shared `WanRMSNorm` implementation is mathematically wrong. Because this norm is used on q/k in self-attention and cross-attention, every block output will be materially corrupted even when all surrounding modulation, RoPE, SDPA, and residual-gating order is correct.

## Blocking finding

### 1. `WanRMSNorm` divides by the fourth root instead of the RMS denominator

- MLX code under review: `mlx_ovi/dit.py:142-164`
- PyTorch reference: `ovi/modules/model.py:166-183`
- Impacted call sites:
  - self-attention q/k norm: `mlx_ovi/dit.py:675-676`, `mlx_ovi/dit.py:683-686`
  - cross-attention q/k norm: `mlx_ovi/dit.py:750-751`, `mlx_ovi/dit.py:760-763`
  - reference self-attention q/k norm: `ovi/modules/model.py:220-221`, `ovi/modules/model.py:234-235`
  - reference cross-attention q/k norm: `ovi/modules/model.py:273-275`

Reference formula:

```python
# ovi/modules/model.py:179-182
return self._norm(x.bfloat16()).type_as(x) * self.weight.bfloat16()

def _norm(self, x):
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
```

MLX formula currently implemented:

```python
# mlx_ovi/dit.py:160-163
x_bf16 = x.astype(mx.bfloat16)
rms = mx.sqrt(mx.mean(x_bf16 * x_bf16, axis=-1, keepdims=True) + self.eps)
x_norm = x_bf16 * mx.rsqrt(rms)
out = x_norm.astype(x.dtype) * self.weight.astype(mx.bfloat16)
```

This computes:

```text
x * rsqrt(sqrt(mean(x^2) + eps)) = x / (mean(x^2) + eps)^(1/4)
```

but the PyTorch reference computes:

```text
x * rsqrt(mean(x^2) + eps) = x / sqrt(mean(x^2) + eps)
```

Recommended fix:

```python
x_bf16 = x.astype(mx.bfloat16)
var = mx.mean(x_bf16 * x_bf16, axis=-1, keepdims=True)
x_norm = x_bf16 * mx.rsqrt(var + self.eps)
out = x_norm.astype(x.dtype) * self.weight.astype(mx.bfloat16)
return out
```

Numerical cross-check performed in the CPU PyTorch venv (`/workspace/ovi-mlx/.venv`) by mirroring the MLX formula in torch bf16 arithmetic:

```text
seed=0 bad_max_abs=0.33935546875 good_max_abs=0.0
seed=1 bad_max_abs=0.31689453125 good_max_abs=0.0
seed=2 bad_max_abs=0.24609375 good_max_abs=0.0
```

The corrected formula matches the PyTorch reference exactly in this isolated bf16 formula check; the current formula is far outside the port-plan bf16 component tolerance of ~1e-2.

## Structural comparison vs PyTorch reference

### Modulation and block residual structure

- Reference: `ovi/modules/model.py:448-459` asserts 6-way bf16 `e`, runs `ModulationAdd`, chunks along dim 2, applies self-attn, then gates the self-attn residual with `e[2]`.
- MLX: `mlx_ovi/dit.py:868-889` asserts 6-way `e`, calls `ModulationAdd`, slices the six modulation channels, applies self-attn, and gates the residual with `e2`.

This ordering is structurally correct. `ModulationAdd` also matches the reference forced-bf16 add:

- Reference: `ovi/modules/model.py:368-374`
- MLX: `mlx_ovi/dit.py:199-226`

### Self-attention order

- Reference: `ovi/modules/model.py:455-457` calls self-attn on `norm1(x).bfloat16() * (1 + e[1]) + e[0]`.
- MLX: `mlx_ovi/dit.py:881-886` does the same AdaLN modulation before self-attn.
- Reference q/k/v path: `ovi/modules/model.py:231-237` applies q/k Linear, then `WanRMSNorm`, then reshapes to heads; v is only projected and reshaped.
- MLX q/k/v path: `mlx_ovi/dit.py:678-689` follows that same order, but uses the incorrect `WanRMSNorm` implementation noted above.
- Reference RoPE point: `ovi/modules/model.py:253-258` applies `rope_apply` to q and k immediately before flash attention.
- MLX RoPE point: `mlx_ovi/dit.py:707-715` applies `mlx_rope_apply` to q and k after q/k norm and before SDPA.

The self-attention order is correct, but the q/k normalized values are wrong because `WanRMSNorm` is wrong.

### SDPA replacement for flash attention

- Reference wrapper: `ovi/modules/attention.py:25-136`; when `softmax_scale=None`, flash-attn uses the usual `1/sqrt(head_dim)` scale and uses `k_lens` to omit padded keys.
- MLX wrapper: `mlx_ovi/attention.py:25-81`; defaults `scale = q.shape[-1] ** -0.5`, transposes `[B,L,N,C]` to `[B,N,L,C]`, builds an additive key-length mask, calls `mx.fast.scaled_dot_product_attention`, and transposes back.
- Self-attn call: `mlx_ovi/dit.py:713-715` passes `k_lens=seq_lens`, matching reference `ovi/modules/model.py:253-258`.
- Cross-attn call: `mlx_ovi/dit.py:780-785` passes `k_lens=context_lens`, matching reference `ovi/modules/model.py:286-293`.

This is structurally correct for the reviewed calls. I did not execute MLX SDPA on this Linux host because `mlx.core` is unavailable here as expected.

### LayerNorm behavior

- Reference: `ovi/modules/model.py:185-195` runs LayerNorm on `x.bfloat16()` and returns `type_as(x)`.
- MLX: `mlx_ovi/dit.py:167-196` explicitly casts to bf16, computes mean/variance, normalizes, casts back, and applies affine parameters if present.

This is structurally aligned with the reference. The blocking norm issue is RMSNorm, not LayerNorm.

### Cross-attention and FFN order

- Reference: `ovi/modules/model.py:461-470` does `x = x + cross_attn(norm3(x), context, context_lens)`, then `norm2` + AdaLN using `e[3]/e[4]`, FFN, and gated residual with `e[5]`.
- MLX: `mlx_ovi/dit.py:890-903` matches this order.
- Reference FFN: `ovi/modules/model.py:420-422` is Linear -> GELU(approximate='tanh') -> Linear.
- MLX FFN: `mlx_ovi/dit.py:834-839` is Linear -> `gelu_tanh` -> Linear, with `gelu_tanh` implemented at `mlx_ovi/dit.py:123-135` using the PyTorch tanh approximation formula.

This is structurally correct, subject again to the q/k RMSNorm bug inside cross-attention.

### RoPE application point

- Reference: q/k are RMS-normalized in `ovi/modules/model.py:234-235`, then RoPE is applied in `ovi/modules/model.py:253-255`.
- MLX: q/k are RMS-normalized in `mlx_ovi/dit.py:683-686`, then RoPE is applied in `mlx_ovi/dit.py:709-711`.

The application point is correct. The actual RoPE implementation was previously approved; this review only checked the block's call point.

## Verification performed

- Static structural review against:
  - `mlx_ovi/dit.py`
  - `mlx_ovi/attention.py`
  - `mlx_ovi/rope.py`
  - `ovi/modules/model.py`
  - `ovi/modules/attention.py`
  - `mlx_port_docs/Ovi_MLX_port_plan.md`
  - `tests/test_wan_block_smoke.py`
- CPU PyTorch numerical formula check for `WanRMSNorm`, showing the current MLX formula deviates by ~0.25-0.34 max abs on small random bf16 tensors, while the corrected formula matches the PyTorch reference formula exactly.
- Syntax compile check for the reviewed Python files:
  - `python -m py_compile mlx_ovi/dit.py mlx_ovi/attention.py mlx_ovi/rope.py`

Expected limitation: I did not run `tests/test_wan_block_smoke.py` because it imports `mlx.core`, and MLX is not installed on this Linux/CPU host. That ImportError is expected per the task instructions.

## Required action before approval

Fix `WanRMSNorm.__call__` in `mlx_ovi/dit.py:158-164` to use `mx.rsqrt(mean(x_bf16 * x_bf16) + eps)` directly, with no intermediate `sqrt`. After that, rerun a Mac/MLX smoke/parity check for at least one self-attn q/k normalization path and the full WanAttentionBlock smoke test.
