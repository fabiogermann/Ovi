# Ovi (character-ai/Ovi) — macOS / Apple Silicon Portability Assessment

**Subject:** Can Ovi run on macOS Apple Silicon, via Apple MLX or PyTorch MPS?
**Repo:** https://github.com/character-ai/Ovi (cloned & inspected at `/workspace/Ovi`)
**Model:** "Ovi: Twin Backbone Cross-Modal Fusion for Audio-Video Generation" — an ~11B-param video+audio diffusion model (DiT) built on Wan 2.2 + MMAudio components.

---

## Verdict (TL;DR)

| Backend | Can it run? | Summary |
|---|---|---|
| **a. Apple MLX (native)** | ❌ **No** | Zero MLX code. Entire stack is PyTorch `nn.Module`. Would require a full re-implementation, not a port. |
| **b. macOS PyTorch MPS** | ❌ **Not as-is.** ⚠️ Possible only with non-trivial source patches | Multiple hard blockers: CUDA-only attention path, `float64`+complex RoPE (unsupported on MPS), hardcoded `torch.cuda.*` calls, `flash_attn` install requirement. Even patched, expect MPS op gaps + impractical memory/perf. |
| **c. CUDA / NVIDIA only** | ✅ **Yes (intended target)** | This is the only supported, working configuration. README mandates CUDA PyTorch + `flash_attn`. |

**Bottom line:** Ovi is a **CUDA-only project in practice.** It is *theoretically* portable to MPS with a meaningful patching effort (est. a few days of engineering + validation), but it will **never** run unmodified on a Mac, and it has **no** MLX support whatsoever. MLX would be a ground-up rewrite.

---

## 1. Evidence: No MLX support (goal 2a)

A repo-wide search for `mlx`, `MLX`, `metal`, `Metal`, `apple` returned **zero matches** in source.

- The model is defined entirely with `torch.nn` (`ovi/modules/model.py`, `fusion.py`, `vae2_2.py`, etc.).
- Weights ship as PyTorch `.safetensors` / `.pth` / `.pt` (`ovi/utils/model_loading_utils.py`).
- There is no array-API abstraction layer; tensor ops, autograd modules, `diffusers` schedulers, and HF `transformers`/`FluxPipeline` are all PyTorch-native.

> **Conclusion:** Running "natively on MLX" is not a port — it is a from-scratch re-implementation of an 11B twin-backbone DiT + two VAEs + a T5 text encoder in MLX, plus re-deriving/loading every weight tensor. Not feasible as a porting task.

---

## 2. Evidence: PyTorch MPS blockers (goal 2b + goal 3)

The codebase *contains* a CPU/MPS-capable attention fallback, which is why MPS isn't flatly impossible — but several hard blockers stand in the way. Listed in order of severity.

### 🔴 BLOCKER 1 — `float64` + complex tensors in the RoPE path (hard MPS limitation)
**File:** `ovi/modules/model.py`

```python
28:    position = position.type(torch.float64)
41:    freqs = 1.0 / torch.pow(theta, torch.arange(0, dim, 2).to(torch.float64).div(dim))
44:    freqs = torch.polar(torch.ones_like(freqs), freqs)      # complex64
58/85: x_i = torch.view_as_complex(x[i, :seq_len].to(torch.float64).reshape(...))
```

The rotary position embedding (`rope_params`, `rope_apply_1d`, `rope_apply_3d`) runs **on every forward pass** and depends on `torch.float64` and complex tensors (`torch.polar`, `torch.view_as_complex`, `torch.view_as_real`).

**The MPS backend supports neither `float64` nor complex tensors.** This is the canonical
`TypeError: Cannot convert a MPS Tensor to float64 dtype as the MPS framework doesn't support float64. Please use float32 instead.`
(confirmed widely, e.g. HuggingFace forums; PyTorch MPS tracking issue pytorch/pytorch#149325).

**Fix required:** Rewrite RoPE to use `float32` and a real-valued rotation formulation (sin/cos pairs instead of complex multiply). This changes numerics and must be validated against reference outputs.

### 🔴 BLOCKER 2 — Model uses the CUDA-only `flash_attention`, not the SDPA fallback
**Files:** `ovi/modules/model.py` (call sites) + `ovi/modules/attention.py` (impl)

The DiT attention layers call `flash_attention(...)` **directly** at 4 sites:

```python
# model.py
253:  x = flash_attention(q=rope_apply(...), k=rope_apply(...), v=v, ...)   # self-attn
289:  x = flash_attention(q, k, v, k_lens=context_lens)                    # t2v cross-attn
348:  img_x = flash_attention(q, k_img, v_img, k_lens=None)                # i2v cross-attn
350:  x = flash_attention(q, k, v, k_lens=context_lens)
```

And `flash_attention` itself hard-asserts CUDA:

```python
# attention.py:55
assert q.device.type == 'cuda' and q.size(-1) <= 256
```

Note: `attention.py` **does** provide a portable fallback — the `attention()` dispatcher (lines 250–296) falls back to `torch.nn.functional.scaled_dot_product_attention` (works on MPS/CPU) when flash-attn isn't installed. **But the model never calls `attention()` — it imports and calls `flash_attention` directly.** So the safe path exists but is bypassed.

**Fix required:** Re-point the 4 call sites from `flash_attention` → `attention` (the dispatcher), and confirm SDPA handles the `q_lens/k_lens` padding-mask semantics (the fallback warns that padding masks are dropped — may affect correctness for variable-length sequences).

### 🔴 BLOCKER 3 — `flash_attn` is a required install and is CUDA-only
**File:** `README.md` (Installation)

```bash
pip install torch==2.6.0 torchvision torchaudio
pip install -r requirements.txt
pip install flash_attn --no-build-isolation        # <-- CUDA-only, needs nvcc + NVIDIA GPU
```

`flash_attn` (Dao-AILab) compiles CUDA kernels via `nvcc` and requires a CUDA GPU; there is **no** macOS/Apple-Silicon build. On a Mac this `pip install` fails outright.

**Fix required:** Skip `flash_attn` entirely. The `try/except ModuleNotFoundError` guards in `attention.py` (lines 4–14) already make the import optional, so simply not installing it is fine — *provided* Blocker 2 is fixed so the model uses the SDPA path.

### 🟠 BLOCKER 4 — Hardcoded `torch.cuda.*` calls in the entry point and engine
**Files:** `inference.py`, `ovi/ovi_fusion_engine.py`

```python
# inference.py:34   — runs unconditionally, even for single device
torch.cuda.set_device(local_rank)

# ovi_fusion_engine.py:141 — crashes on non-CUDA
logging.info(f"... GPU VRAM allocated: {torch.cuda.memory_allocated(device)/1e9:.2f} GB ...")

# ovi_fusion_engine.py:358-361 — CPU-offload path
def offload_to_cpu(self, model):
    model = model.cpu()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()
```

On Apple Silicon (no CUDA), `torch.cuda.set_device` and `torch.cuda.memory_allocated` raise/abort. `cpu_offload` (needed because of memory — see Blocker 7) routes through `torch.cuda.*` and would also break.

**Fix required:** Guard all `torch.cuda.*` calls behind a backend check and add an `mps` branch (`torch.mps.empty_cache()`, drop `set_device`, etc.).

### 🟠 BLOCKER 5 — Hardcoded `autocast('cuda', ...)` device type
**Files:** `ovi/modules/model.py` (lines 37, 47, 72, 102, 450, 458, 466, 498), `ovi/ovi_fusion_engine.py` (line 275)

```python
# model.py
@amp.autocast('cuda', enabled=False)   # forces fp32 for RoPE
def rope_params(...): ...
with amp.autocast('cuda', dtype=torch.bfloat16): ...

# ovi_fusion_engine.py:275
with torch.amp.autocast('cuda', enabled=self.target_dtype != torch.float32, dtype=self.target_dtype):
```

The device type string `'cuda'` is hardcoded. On MPS this needs to be `autocast('cpu', ...)` / the MPS-appropriate device type, or refactored. (Some of these are `enabled=False` no-ops, but the active ones in the sampling loop and attention blocks matter.)

**Fix required:** Parameterize the autocast device type by backend.

### 🟠 BLOCKER 6 — Integer "rank" used as a device handle (CUDA-ordinal idiom)
**Files:** `ovi/ovi_fusion_engine.py`, `ovi/utils/model_loading_utils.py`

`device = local_rank` (an int, e.g. `0`) is threaded everywhere: `.to(rank)`, `.to(device)`, `torch.randn(..., device=self.device)`, `torch.Generator(device=self.device)`. Passing the integer `0` works for CUDA (`cuda:0`) but on a Mac, device `0` is not the MPS device — you need the string `'mps'`. Every `device=0` site must become `'mps'`.

**Fix required:** Replace the int-rank device convention with a proper `torch.device` resolved from backend.

### 🟡 BLOCKER 7 — Practical: memory & precision (not a crash, but a wall)
- This is an **~11B-parameter** model run in **bf16**, with two VAEs (Wan video VAE + MMAudio VAE) and a **umT5-xxl** text encoder also resident. README notes you need the **fp8 quantized** model just to fit in ~24 GB, and otherwise points at multi-GPU/CPU-offload.
- Generation does **2 full DiT forward passes per step × 50 steps** (classifier-free guidance, positive + negative) at 960×960 / up to 10 s — extremely heavy.
- On a Mac this competes for **unified memory** (shared with the OS). Realistically you'd need a 64–128 GB Apple Silicon machine, and even then MPS perf for a model this size makes it impractical (hours per clip, if it runs).
- The fp8 path uses `optimum-quanto` (`qint8`/`quantize`/`freeze`, hardcoded import at `ovi_fusion_engine.py:22`); quanto's fp8/int8 kernels are CUDA-oriented and unlikely to behave on MPS.

### 🟢 NON-blocker (clarified): the BigVGAN custom CUDA kernel
There **is** a hand-written CUDA kernel (`ovi/modules/mmaudio/ext/bigvgan_v2/alias_free_activation/cuda/*.cu/.cpp` + `load.py`, which JIT-compiles via `nvcc`). This would be a hard blocker **if used** — but it is **not loaded by default**:

```python
# ovi/modules/mmaudio/ext/autoencoder/autoencoder.py:33-34
self.vocoder = BigVGANv2.from_pretrained('nvidia/bigvgan_v2_44khz_128band_512x',
                                         use_cuda_kernel=False)
```

```python
# bigvgan.py:86-92  — import is lazy and gated
if self.h.get("use_cuda_kernel", False):
    from alias_free_activation.cuda.activation1d import Activation1d   # nvcc compile
else:
    Activation1d = TorchActivation1d                                   # pure PyTorch
```

With `use_cuda_kernel=False`, the pure-PyTorch `TorchActivation1d` path is used and `nvcc` is never invoked. **Good news for portability** — but note the BigVGAN/MMAudio path also relies on STFT/`torch.stft`, conv1d, etc., which generally work on MPS though may hit occasional unimplemented-op fallbacks to CPU.

### 🟡 Distributed / sequence-parallel code (CUDA/NCCL)
`inference.py` and `ovi/distributed_comms/*` use NCCL (`init_process_group(backend="nccl")`, `all_to_all_4D`, `all_gather`). This only activates when `world_size > 1`. For single-device Mac use (`world_size==1`) the NCCL init is skipped, so it's **not** a single-GPU blocker — but the `torch.cuda.set_device` on line 34 runs regardless (Blocker 4).

---

## 3. Minimum patch set to attempt MPS (if you must)

If someone wants to *try* CPU/MPS (e.g. for a small smoke test, not production), the minimum changes are:

1. **Don't install `flash_attn`** (the `try/except` already makes it optional). — Blocker 3
2. **Redirect attention:** change `model.py` to import `attention` and replace the 4 `flash_attention(...)` calls with `attention(...)`. — Blocker 2
3. **Rewrite RoPE in fp32/real arithmetic** (remove `float64`, `torch.polar`, `view_as_complex`). — Blocker 1 (the hardest correctness-sensitive change)
4. **Backend-guard CUDA calls:** wrap `torch.cuda.set_device`, `memory_allocated`, `synchronize/empty_cache/ipc_collect` behind `if torch.cuda.is_available()`, add MPS equivalents. — Blocker 4
5. **Parameterize autocast device type** (`'cuda'` → resolved backend). — Blocker 5
6. **Replace int-rank devices with `torch.device('mps')`.** — Blocker 6
7. **Avoid fp8/quanto** on Mac; expect to need the largest unified-memory Mac available, and accept very slow / possibly OOM runs. — Blocker 7

Even after all this, expect MPS to fall back to CPU for some ops and to be far slower than CUDA. Treat success as "it produced output," not "it's usable."

---

## 4. Final Answer to the Stated Goals

- **2a. Natively on MLX:** ❌ No. No MLX code exists; it's 100% PyTorch. Would require a full rewrite.
- **2b. macOS via PyTorch MPS:** ❌ Not out-of-the-box. Blocked by float64/complex RoPE (hard MPS limit), CUDA-only attention call path, `flash_attn` requirement, and hardcoded `torch.cuda.*`/`autocast('cuda')`/int-device idioms. Achievable only with the source patches in §3, and even then it's memory-/perf-impractical for an 11B bf16 model.
- **2c. CUDA/NVIDIA only:** ✅ Yes — this is the intended and only working backend. The README install steps (CUDA torch + `flash_attn`), the ~24 GB-VRAM fp8 guidance, NCCL multi-GPU code, and the optional fused CUDA BigVGAN kernel all confirm CUDA is the design target.

**Recommendation:** On Apple Silicon, do not attempt a local port for real use. Use the hosted options the README points to (HuggingFace Space, wavespeed.ai) or a Linux/NVIDIA box. A serious Apple-native effort would mean an MLX re-implementation, which is a research-scale project, not a port.
