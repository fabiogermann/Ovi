# Ovi → Apple MLX Port — Status Document

**Last updated:** 2026-06-17
**Board:** `ovi-mlx-port` (Hermes Kanban, default board)
**Docs home:** `/workspace/Ovi/mlx_port_docs/`
**Source repo:** `/workspace/Ovi` (upstream `character-ai/Ovi`, branch `main`)

---

## 1. Where things stand

Planning is **complete** and the full work plan has been **committed to the live Kanban board**. No MLX implementation code exists yet — every card is in `todo`/`ready`, nothing started. This is the kickoff state.

| Item | State |
|---|---|
| Implementation brief (`Ovi_MLX_port_plan.md`) | ✅ written, moved into `mlx_port_docs/` |
| Portability report (`Ovi_portability_report.md`) | ✅ moved into `mlx_port_docs/` |
| Board spec (`ovi_mlx_kanban.json`) | ✅ moved into `mlx_port_docs/`, ref paths fixed |
| Kanban board ingested | ✅ 26 cards, `OVI -` prefixed, full dep graph wired |
| MLX code (`mlx_ovi/`) | ⬜ not started (first card = p0-1 scaffold) |
| Mac runbook (`MAC_CONTINUATION_PLAN.md`) | ✅ written (this commit) |

## 2. Scope boundary (critical to understand)

The board contains **ONLY off-Apple agent work**: authoring MLX code, generating PyTorch golden-reference oracle `.npz` dumps, building converters/parity tooling, and PM/review. Every card runs on Linux/CUDA or any non-Apple machine.

**Anything that must EXECUTE on Apple/Metal** — running the MLX modules, confirming parity gates on-device, end-to-end clip generation — is done by **you on the M1 Pro / 64 GB via opencode**, against the cloned+modified repo. That work is intentionally NOT on the board. The handoff to the Mac is documented in `MAC_CONTINUATION_PLAN.md` (and the agent-authored `MAC_RUNBOOK.md` produced by card p6-2).

## 3. Model assignment policy (as committed)

| Model | Role | # cards |
|---|---|---|
| **claude-4.8** | Hard reasoning, architecture, PM, high-risk adjudication | 5 |
| **claude-4.7** | Lighter reasoning, reviews, ratification, templates | 3 |
| **deepseek-v4-pro** | All implementation/coding | 18 |

Cards carry a `model:<name>` label and are **assigned to a profile of the same name**. Dispatch is pinned per-card via `model_override` (provider inherits `openrouter` from config), so the cards run on the right model regardless of whether matching dispatcher profiles exist:

| Role label | Resolved `model_override` |
|---|---|
| claude-4.8 | `anthropic/claude-opus-4.8` |
| claude-4.7 | `anthropic/claude-sonnet-4.7` |
| deepseek-v4-pro | `deepseek-v4-pro` |

## 4. The 26 cards (by phase, with board IDs)

| Card | Board ID | Model | Risk | Status |
|---|---|---|---|---|
| p0-1 Scaffold package + tools/ | t_4f6fd13c | claude-4.8 | — | **ready** |
| p0-2 Download weights + inventory | t_d5db8482 | deepseek-v4-pro | — | todo |
| p0-3 pt_oracle.py | t_9fd72b3e | deepseek-v4-pro | — | todo |
| p0-4 parity.py | t_00bd3570 | deepseek-v4-pro | — | todo |
| p0-5 Ratify tolerances | t_157216d3 | claude-4.7 | — | todo |
| p0-6 convert_ovi_to_mlx.py | t_2a74fde9 | deepseek-v4-pro | — | todo |
| p0-7 Review converter | t_9b301c4a | claude-4.8 | — | todo |
| p1-1 RoPE (rope.py) | t_6aeeae86 | deepseek-v4-pro | — | todo |
| p1-2 RoPE equivalence proof | t_39670469 | claude-4.8 | **high** | todo |
| p1-3a Embeddings | t_37a6a270 | deepseek-v4-pro | — | todo |
| p1-3b WanAttentionBlock | t_1075f65a | deepseek-v4-pro | — | todo |
| p1-3c Head + unpatchify | t_e0af25ba | deepseek-v4-pro | — | todo |
| p1-4 Oracle: block + tower | t_eaf2c9d4 | deepseek-v4-pro | — | todo |
| p2-1 umT5 embeddings precompute | t_a60ebefe | deepseek-v4-pro | — | todo |
| p3-1 Audio tower | t_69b0fc7c | deepseek-v4-pro | — | todo |
| p3-2a Fusion projections | t_c8211427 | deepseek-v4-pro | — | todo |
| p3-2b single_fusion_block_forward | t_4ffedaf4 | deepseek-v4-pro | **high** | todo |
| p3-3 Fusion oracle + invariants | t_a1dbadb9 | claude-4.8 | **high** | todo |
| p4-1 TOD VAE + BigVGAN | t_fbe40729 | deepseek-v4-pro | — | todo |
| p4-2 Audio oracle | t_e4913860 | deepseek-v4-pro | — | todo |
| p5-1 Scheduler (UniPC/Euler/CFG/SLG) | t_05873a92 | deepseek-v4-pro | — | todo |
| p5-2 Review scheduler numerics | t_8991dec2 | claude-4.7 | — | todo |
| p5-3 engine.py + e2e PT reference | t_63a06576 | deepseek-v4-pro | **high** | todo |
| p6-1 VALIDATION.md template | t_898c4d8b | claude-4.7 | — | todo |
| p6-2 MAC_RUNBOOK.md | t_ce8df1cc | claude-4.8 | — | todo |
| p6-3 (Optional) 8-bit quantization | t_26e22c2b | deepseek-v4-pro | — | todo |

## 5. Critical path

```
p0-3 → p1-1 → p1-2 → p3-2a → p3-2b → p3-3 → p5-3
```

The two known failure points (per the brief): **3D-split RoPE numerics** (p1-1/p1-2) and the **fusion coupling** (p3-2a/p3-2b/p3-3). Budget debugging time there; gate them hard against the oracle before scaling.

## 6. Dependency graph (verified on the board)

- **Only `ready` card:** p0-1 (no parents). Everything else is `todo` and auto-promotes to `ready` as parents reach `done`.
- Multi-parent fan-ins wired correctly: p1-4 (p1-3b, p0-3), p3-2a (p3-1, p0-6), p3-2b (p3-2a, p2-1), p5-3 (p5-1, p4-1), p6-2 (p5-3, p4-2, p3-3).

## 7. Numerical gates (the spine)

| Gate | What | Tolerance |
|---|---|---|
| 1a | RoPE table + rope_apply | fp32 max-abs-err ≤ 1e-4 |
| 1b | Single block self-attn | bf16 cosine ≥ 0.999 |
| 1c | 30-layer tower (self-attn only) | latent match |
| 2 | text_embedding output | match oracle |
| 3a | Fusion cross-attn block | bf16 |
| 3b | Full twin-tower forward | both latents within tol |
| 4 | Audio waveform | correlation ≥ 0.99 |
| Tier-3 | End-to-end 720²/5s clip | PSNR ≥ 30 dB + audio sync |

Tolerances are **proposed** in the JSON and **ratified** in card p0-5 → `TOLERANCES.md`.

## 8. Next actions

1. **Dispatch p0-1** (claude-4.8) — scaffold `mlx_ovi/` + `tools/` + `HANDOFF.md`. This unblocks p0-2 and p0-4.
2. Ensure the dispatcher has profiles named `claude-4.8`, `claude-4.7`, `deepseek-v4-pro` so card assignees resolve.
3. As Phase-0 completes, the converter (p0-6) and oracle (p0-3) produce the first artifacts the Mac needs — see `MAC_CONTINUATION_PLAN.md` for the handoff list.

## 9. Git

These docs + the board spec live under `/workspace/Ovi/mlx_port_docs/`, committed locally on a `mlx-port/planning` branch. The repo's `origin` is upstream `character-ai/Ovi` — **do not push** planning commits there. When MLX code starts, use a fork/your own remote.
