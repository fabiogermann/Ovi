# Ovi → Apple MLX Port — Planning & Coordination Docs

This folder holds the planning artifacts for the native Apple MLX port of Ovi.
It is **not** upstream Ovi content — it's the port project's coordination layer.

| File | What it is |
|---|---|
| `Ovi_MLX_port_plan.md` | The self-contained implementation brief (the spec the agents work from). |
| `Ovi_portability_report.md` | Portability analysis of the PyTorch codebase. |
| `ovi_mlx_kanban.json` | The board spec: 23 cards, model policy, tolerances, dependency graph. |
| `STATUS.md` | Current project status + the live Kanban board IDs. |
| `MAC_CONTINUATION_PLAN.md` | How to continue on the M1 Pro via opencode (the on-device half). |

## Quick orientation

- **Board:** `ovi-mlx-port` — 23 cards, all prefixed `OVI -`, ingested into the live Hermes Kanban.
- **Scope:** the board does **off-Apple** work only (author MLX code, generate PyTorch golden references, converters, parity tooling, PM/review). Running MLX on Metal + confirming parity gates is done by the user on the Mac.
- **Model policy:** claude-4.8 = reasoning/architecture/PM/high-risk; claude-4.7 = reviews/ratification/templates; deepseek-v4-pro = all coding.
- **Critical path:** p0-3 → p1-1 → p1-2 → p3-2a → p3-2b → p3-3 → p5-3.

Start at `STATUS.md`.
