"""Diffusion schedulers + sampling controls for Ovi in MLX.

    Source: ovi/utils/fm_solvers.py, ovi/utils/fm_solvers_unipc.py
            (sampling driver: inference.py / ovi/ovi_fusion_engine.py)
    Brief:  §8 (parity harness), §9 Phase 5

Reimplements (brief §9 Phase 5):
  - UniPC (default) multistep solver.
  - FlowMatch Euler solver.
  - CFG (positive + negative forward passes per step).
  - SLG layer-skip (skip block where i == slg_layer).
  - Timestep `shift`.

For early tower parity checks: sample_steps 2-4, single forward (skip neg CFG)
(brief §10). SCAFFOLD ONLY: stubs with docstrings — see brief §8 / §9.
"""

from __future__ import annotations


def timestep_shift(t, shift: float):
    """Apply the flow-matching timestep `shift` transform (brief §9 Phase 5)."""
    # TODO(brief §9): port the shift transform from the PT solvers.
    raise NotImplementedError("timestep_shift: see brief §9")


def apply_cfg(pos, neg, guidance_scale: float):
    """Classifier-free guidance combine: neg + scale * (pos - neg) (brief §9)."""
    # TODO(brief §9): CFG combine of positive/negative model outputs.
    raise NotImplementedError("apply_cfg: see brief §9")


class FlowMatchEulerScheduler:
    """FlowMatch Euler solver (ports ovi/utils/fm_solvers.py)."""

    def __init__(self, num_steps: int = 50, shift: float = 1.0):
        # TODO(brief §9): build the timestep schedule (with shift).
        raise NotImplementedError("FlowMatchEulerScheduler.__init__: see brief §9")

    def step(self, model_output, t, sample):
        # TODO(brief §9): one Euler update.
        raise NotImplementedError("FlowMatchEulerScheduler.step: see brief §9")


class UniPCScheduler:
    """UniPC multistep solver (default; ports ovi/utils/fm_solvers_unipc.py)."""

    def __init__(self, num_steps: int = 50, shift: float = 1.0):
        # TODO(brief §9): UniPC predictor/corrector state + schedule.
        raise NotImplementedError("UniPCScheduler.__init__: see brief §9")

    def step(self, model_output, t, sample):
        # TODO(brief §9): one UniPC multistep update.
        raise NotImplementedError("UniPCScheduler.step: see brief §9")


def slg_should_skip(block_index: int, slg_layer: int) -> bool:
    """SLG layer-skip predicate: skip the block where block_index == slg_layer."""
    # TODO(brief §9): SLG skip-layer guidance condition.
    raise NotImplementedError("slg_should_skip: see brief §9")
