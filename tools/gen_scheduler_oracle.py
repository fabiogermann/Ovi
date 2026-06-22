#!/usr/bin/env python3
"""Generate PT-oracle sigma/timestep sequences for scheduler validation.

Writes pt_scheduler_oracle.npz with the canonical sequences for the Ovi
validation config (num_train_timesteps=1000, shift=5.0, num_inference_steps=50),
plus a handful of additional shapes the MLX port must reproduce bit-for-bit.

Run with the project venv:
    /workspace/ovi-mlx/.venv/bin/python tools/gen_scheduler_oracle.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

# Reach the upstream Ovi repo for the PT reference schedulers.
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from ovi.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
from ovi.utils.fm_solvers import get_sampling_sigmas as pt_get_sampling_sigmas
from diffusers import FlowMatchEulerDiscreteScheduler


def _t(x):
    """Tensor → numpy."""
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def collect_unipc(num_train: int, shift: float, n_steps: int) -> dict:
    """Return raw sigma/timestep arrays from the PT UniPC scheduler."""
    s = FlowUniPCMultistepScheduler(
        num_train_timesteps=num_train,
        shift=1,
        use_dynamic_shifting=False,
    )
    s.set_timesteps(n_steps, device="cpu", shift=shift)
    return {
        "unipc_sigmas": _t(s.sigmas).astype(np.float32),
        "unipc_timesteps_int64": _t(s.timesteps).astype(np.int64),
        "unipc_sigma_min": np.float32(s.sigma_min),
        "unipc_sigma_max": np.float32(s.sigma_max),
        "unipc_training_sigmas": _t(
            FlowUniPCMultistepScheduler(
                num_train_timesteps=num_train,
                shift=1,
                use_dynamic_shifting=False,
            ).sigmas
        ).astype(np.float32),
    }


def collect_euler(num_train: int, shift: float, n_steps: int) -> dict:
    s = FlowMatchEulerDiscreteScheduler(
        num_train_timesteps=num_train,
        shift=shift,
    )
    s.set_timesteps(num_inference_steps=n_steps, device="cpu")
    return {
        "euler_sigmas": _t(s.sigmas).astype(np.float32),
        "euler_timesteps": _t(s.timesteps).astype(np.float32),
        "euler_sigma_min": np.float32(s.sigma_min),
        "euler_sigma_max": np.float32(s.sigma_max),
    }


def collect_sampling_sigmas(steps: int, shift: float) -> dict:
    sig = np.asarray(pt_get_sampling_sigmas(steps, shift), dtype=np.float32)
    return {"sampling_sigmas": sig}


def main():
    out: dict[str, np.ndarray] = {}

    # 1. Canonical Ovi validation config (UniPC, 50 steps, shift=5.0, 1000 train)
    out["config"] = np.array(
        [["num_train_timesteps", "1000"], ["shift", "5.0"], ["num_inference_steps", "50"]]
    )
    out.update({f"primary_{k}": v for k, v in collect_unipc(1000, 5.0, 50).items()})

    # 2. Shorter parity-friendly config (4 steps; what we'll use in the diff harness)
    out.update({f"parity_{k}": v for k, v in collect_unipc(1000, 5.0, 4).items()})

    # 3. Euler @ shift=5.0, 50 steps
    out.update({f"euler50_{k}": v for k, v in collect_euler(1000, 5.0, 50).items()})

    # 4. shift=1 sanity (no shift applied)
    out.update({f"shift1_{k}": v for k, v in collect_unipc(1000, 1.0, 50).items()})

    # 5. get_sampling_sigmas variants (dpm++ path)
    out.update({f"ss_steps50_shift5_{k}": v for k, v in collect_sampling_sigmas(50, 5.0).items()})
    out.update({f"ss_steps50_shift1_{k}": v for k, v in collect_sampling_sigmas(50, 1.0).items()})

    out_path = _REPO_ROOT / "tests" / "data" / "pt_scheduler_oracle.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **out)
    print(f"wrote {out_path}  ({os.path.getsize(out_path)} bytes, {len(out)} arrays)")

    # Echo a quick fingerprint
    print(
        "primary unipc_sigmas[:3]",
        out["primary_unipc_sigmas"][:3].tolist(),
        "  ...[-3:]",
        out["primary_unipc_sigmas"][-3:].tolist(),
    )
    print(
        "primary unipc_timesteps_int64[:5]",
        out["primary_unipc_timesteps_int64"][:5].tolist(),
        "  ...[-5:]",
        out["primary_unipc_timesteps_int64"][-5:].tolist(),
    )


if __name__ == "__main__":
    main()
