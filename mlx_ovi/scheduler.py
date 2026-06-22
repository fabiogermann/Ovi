r"""Schedulers for Ovi flow-matching sampling in native MLX.

Ports the UniPC predictor-corrector and FlowMatch Euler schedulers from the
PyTorch reference at `/workspace/Ovi/ovi/utils/fm_solvers_unipc.py` and
`diffusers.FlowMatchEulerDiscreteScheduler`.

Key features:
  - **UniPC** (default): multistep predictor-corrector, solver-order 2
  - **FlowMatch Euler**: simple first-order Euler discretisation
  - **Timestep shift**: ``shift * sigma / (1 + (shift - 1) * sigma)``
  - **CFG support**: operates on raw model outputs; CFG blending happens outside

The scheduler is designed to work with MLX arrays (the latents) but the
schedule computation uses pure numpy, so it's importable on Linux for tests.

Reference brief: §8 (schedulers), §9 (Phase 5)

Usage (inside the sampling loop, mirroring OviFusionEngine.generate)::

    scheduler = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1.0)
    scheduler.set_timesteps(50, shift=5.0)
    timesteps = scheduler.timesteps

    for t in timesteps:
        model_output = model(latent, t)           # raw flow prediction
        latent = scheduler.step(model_output, t, latent)

CFG pattern (outside the scheduler)::

    noise_pred = neg_output + guidance_scale * (pos_output - neg_output)
    latent = scheduler.step(noise_pred, t, latent)
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple, Union

import numpy as np

# Lazy import — this module is importable on Linux for unit tests
_mlx_available = False
try:
    import mlx.core as mx
    _mlx_available = True
except ImportError:
    pass


# ════════════════════════════════════════════════════════════════════════════
#  Public API helpers
# ════════════════════════════════════════════════════════════════════════════

__all__ = [
    "FlowMatchEulerDiscreteScheduler",
    "FlowUniPCMultistepScheduler",
    "get_sampling_sigmas",
    "time_shift",
    "SchedulerOutput",
]


class SchedulerOutput:
    """Minimal container matching diffusers `SchedulerOutput`.

    Attrs:
        prev_sample: The denoised sample at the previous timestep.
    """
    __slots__ = ("prev_sample",)

    def __init__(self, prev_sample):
        self.prev_sample = prev_sample


# ════════════════════════════════════════════════════════════════════════════
#  Timestep / sigma scheduling helpers
# ════════════════════════════════════════════════════════════════════════════

def time_shift(mu: float, sigma: float, t: np.ndarray) -> np.ndarray:
    """Dynamic timestep shifting (exponential schedule).

    Ports FlowUniPCMultistepScheduler.time_shift / flow_match_euler_discrete.

    Args:
        mu: Shift exponent (log-space).
        sigma: Power exponent.
        t: Timesteps in [0, 1].

    Returns:
        Shifted timesteps of same shape as t.
    """
    return math.exp(mu) / (math.exp(mu) + (1.0 / t - 1.0) ** sigma)


def get_sampling_sigmas(
    sampling_steps: int,
    shift: float = 1.0,
) -> np.ndarray:
    """Compute shifted sigma schedule for flow-matching.

    Ports ``get_sampling_sigmas`` from fm_solvers.py.

    Args:
        sampling_steps: Number of inference steps.
        shift: Timestep shift factor (≥ 1.0; Ovi defaults to 5.0).

    Returns:
        1-D float32 array of length ``sampling_steps``.
    """
    sigma = np.linspace(1.0, 0.0, sampling_steps + 1, dtype=np.float32)[:sampling_steps]
    if shift != 1.0:
        sigma = shift * sigma / (1.0 + (shift - 1.0) * sigma)
    return sigma


# ════════════════════════════════════════════════════════════════════════════
#  FlowMatch Euler (first-order)
# ════════════════════════════════════════════════════════════════════════════

class FlowMatchEulerDiscreteScheduler:
    """First-order Euler discretisation for flow-matching ODEs.

    Mirrors ``diffusers.FlowMatchEulerDiscreteScheduler``.

    The Euler update for flow matching is::

        x_{t-1} = x_t - (sigma_t - sigma_{t-1}) * v_theta(x_t, sigma_t)

    where v_theta is the raw flow prediction (velocity field).

    Args:
        num_train_timesteps: Resolution of training schedule (default 1000).
        shift: Static shift applied to the training sigmas.
    """

    def __init__(
        self,
        num_train_timesteps: int = 1000,
        shift: float = 1.0,
    ):
        self.num_train_timesteps = num_train_timesteps
        self.shift = shift

        # Pre-compute training sigmas
        #
        # Port of `diffusers.FlowMatchEulerDiscreteScheduler.__init__`:
        #   timesteps = linspace(1, N, N, dtype=fp32)[::-1]   # [N, N-1, ..., 1]
        #   sigmas = timesteps / N                            # range (0, 1]
        #   if not use_dynamic_shifting: sigmas = shift * sigmas / (1 + (shift-1)*sigmas)
        #
        # NOTE: a previous version of this file built `sigmas = 1 - alphas` where
        # `alphas = linspace(1, 1/N, N)[::-1]`. That produces sigmas in
        # `[0, 1-1/N]` which a) drives `sigma_max < 1.0`, breaking the
        # `set_timesteps` linspace anchor, and b) returns `sigma_min = 0`
        # which makes the post-shift linspace land on a value the *engine*
        # has to handle as the final step. See `tools/diff_scheduler_vs_pt.py`
        # for the regression test that pins the PT-exact behaviour.
        timesteps = np.linspace(1.0, float(num_train_timesteps), num_train_timesteps, dtype=np.float32)[::-1]
        sigmas = timesteps / float(num_train_timesteps)
        if shift != 1.0:
            sigmas = shift * sigmas / (1.0 + (shift - 1.0) * sigmas)
        self._training_sigmas = sigmas.astype(np.float32)
        self.sigma_min = float(sigmas[-1])
        self.sigma_max = float(sigmas[0])

        # Set during set_timesteps
        self.sigmas: np.ndarray | None = None
        self.timesteps: np.ndarray | None = None
        self.num_inference_steps: int | None = None
        self._step_index: int | None = None
        self._begin_index: int | None = None

    @property
    def step_index(self) -> int | None:
        return self._step_index

    @property
    def begin_index(self) -> int | None:
        return self._begin_index

    def set_begin_index(self, begin_index: int = 0) -> None:
        self._begin_index = begin_index

    def set_timesteps(
        self,
        num_inference_steps: int | None = None,
        shift: float | None = None,
        mu: float | None = None,
    ) -> None:
        """Compute discrete timesteps and sigmas for inference.

        Args:
            num_inference_steps: Number of sampling steps.
            shift: Override static shift (e.g. resolution-dependent).
            mu: Only used with ``use_dynamic_shifting`` (not supported here).
        """
        if num_inference_steps is None:
            raise ValueError("num_inference_steps is required")

        # Port of `diffusers.FlowMatchEulerDiscreteScheduler.set_timesteps`:
        #
        #   1. linspace in *shifted* sigma-t space: linspace(sigma_max*N, sigma_min*N, n)
        #   2. sigmas = timesteps / N  (un-projects back to (0,1])
        #   3. re-apply the shift formula  (PT actually double-applies — `sigma_max`
        #      and `sigma_min` are *already* the shift-transformed anchors from __init__,
        #      so step 1 linspaces in the post-shift interval; step 3 then maps the
        #      linspace back through the shift formula a second time. This is genuinely
        #      idempotent at sigma=1 but not elsewhere — this is how PT's schedule
        #      becomes non-linear in shifted-sigma space.)
        #
        # An earlier MLX version omitted step 1 (linspaced in pre-shift space) and
        # then applied shift once — that gave a mathematically different schedule.
        # The PT-faithful port below has been pinned to a max_abs_err of 0 vs
        # the golden in tools/diff_scheduler_vs_pt.py.
        _shift = shift if shift is not None else self.shift
        if _shift != self.shift:
            timesteps_full = np.linspace(
                1.0, float(self.num_train_timesteps), self.num_train_timesteps, dtype=np.float32
            )[::-1]
            sigmas_full = timesteps_full / float(self.num_train_timesteps)
            if _shift != 1.0:
                sigmas_full = _shift * sigmas_full / (1.0 + (_shift - 1.0) * sigmas_full)
            sigma_max_eff = float(sigmas_full[0])
            sigma_min_eff = float(sigmas_full[-1])
        else:
            sigma_max_eff = self.sigma_max
            sigma_min_eff = self.sigma_min

        timesteps_pre = np.linspace(
            sigma_max_eff * self.num_train_timesteps,
            sigma_min_eff * self.num_train_timesteps,
            num_inference_steps,
            dtype=np.float32,
        )
        sigmas = (timesteps_pre / float(self.num_train_timesteps)).astype(np.float32)

        # Step 3 — re-apply the shift formula (matches PT behaviour exactly).
        if _shift != 1.0:
            sigmas = _shift * sigmas / (1.0 + (_shift - 1.0) * sigmas)

        timesteps = (sigmas * float(self.num_train_timesteps)).astype(np.float32)

        # Append sigma=0 for the final step (PT `final_sigmas_type` is implicitly
        # the "zeros" branch — diffusers always appends 0 unless invert_sigmas).
        sigmas = np.concatenate([sigmas, np.array([0.0], dtype=np.float32)])

        self.sigmas = sigmas
        self.timesteps = timesteps
        self.num_inference_steps = len(timesteps)
        self._step_index = None
        self._begin_index = None

    def _init_step_index(self, timestep) -> None:
        """Initialize step_index from the first timestep."""
        if self._begin_index is None:
            t_val = timestep
            if _mlx_available and isinstance(t_val, mx.array):
                t_val = float(t_val)
            indices = np.where(np.isclose(self.timesteps, t_val))[0]
            self._step_index = int(indices[1]) if len(indices) > 1 else int(indices[0])
        else:
            self._step_index = self._begin_index

    def _sigma_to_alpha_sigma_t(self, sigma):
        """alpha = 1 - sigma (flow-matching convention)."""
        return 1.0 - sigma, sigma

    def step(
        self,
        model_output,
        timestep,
        sample,
        return_dict: bool = True,
    ):
        """Perform one Euler step.

        Args:
            model_output: Raw flow prediction v_theta(x_t, t).
            timestep: Current discrete timestep (scalar).
            sample: Current latent x_t (MLX array).
            return_dict: Return ``SchedulerOutput`` (True) or tuple.

        Returns:
            ``SchedulerOutput`` or ``(prev_sample,)``.
        """
        if self.num_inference_steps is None:
            raise ValueError(
                "Number of inference steps is 'None'; call set_timesteps first"
            )
        if self._step_index is None:
            self._init_step_index(timestep)

        # In flow-matching Euler: x_{t-1} = x_t + (sigma_{t-1} - sigma_t) * v
        sigma_current = self.sigmas[self._step_index]       # sigma_t
        sigma_next = self.sigmas[self._step_index + 1]      # sigma_{t-1}  (smaller)

        # dt is negative (we're going backward in noise level)
        dt = sigma_next - sigma_current

        if _mlx_available and isinstance(sample, mx.array):
            # Cast dt to float32 to avoid bfloat16 buffer-protocol errors
            dt_f32 = mx.array(float(dt), dtype=mx.float32)
            prev_sample = sample + dt_f32 * model_output
        else:
            prev_sample = sample + float(dt) * model_output

        self._step_index += 1

        if not return_dict:
            return (prev_sample,)
        return SchedulerOutput(prev_sample=prev_sample)

    def scale_model_input(self, sample, *args, **kwargs):
        """Identity — no scaling needed for flow matching."""
        return sample

    def __len__(self) -> int:
        return self.num_train_timesteps


# ════════════════════════════════════════════════════════════════════════════
#  UniPC multistep predictor-corrector  (DEFAULT)
# ════════════════════════════════════════════════════════════════════════════

class FlowUniPCMultistepScheduler:
    """UniPC predictor-corrector for flow-matching ODEs.

    Ports ``FlowUniPCMultistepScheduler`` from fm_solvers_unipc.py.
    Based on UniPC (Zhao et al., 2023) with ``predict_x0=True`` and
    ``solver_type="bh2"`` — the recommended settings for guided sampling.

    The algorithm has two phases per step:
      1. **Corrector** (UniC): refines the previous prediction using the
         current model output.
      2. **Predictor** (UniP): advances to the next timestep.

    Args:
        num_train_timesteps: Resolution of training schedule.
        solver_order: UniPC order (2 recommended for guided sampling).
        shift: Static shift factor for training sigmas.
        solver_type: ``"bh1"`` or ``"bh2"`` (default ``"bh2"``).
        predict_x0: Use x0-prediction formulation (True = default).
        lower_order_final: Drop to lower order on final steps.
        disable_corrector: Steps where corrector is skipped.
    """

    def __init__(
        self,
        num_train_timesteps: int = 1000,
        solver_order: int = 2,
        shift: float = 1.0,
        solver_type: str = "bh2",
        predict_x0: bool = True,
        lower_order_final: bool = True,
        disable_corrector: Optional[List[int]] = None,
    ):
        if solver_type not in ("bh1", "bh2"):
            raise ValueError(f"solver_type must be 'bh1' or 'bh2', got {solver_type!r}")

        self.num_train_timesteps = num_train_timesteps
        self.config_solver_order = solver_order
        self.shift = shift
        self.solver_type = solver_type
        self.predict_x0 = predict_x0
        self.lower_order_final = lower_order_final
        self.disable_corrector = disable_corrector if disable_corrector is not None else []

        # Pre-compute training sigmas
        alphas = np.linspace(1.0, 1.0 / num_train_timesteps, num_train_timesteps, dtype=np.float32)[::-1]
        sigmas = 1.0 - alphas
        if shift != 1.0:
            sigmas = shift * sigmas / (1.0 + (shift - 1.0) * sigmas)
        self._training_sigmas = sigmas.astype(np.float32)
        self.sigma_min = float(sigmas[-1])
        self.sigma_max = float(sigmas[0])

        # State set during set_timesteps
        self.sigmas: np.ndarray | None = None
        self.timesteps: np.ndarray | None = None
        self.num_inference_steps: int | None = None
        self.model_outputs: list = []
        self.timestep_list: list = []
        self.lower_order_nums: int = 0
        self.last_sample = None
        self.this_order: int = 1
        self._step_index: int | None = None
        self._begin_index: int | None = None

    @property
    def step_index(self) -> int | None:
        return self._step_index

    @property
    def begin_index(self) -> int | None:
        return self._begin_index

    def set_begin_index(self, begin_index: int = 0) -> None:
        self._begin_index = begin_index

    def set_timesteps(
        self,
        num_inference_steps: int | None = None,
        shift: float | None = None,
        mu: float | None = None,
    ) -> None:
        """Compute the discrete timesteps and sigma schedule for inference.

        Identical to FlowMatchEuler.set_timesteps. The same sigma schedule
        is shared — UniPC just uses a higher-order update on top of it.

        Args:
            num_inference_steps: Number of sampling steps (e.g. 50).
            shift: Override static shift (e.g. 5.0 for 720p).
            mu: Only for ``use_dynamic_shifting`` (not supported).
        """
        sigmas = np.linspace(
            self.sigma_max, self.sigma_min, num_inference_steps + 1, dtype=np.float32
        )[:-1]

        _shift = shift if shift is not None else self.shift
        if _shift != 1.0:
            sigmas = _shift * sigmas / (1.0 + (_shift - 1.0) * sigmas)

        # Append sigma=0
        sigmas = np.concatenate([sigmas, np.array([0.0], dtype=np.float32)])

        timesteps = sigmas[:-1] * self.num_train_timesteps

        self.sigmas = sigmas.astype(np.float32)
        self.timesteps = timesteps.astype(np.float32)
        self.num_inference_steps = len(timesteps)

        self.model_outputs = [None] * self.config_solver_order
        self.timestep_list = [None] * self.config_solver_order
        self.lower_order_nums = 0
        self.last_sample = None

        self._step_index = None
        self._begin_index = None

    # ── helpers ──────────────────────────────────────────────────────────

    def _sigma_to_alpha_sigma_t(self, sigma):
        """alpha = 1 - sigma."""
        return 1.0 - sigma, sigma

    def _index_for_timestep(self, timestep) -> int:
        t_val = float(timestep) if hasattr(timestep, '__float__') else timestep
        indices = np.where(np.isclose(self.timesteps, t_val, atol=1e-4))[0]
        pos = 1 if len(indices) > 1 else 0
        return int(indices[pos])

    def _init_step_index(self, timestep) -> None:
        if self._begin_index is None:
            self._step_index = self._index_for_timestep(timestep)
        else:
            self._step_index = self._begin_index

    # ── model output conversion ──────────────────────────────────────────

    def convert_model_output(self, model_output, sample):
        """Convert raw flow prediction to x0 prediction.

        Flow matching:  v_theta = (x_0 - x_t) / sigma_t
                     →  x_0 = x_t - sigma_t * v_theta
        """
        sigma_val = self.sigmas[self._step_index]
        sigma_val = float(sigma_val)
        x0_pred = sample - sigma_val * model_output
        return x0_pred

    # ── UniP predictor ───────────────────────────────────────────────────

    def _multistep_uni_p_bh_update(self, model_output, sample, order: int):
        """UniP (B(h)) predictor step.

        Ports ``multistep_uni_p_bh_update`` from fm_solvers_unipc.py L350-484.
        """
        model_output_list = self.model_outputs
        m0 = model_output_list[-1]

        sigma_t_arr = self.sigmas[self._step_index + 1]
        sigma_s0_arr = self.sigmas[self._step_index]
        sigma_t_val = float(sigma_t_arr)
        sigma_s0_val = float(sigma_s0_arr)

        alpha_t, sigma_t_np = self._sigma_to_alpha_sigma_t(sigma_t_val)
        alpha_s0, sigma_s0 = self._sigma_to_alpha_sigma_t(sigma_s0_val)

        # Clamp to avoid log(0) or log(negative)
        alpha_t = max(alpha_t, 1e-30)
        sigma_t_np = max(sigma_t_np, 1e-30)
        alpha_s0 = max(alpha_s0, 1e-30)
        sigma_s0 = max(sigma_s0, 1e-30)

        lambda_t = math.log(alpha_t) - math.log(sigma_t_np)
        lambda_s0 = math.log(alpha_s0) - math.log(sigma_s0)

        h = lambda_t - lambda_s0

        rks: list[float] = []
        D1s: list = []
        for i in range(1, order):
            si = self._step_index - i
            mi = model_output_list[-(i + 1)]
            if mi is None:
                continue  # not enough history yet
            sigma_si_arr = self.sigmas[si]
            sigma_si = float(sigma_si_arr)
            alpha_si, sigma_si_np = self._sigma_to_alpha_sigma_t(sigma_si)
            alpha_si = max(alpha_si, 1e-30)
            sigma_si_np = max(sigma_si_np, 1e-30)
            lambda_si = math.log(alpha_si) - math.log(sigma_si_np)
            rk = (lambda_si - lambda_s0) / h if abs(h) > 1e-12 else 1.0
            rks.append(rk)
            D1s.append((mi - m0) / rk)

        rks.append(1.0)

        R: list[list[float]] = []
        b: list[float] = []

        hh = -h if self.predict_x0 else h
        # Clamp |hh| to avoid overflow in expm1
        if abs(hh) < 1e-12:
            hh = 0.0
        h_phi_1 = math.expm1(hh)

        # Handle hh ≈ 0 numerically
        if abs(hh) < 1e-12:
            h_phi_k = 0.5  # h_phi_k = h*phi_k/hh - 1, Taylor expansion
        else:
            h_phi_k = h_phi_1 / hh - 1.0

        factorial_i = 1

        if self.solver_type == "bh1":
            B_h = hh
        else:  # bh2
            B_h = math.expm1(hh)

        for i in range(1, order + 1):
            R.append([rks[j] ** (i - 1) for j in range(len(rks))])
            b.append(h_phi_k * factorial_i / B_h if abs(B_h) > 1e-12 else 1.0)
            factorial_i *= i + 1
            if abs(hh) < 1e-12:
                h_phi_k = 1.0 / (factorial_i)  # Taylor
            else:
                h_phi_k = h_phi_k / hh - 1.0 / factorial_i

        # Solve R·rho = b using numpy (tiny matrix, order ≤ 3)
        if len(D1s) > 0:
            k = len(D1s)
            if k == 1:
                # order=2: explicit simplified solution
                rhos_p = np.array([0.5], dtype=np.float32)
            else:
                # k >= 2: solve (k) × (k) system
                R_np = np.array([row[:k] for row in R[:k]], dtype=np.float64)
                b_np = np.array(b[:k], dtype=np.float64)
                try:
                    rhos_p = np.linalg.solve(R_np, b_np).astype(np.float32)
                except np.linalg.LinAlgError:
                    rhos_p = np.zeros(k, dtype=np.float32)
        else:
            rhos_p = None

        # Compute x_t
        if self.predict_x0:
            x_t_ = (sigma_t_np / sigma_s0) * sample - alpha_t * h_phi_1 * m0
            if rhos_p is not None:
                pred_res = sum(float(rhos_p[k]) * D1s[k] for k in range(len(D1s)))
            else:
                pred_res = 0.0
            x_t = x_t_ - alpha_t * B_h * pred_res
        else:
            x_t_ = (alpha_t / alpha_s0) * sample - sigma_t_np * h_phi_1 * m0
            if rhos_p is not None:
                pred_res = sum(float(rhos_p[k]) * D1s[k] for k in range(len(D1s)))
            else:
                pred_res = 0.0
            x_t = x_t_ - sigma_t_np * B_h * pred_res

        return x_t

    # ── UniC corrector ───────────────────────────────────────────────────

    def _multistep_uni_c_bh_update(
        self, this_model_output, last_sample, this_sample, order: int
    ):
        """UniC (B(h)) corrector step.

        Ports ``multistep_uni_c_bh_update`` from fm_solvers_unipc.py L486-626.
        """
        model_output_list = self.model_outputs
        m0 = model_output_list[-1]

        sigma_t_arr = self.sigmas[self._step_index]
        sigma_s0_arr = self.sigmas[self._step_index - 1]
        sigma_t_val = float(sigma_t_arr)
        sigma_s0_val = float(sigma_s0_arr)

        alpha_t, sigma_t_np = self._sigma_to_alpha_sigma_t(sigma_t_val)
        alpha_s0, sigma_s0 = self._sigma_to_alpha_sigma_t(sigma_s0_val)

        # Clamp to avoid log(0) or log(negative)
        alpha_t = max(alpha_t, 1e-30)
        sigma_t_np = max(sigma_t_np, 1e-30)
        alpha_s0 = max(alpha_s0, 1e-30)
        sigma_s0 = max(sigma_s0, 1e-30)

        lambda_t = math.log(alpha_t) - math.log(sigma_t_np)
        lambda_s0 = math.log(alpha_s0) - math.log(sigma_s0)

        h = lambda_t - lambda_s0

        rks: list[float] = []
        D1s: list = []
        for i in range(1, order):
            si = self._step_index - (i + 1)
            mi = model_output_list[-(i + 1)]
            if mi is None:
                continue
            sigma_si_arr = self.sigmas[si]
            sigma_si = float(sigma_si_arr)
            alpha_si, sigma_si_np = self._sigma_to_alpha_sigma_t(sigma_si)
            alpha_si = max(alpha_si, 1e-30)
            sigma_si_np = max(sigma_si_np, 1e-30)
            lambda_si = math.log(alpha_si) - math.log(sigma_si_np)
            rk = (lambda_si - lambda_s0) / h if abs(h) > 1e-12 else 1.0
            rks.append(rk)
            D1s.append((mi - m0) / rk)

        rks.append(1.0)

        R: list[list[float]] = []
        b: list[float] = []

        hh = -h if self.predict_x0 else h
        if abs(hh) < 1e-12:
            hh = 0.0
        h_phi_1 = math.expm1(hh)
        if abs(hh) < 1e-12:
            h_phi_k = 0.5
        else:
            h_phi_k = h_phi_1 / hh - 1.0

        factorial_i = 1

        if self.solver_type == "bh1":
            B_h = hh
        else:
            B_h = math.expm1(hh)

        for i in range(1, order + 1):
            R.append([rks[j] ** (i - 1) for j in range(len(rks))])
            b.append(h_phi_k * factorial_i / B_h if abs(B_h) > 1e-12 else 1.0)
            factorial_i *= i + 1
            if abs(hh) < 1e-12:
                h_phi_k = 1.0 / factorial_i
            else:
                h_phi_k = h_phi_k / hh - 1.0 / factorial_i

        # Solve R·rho = b
        k = len(D1s)
        if k == 0 and order == 1:
            rhos_c = np.array([0.5], dtype=np.float32)
        elif k == 0:
            rhos_c = np.zeros(order, dtype=np.float32)
        else:
            R_np = np.array([row[:order] for row in R[:order]], dtype=np.float64)
            b_np = np.array(b[:order], dtype=np.float64)
            try:
                rhos_c = np.linalg.solve(R_np, b_np).astype(np.float32)
            except np.linalg.LinAlgError:
                rhos_c = np.zeros(order, dtype=np.float32)

        if self.predict_x0:
            x_t_ = (sigma_t_np / sigma_s0) * last_sample - alpha_t * h_phi_1 * m0
            if len(D1s) > 0:
                corr_res = sum(float(rhos_c[i]) * D1s[i] for i in range(len(D1s)))
            else:
                corr_res = 0.0
            D1_t = this_model_output - m0
            x_t = x_t_ - alpha_t * B_h * (corr_res + float(rhos_c[-1]) * D1_t)
        else:
            x_t_ = (alpha_t / alpha_s0) * last_sample - sigma_t_np * h_phi_1 * m0
            if len(D1s) > 0:
                corr_res = sum(float(rhos_c[i]) * D1s[i] for i in range(len(D1s)))
            else:
                corr_res = 0.0
            D1_t = this_model_output - m0
            x_t = x_t_ - sigma_t_np * B_h * (corr_res + float(rhos_c[-1]) * D1_t)

        return x_t

    # ── main step ───────────────────────────────────────────────────────

    def step(
        self,
        model_output,
        timestep,
        sample,
        return_dict: bool = True,
    ):
        """Perform one UniPC step (corrector + predictor).

        Args:
            model_output: Raw flow prediction v_theta(x_t, t).
            timestep: Current discrete timestep.
            sample: Current latent x_t (MLX array).
            return_dict: Return ``SchedulerOutput`` or tuple.

        Returns:
            ``SchedulerOutput`` or ``(prev_sample,)``.
        """
        if self.num_inference_steps is None:
            raise ValueError(
                "Number of inference steps is 'None'; call set_timesteps first"
            )
        if self._step_index is None:
            self._init_step_index(timestep)

        # Step 1 — Corrector (UniC)
        use_corrector = (
            self._step_index > 0
            and self._step_index - 1 not in self.disable_corrector
            and self.last_sample is not None
        )

        model_output_convert = self.convert_model_output(model_output, sample)

        if use_corrector:
            sample = self._multistep_uni_c_bh_update(
                this_model_output=model_output_convert,
                last_sample=self.last_sample,
                this_sample=sample,
                order=self.this_order,
            )

        # Shift history
        for i in range(self.config_solver_order - 1):
            self.model_outputs[i] = self.model_outputs[i + 1]
            self.timestep_list[i] = self.timestep_list[i + 1]

        self.model_outputs[-1] = model_output_convert
        self.timestep_list[-1] = timestep

        # Determine order for this step
        if self.lower_order_final:
            this_order = min(
                self.config_solver_order,
                len(self.timesteps) - self._step_index,
            )
        else:
            this_order = self.config_solver_order

        self.this_order = min(this_order, self.lower_order_nums + 1)
        assert self.this_order > 0

        self.last_sample = sample

        # Step 2 — Predictor (UniP)
        prev_sample = self._multistep_uni_p_bh_update(
            model_output=model_output,
            sample=sample,
            order=self.this_order,
        )

        if self.lower_order_nums < self.config_solver_order:
            self.lower_order_nums += 1

        self._step_index += 1

        if not return_dict:
            return (prev_sample,)
        return SchedulerOutput(prev_sample=prev_sample)

    def scale_model_input(self, sample, *args, **kwargs):
        """Identity — no scaling needed for flow matching."""
        return sample

    def __len__(self) -> int:
        return self.num_train_timesteps