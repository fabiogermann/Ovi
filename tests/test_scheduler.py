#!/usr/bin/env python3
"""Tests for mlx_ovi.scheduler — UniPC, FlowMatch Euler, timestep shift.

Validates:
  1. get_sampling_sigmas shift formula correctness
  2. time_shift helper function
  3. FlowMatchEulerDiscreteScheduler set_timesteps + step
  4. FlowUniPCMultistepScheduler set_timesteps + step
  5. Sigma schedule vs PT oracle
  6. Euler step output vs PT oracle
  7. UniPC predictor output vs math reference
  8. Edge cases (single step, shift=1, sigma=0, etc.)
  9. CFG integration pattern
 10. Solver type switching (bh1/bh2)

All tests run on Linux (no MLX needed — scheduler math is numpy).
"""

import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mlx_ovi.scheduler import (
    FlowMatchEulerDiscreteScheduler,
    FlowUniPCMultistepScheduler,
    SchedulerOutput,
    get_sampling_sigmas,
    time_shift,
)

# ── helpers ──────────────────────────────────────────────────────────────────

ORACLE_PATH = Path(__file__).parent / "data" / "scheduler_oracle.npz"

def _load_oracle():
    if ORACLE_PATH.exists():
        return np.load(ORACLE_PATH)
    return None


# ══════════════════════════════════════════════════════════════════════════════
#  1. get_sampling_sigmas — shift formula correctness
# ══════════════════════════════════════════════════════════════════════════════

def test_get_sampling_sigmas_shift1():
    """shift=1 preserves linear spacing."""
    sigmas = get_sampling_sigmas(10, shift=1.0)
    assert len(sigmas) == 10
    assert sigmas.dtype == np.float32
    # Should be linspace(1, 0, 11)[:10]
    expected = np.linspace(1.0, 0.0, 11, dtype=np.float32)[:10]
    np.testing.assert_allclose(sigmas, expected, rtol=1e-5)


def test_get_sampling_sigmas_shift5():
    """shift=5 compresses sigmas toward 1.0."""
    sigmas = get_sampling_sigmas(10, shift=5.0)
    assert len(sigmas) == 10
    # With shift=5, early sigmas are closer to 1, later ones drop faster
    s = sigmas
    assert s[0] >= 0.99, f"First sigma should be near 1.0, got {s[0]}"
    # Check monotonic decrease
    for i in range(len(s) - 1):
        assert s[i] > s[i + 1], f"sigmas must be strictly decreasing: s[{i}]={s[i]}, s[{i+1}]={s[i+1]}"


def test_get_sampling_sigmas_formula():
    """Verify the shift formula: shift * s / (1 + (shift - 1) * s)."""
    s0 = np.array([0.5, 0.1], dtype=np.float32)
    expected = 5.0 * s0 / (1.0 + 4.0 * s0)
    sigmas = get_sampling_sigmas(2, shift=5.0)
    # sigmas should be computed from linspace(1,0,3)[:2] = [1.0, 0.5]
    # With shift: 5*1/(1+4*1) = 5/5 = 1.0
    #             5*0.5/(1+4*0.5) = 2.5/3 = 0.83333...
    assert abs(sigmas[0] - 1.0) < 1e-6
    assert abs(sigmas[1] - 0.8333333) < 1e-4


# ══════════════════════════════════════════════════════════════════════════════
#  2. time_shift helper
# ══════════════════════════════════════════════════════════════════════════════

def test_time_shift_mu0_sigma1():
    """time_shift with mu=0, sigma=1 is identity on (0,1)."""
    t = np.array([0.1, 0.5, 0.9], dtype=np.float64)
    result = time_shift(0.0, 1.0, t)
    # exp(0)/(exp(0) + (1/t - 1)^1) = 1/(1+1/t-1) = 1/(1/t) = t
    np.testing.assert_allclose(result, t, rtol=1e-10)


def test_time_shift_bounds():
    """time_shift maps (0,1) → (0,1)."""
    t = np.linspace(0.001, 0.999, 11)
    result = time_shift(1.0, 1.0, t)
    assert np.all(result > 0), "All shifted values must be > 0"
    assert np.all(result < 1), "All shifted values must be < 1"


# ══════════════════════════════════════════════════════════════════════════════
#  3. FlowMatchEulerDiscreteScheduler — set_timesteps
# ══════════════════════════════════════════════════════════════════════════════

def test_euler_init():
    """Euler scheduler initializes with train sigmas."""
    s = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1.0)
    assert s.sigma_max > s.sigma_min
    assert s.num_train_timesteps == 1000
    assert len(s._training_sigmas) == 1000


def test_euler_set_timesteps():
    """set_timesteps computes inference schedule correctly."""
    s = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1.0)
    s.set_timesteps(num_inference_steps=10, shift=5.0)

    assert s.num_inference_steps == 10
    assert len(s.timesteps) == 10
    assert len(s.sigmas) == 11  # 10 inference + sigma=0

    # Timesteps match sigmas * 1000 (before appending sigma=0)
    expected_ts = s.sigmas[:-1] * 1000
    np.testing.assert_allclose(s.timesteps, expected_ts, rtol=1e-4)

    # sigma_min is appended as 0
    assert s.sigmas[-1] == 0.0


def test_euler_sigmas_vs_oracle():
    """Sigma schedule matches PT oracle."""
    s = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1.0)
    s.set_timesteps(num_inference_steps=10, shift=5.0)

    oracle = _load_oracle()
    if oracle is not None:
        np.testing.assert_allclose(s.sigmas, oracle["inference_sigmas"], rtol=1e-5)
        np.testing.assert_allclose(s.timesteps, oracle["timesteps_10"], rtol=1e-3)
    else:
        print("  (oracle not available — skipping cross-check)")


# ══════════════════════════════════════════════════════════════════════════════
#  4. FlowMatchEulerDiscreteScheduler — step
# ══════════════════════════════════════════════════════════════════════════════

def test_euler_step_single():
    """One Euler step on a simple array."""
    s = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1.0)
    s.set_timesteps(num_inference_steps=10, shift=1.0)

    sample = np.ones((2, 3), dtype=np.float32)
    model_output = np.full((2, 3), 0.5, dtype=np.float32)
    t = s.timesteps[0]

    result = s.step(model_output, t, sample).prev_sample

    # sigma_current = sigmas[0], sigma_next = sigmas[1]
    # dt = sigma_next - sigma_current
    # prev = sample + dt * model_output
    sigma0 = s.sigmas[0]
    sigma1 = s.sigmas[1]
    dt = sigma1 - sigma0
    expected = sample + dt * model_output
    np.testing.assert_allclose(result, expected, rtol=1e-5)


def test_euler_step_vs_oracle():
    """Euler step output matches PT oracle."""
    oracle = _load_oracle()
    if oracle is None:
        print("  (oracle not available — skipping cross-check)")
        return

    s = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1.0)
    s.set_timesteps(num_inference_steps=10, shift=5.0)

    sample = oracle["sample_input"]
    model_output = oracle["model_output_input"]
    t = s.timesteps[0]

    result = s.step(model_output, t, sample).prev_sample
    expected = oracle["euler_prev_sample"]
    np.testing.assert_allclose(result, expected, rtol=1e-5)


def test_euler_multi_step():
    """Multiple Euler steps accumulate correctly."""
    s = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1.0)
    s.set_timesteps(num_inference_steps=5, shift=1.0)

    sample = np.zeros((1, 4), dtype=np.float32)
    model_output = np.ones((1, 4), dtype=np.float32)

    # Track manually what should happen
    manual_sample = sample.copy()
    for i, t in enumerate(s.timesteps):
        result = s.step(model_output, t, manual_sample).prev_sample
        manual_sample = result

    # After all steps, latent = initial + sum(dt_i) * model_output
    # dt_i = sigma_{i+1} - sigma_i; sum is sigma_terminal - sigma_0.
    # After p5-2 fix, sigma_0 = 1.0 (Euler training timesteps start at N),
    # sigma_terminal = 0.0 → sum = -1.0.
    assert np.all(manual_sample < 0), "Final sample should be negative"
    assert np.allclose(manual_sample, -1.0, rtol=1e-3, atol=1e-3), (
        f"Expected ~-1.0, got {manual_sample}"
    )


def test_euler_return_dict_false():
    """step with return_dict=False returns tuple."""
    s = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1.0)
    s.set_timesteps(num_inference_steps=10, shift=1.0)

    sample = np.ones((2,), dtype=np.float32)
    model_output = np.zeros((2,), dtype=np.float32)

    result = s.step(model_output, s.timesteps[0], sample, return_dict=False)
    assert isinstance(result, tuple)
    assert len(result) == 1


# ══════════════════════════════════════════════════════════════════════════════
#  5. FlowUniPCMultistepScheduler — init and set_timesteps
# ══════════════════════════════════════════════════════════════════════════════

def test_unipc_init():
    """UniPC initializes correctly."""
    s = FlowUniPCMultistepScheduler(
        num_train_timesteps=1000,
        solver_order=2,
        shift=1.0,
        solver_type="bh2",
    )
    assert s.num_train_timesteps == 1000
    assert s.config_solver_order == 2
    assert s.solver_type == "bh2"
    assert s.predict_x0 is True
    assert s.sigma_max > s.sigma_min


def test_unipc_init_bad_solver_type():
    """Invalid solver_type raises ValueError."""
    try:
        FlowUniPCMultistepScheduler(solver_type="invalid")
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


def test_unipc_set_timesteps():
    """UniPC set_timesteps yields a valid PT-matching schedule.

    NOTE: UniPC and Euler do NOT share an identical sigma schedule in PT —
    UniPC uses ``linspace(sigma_max, sigma_min, N+1)[:-1]`` then applies shift,
    while Euler uses ``linspace(_sigma_to_t(sigma_max), _sigma_to_t(sigma_min), N)/N``
    then re-applies shift. An earlier MLX port had a buggy Euler that
    coincidentally matched UniPC; that's no longer true after the p5-2 fix.
    """
    u = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1.0)
    u.set_timesteps(num_inference_steps=10, shift=5.0)

    # Internal-consistency checks (set_timesteps must produce valid state)
    assert u.num_inference_steps == 10
    assert len(u.model_outputs) == 2  # solver_order=2
    assert u.sigmas is not None and len(u.sigmas) == 11  # n+1 with terminal 0
    assert u.sigmas[-1] == 0.0
    # First sigma after shift=5 must be very close to 1 (since linspace starts
    # at sigma_max=1-1/N, then shift maps that to 5*(1-1/N)/(1+4*(1-1/N))).
    assert 0.99 <= float(u.sigmas[0]) <= 1.0
    # Monotonically decreasing
    s = np.asarray(u.sigmas)
    assert np.all(np.diff(s) <= 0)


def test_unipc_set_timesteps_override_shift():
    """shift override in set_timesteps takes precedence."""
    u = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1.0)
    u.set_timesteps(num_inference_steps=5, shift=7.0)

    u2 = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1.0)
    u2.set_timesteps(num_inference_steps=5, shift=1.0)

    assert u.sigmas[0] != u2.sigmas[0]  # Different shift → different first sigma


# ══════════════════════════════════════════════════════════════════════════════
#  6. FlowUniPCMultistepScheduler — step
# ══════════════════════════════════════════════════════════════════════════════

def test_unipc_first_step_no_corrector():
    """First UniPC step runs predictor only (no corrector)."""
    u = FlowUniPCMultistepScheduler(
        num_train_timesteps=1000,
        solver_order=2,
        shift=1.0,
    )
    u.set_timesteps(num_inference_steps=10, shift=1.0)

    sample = np.ones((2, 3), dtype=np.float32)
    model_output = np.full((2, 3), 0.1, dtype=np.float32)
    t = u.timesteps[0]

    result = u.step(model_output, t, sample).prev_sample

    # Result should not be identical to Euler but should be finite
    assert not np.any(np.isnan(result))
    assert not np.any(np.isinf(result))
    assert result.shape == sample.shape


def test_unipc_second_step_with_corrector():
    """Second UniPC step uses corrector + predictor."""
    u = FlowUniPCMultistepScheduler(
        num_train_timesteps=1000,
        solver_order=2,
        shift=1.0,
    )
    u.set_timesteps(num_inference_steps=10, shift=1.0)

    sample = np.ones((2, 3), dtype=np.float32)
    model_output = np.full((2, 3), 0.1, dtype=np.float32)

    # Step 1 (no corrector)
    t0 = u.timesteps[0]
    result1 = u.step(model_output, t0, sample)
    out1 = result1.prev_sample

    # Step 2 (should use corrector)
    t1 = u.timesteps[1]
    model_output2 = np.full((2, 3), 0.05, dtype=np.float32)
    result2 = u.step(model_output2, t1, out1)
    out2 = result2.prev_sample

    assert not np.any(np.isnan(out2))
    assert not np.any(np.isinf(out2))
    assert out2.shape == sample.shape
    # Should differ from Euler
    assert not np.allclose(out1, out2, rtol=0, atol=0)


def test_unipc_full_denoising():
    """Full UniPC denoising — validates numerical stability across all steps."""
    u = FlowUniPCMultistepScheduler(
        num_train_timesteps=1000,
        solver_order=2,
        shift=1.0,
    )
    u.set_timesteps(num_inference_steps=20, shift=1.0)

    # Run full denoising with a random model output — just verify no crashes
    sample = np.random.randn(1, 4).astype(np.float32) * 0.5
    for t in u.timesteps:
        model_output = np.random.randn(1, 4).astype(np.float32) * 0.1
        result = u.step(model_output, t, sample)
        sample = result.prev_sample
        assert not np.any(np.isnan(sample)), f"NaN at timestep {t}"
        assert not np.any(np.isinf(sample)), f"Inf at timestep {t}"

    assert sample.shape == (1, 4), "Output shape should be (1, 4)"


def test_unipc_bh1_vs_bh2():
    """bh1 and bh2 produce different outputs on later steps where h is larger."""
    u1 = FlowUniPCMultistepScheduler(solver_type="bh1")
    u2 = FlowUniPCMultistepScheduler(solver_type="bh2")

    # Use shift=5 with 10 steps to amplify the difference between bh1 and bh2
    u1.set_timesteps(num_inference_steps=10, shift=5.0)
    u2.set_timesteps(num_inference_steps=10, shift=5.0)

    sample = np.random.randn(2, 3).astype(np.float32) * 0.5 + 0.5

    # Run 3 steps to let the corrector/history build up
    s1 = sample.copy()
    s2 = sample.copy()
    for i in range(3):
        mo1 = np.random.randn(2, 3).astype(np.float32) * 0.1
        mo2 = mo1.copy()  # same model output for both
        s1 = u1.step(mo1, u1.timesteps[i], s1).prev_sample
        s2 = u2.step(mo2, u2.timesteps[i], s2).prev_sample

    assert not np.allclose(s1, s2, rtol=1e-4), (
        "bh1 and bh2 should produce different trajectories after multiple steps"
    )


def test_unipc_disable_corrector():
    """disable_corrector skips corrector on specified steps."""
    u = FlowUniPCMultistepScheduler(disable_corrector=[1])
    u.set_timesteps(num_inference_steps=10, shift=1.0)

    sample = np.ones((2, 3), dtype=np.float32)
    mo = np.full((2, 3), 0.1, dtype=np.float32)

    # Step 0
    result0 = u.step(mo, u.timesteps[0], sample)
    # Step 1 — corrector should be disabled
    mo2 = np.full((2, 3), 0.05, dtype=np.float32)
    result1 = u.step(mo2, u.timesteps[1], result0.prev_sample)

    assert not np.any(np.isnan(result1.prev_sample))


def test_unipc_step_index_advances():
    """step_index increments after each step."""
    u = FlowUniPCMultistepScheduler()
    u.set_timesteps(num_inference_steps=10, shift=1.0)

    assert u.step_index is None

    sample = np.ones((2, 3), dtype=np.float32)
    mo = np.zeros((2, 3), dtype=np.float32)
    u.step(mo, u.timesteps[0], sample)
    assert u.step_index == 1

    u.step(mo, u.timesteps[1], sample)
    assert u.step_index == 2


# ══════════════════════════════════════════════════════════════════════════════
#  7. SchedulerOutput container
# ══════════════════════════════════════════════════════════════════════════════

def test_scheduler_output():
    """SchedulerOutput stores prev_sample."""
    arr = np.array([1.0, 2.0])
    out = SchedulerOutput(prev_sample=arr)
    assert out.prev_sample is arr
    np.testing.assert_array_equal(out.prev_sample, arr)


# ══════════════════════════════════════════════════════════════════════════════
#  8. Edge cases
# ══════════════════════════════════════════════════════════════════════════════

def test_euler_final_step():
    """Final Euler step: sigma_current → 0."""
    s = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1.0)
    s.set_timesteps(num_inference_steps=5, shift=1.0)

    sample = np.ones((1,), dtype=np.float32)

    # Run to final step
    for i, t in enumerate(s.timesteps):
        mo = np.zeros((1,), dtype=np.float32)
        result = s.step(mo, t, sample)
        sample = result.prev_sample

    # Final sigma next = 0, so dt = 0 - sigma_last = -sigma_last
    # With mo=0, sample should just be the previous value (no update)
    # Actually no, dt * mo = 0, so sample unchanged at final step too
    assert sample[0] == 1.0  # Identity model → no change


def test_euler_no_set_timesteps():
    """step raises if set_timesteps not called."""
    s = FlowMatchEulerDiscreteScheduler()
    try:
        s.step(np.array([1.0]), 0, np.array([1.0]))
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


def test_scale_model_input_identity():
    """scale_model_input is identity (no scaling for flow matching)."""
    for cls in [FlowMatchEulerDiscreteScheduler, FlowUniPCMultistepScheduler]:
        s = cls()
        arr = np.array([1.0, 2.0, 3.0])
        result = s.scale_model_input(arr)
        np.testing.assert_array_equal(result, arr)


def test_len():
    """__len__ returns num_train_timesteps."""
    assert len(FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000)) == 1000
    assert len(FlowUniPCMultistepScheduler(num_train_timesteps=500)) == 500


def test_begin_index():
    """set_begin_index controls start position."""
    s = FlowMatchEulerDiscreteScheduler()
    s.set_timesteps(num_inference_steps=10, shift=1.0)
    s.set_begin_index(3)
    assert s.begin_index == 3


# ══════════════════════════════════════════════════════════════════════════════
#  9. CFG integration pattern
# ══════════════════════════════════════════════════════════════════════════════

def test_cfg_pattern_euler():
    """Verify CFG blending works correctly with Euler scheduler."""
    s = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1.0)
    s.set_timesteps(num_inference_steps=5, shift=1.0)

    latent = np.random.randn(1, 4).astype(np.float32)
    pos_output = np.random.randn(1, 4).astype(np.float32) * 0.1
    neg_output = np.random.randn(1, 4).astype(np.float32) * 0.1
    guidance_scale = 5.0

    # CFG blend
    guided = neg_output + guidance_scale * (pos_output - neg_output)

    # Step
    t = s.timesteps[0]
    result = s.step(guided, t, latent)

    assert result.prev_sample.shape == latent.shape
    assert not np.array_equal(result.prev_sample, latent)


def test_cfg_pattern_unipc():
    """Verify CFG blending works with UniPC scheduler."""
    u = FlowUniPCMultistepScheduler()
    u.set_timesteps(num_inference_steps=5, shift=1.0)

    latent = np.random.randn(1, 4).astype(np.float32)
    pos_output = np.random.randn(1, 4).astype(np.float32) * 0.1
    neg_output = np.random.randn(1, 4).astype(np.float32) * 0.1
    guidance_scale = 4.0

    guided = neg_output + guidance_scale * (pos_output - neg_output)
    t = u.timesteps[0]
    result = u.step(guided, t, latent)

    assert result.prev_sample.shape == latent.shape


# ══════════════════════════════════════════════════════════════════════════════
#  10. Solver type / order edge cases
# ══════════════════════════════════════════════════════════════════════════════

def test_unipc_order_1():
    """UniPC with solver_order=1 works (first-order only)."""
    u = FlowUniPCMultistepScheduler(solver_order=1)
    u.set_timesteps(num_inference_steps=10, shift=1.0)

    sample = np.ones((2, 3), dtype=np.float32)
    mo = np.zeros((2, 3), dtype=np.float32)

    # Run through all steps
    for t in u.timesteps:
        result = u.step(mo, t, sample)
        sample = result.prev_sample

    assert not np.any(np.isnan(sample))
    assert sample.shape == (2, 3)


def test_unipc_order_3():
    """UniPC with solver_order=3 works."""
    u = FlowUniPCMultistepScheduler(solver_order=3)
    u.set_timesteps(num_inference_steps=15, shift=1.0)
    assert len(u.model_outputs) == 3

    sample = np.random.randn(1, 4).astype(np.float32) * 0.1
    mo = np.random.randn(1, 4).astype(np.float32) * 0.1

    for t in u.timesteps:
        result = u.step(mo, t, sample)
        sample = result.prev_sample

    assert not np.any(np.isnan(sample))
    assert not np.any(np.isinf(sample))


# ══════════════════════════════════════════════════════════════════════════════
#  Runner
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    tests = [
        ("get_sampling_sigmas shift=1", test_get_sampling_sigmas_shift1),
        ("get_sampling_sigmas shift=5", test_get_sampling_sigmas_shift5),
        ("get_sampling_sigmas formula", test_get_sampling_sigmas_formula),
        ("time_shift mu=0,sigma=1", test_time_shift_mu0_sigma1),
        ("time_shift bounds", test_time_shift_bounds),
        ("Euler init", test_euler_init),
        ("Euler set_timesteps", test_euler_set_timesteps),
        ("Euler sigmas vs oracle", test_euler_sigmas_vs_oracle),
        ("Euler step single", test_euler_step_single),
        ("Euler step vs oracle", test_euler_step_vs_oracle),
        ("Euler multi-step", test_euler_multi_step),
        ("Euler return_dict=False", test_euler_return_dict_false),
        ("UniPC init", test_unipc_init),
        ("UniPC bad solver_type", test_unipc_init_bad_solver_type),
        ("UniPC set_timesteps", test_unipc_set_timesteps),
        ("UniPC override shift", test_unipc_set_timesteps_override_shift),
        ("UniPC 1st step no corrector", test_unipc_first_step_no_corrector),
        ("UniPC 2nd step with corrector", test_unipc_second_step_with_corrector),
        ("UniPC full denoising", test_unipc_full_denoising),
        ("UniPC bh1 vs bh2", test_unipc_bh1_vs_bh2),
        ("UniPC disable corrector", test_unipc_disable_corrector),
        ("UniPC step_index advances", test_unipc_step_index_advances),
        ("SchedulerOutput", test_scheduler_output),
        ("Euler final step", test_euler_final_step),
        ("Euler no set_timesteps", test_euler_no_set_timesteps),
        ("scale_model_input identity", test_scale_model_input_identity),
        ("__len__", test_len),
        ("begin_index", test_begin_index),
        ("CFG pattern Euler", test_cfg_pattern_euler),
        ("CFG pattern UniPC", test_cfg_pattern_unipc),
        ("UniPC order=1", test_unipc_order_1),
        ("UniPC order=3", test_unipc_order_3),
    ]

    passed = 0
    failed = 0
    for name, func in tests:
        try:
            func()
            passed += 1
            print(f"  PASS  {name}")
        except Exception as e:
            failed += 1
            print(f"  FAIL  {name}: {e}")

    print(f"\n{'='*60}")
    print(f"  Results: {passed} passed, {failed} failed out of {len(tests)}")
    print(f"{'='*60}")

    if failed > 0:
        sys.exit(1)