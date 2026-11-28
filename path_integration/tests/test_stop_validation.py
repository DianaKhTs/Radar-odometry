"""Causal stationary training, bias observability and tilt-only correction."""

import json
from pathlib import Path

import numpy as np

from dsp_project.gyro_calibration import integrate_gyro
from dsp_project.stop_validation import correct_after_stop, first_stop_estimate, stop_windows

CFG = json.loads(Path("configs/msc_stop_validation.json").read_text())


def known_stop():
    t = np.arange(0, 25, 0.005)
    accel = np.tile([0.0, 0.0, 9.80665], (len(t), 1))
    bias = np.array([0.0002, 0.001, 0.0004])
    gyro = np.tile(bias, (len(t), 1))
    rt = np.arange(0, 25, 1 / 15)
    velocity = np.zeros((len(rt), 3))
    windows = stop_windows(t, accel, gyro, rt, velocity, 0.0, CFG["detection"])
    return t, accel, gyro, rt, velocity, windows, bias


def test_first_stop_uses_only_past_and_separates_parallel_bias():
    t, a, g, rt, v, windows, bias = known_stop()
    estimate = first_stop_estimate(t, a, g, windows, CFG)
    assert estimate["end"] == 10
    np.testing.assert_allclose(estimate["full_bias_rad_s"], bias, atol=1e-15)
    np.testing.assert_allclose(estimate["perp_bias_rad_s"], [bias[0], bias[1], 0], atol=1e-15)
    poisoned_a = a.copy()
    poisoned_g = g.copy()
    poisoned_a[t > 10] = 1e5
    poisoned_g[t > 10] = 1e3
    poisoned_windows = stop_windows(t, poisoned_a, poisoned_g, rt, v, 0.0, CFG["detection"])
    again = first_stop_estimate(t, poisoned_a, poisoned_g, poisoned_windows, CFG)
    assert estimate == again
    # Arrival of future timestamps cannot alter a decision at confirmation.
    past_t = t <= 10
    past_r = rt <= 10
    causal_windows = stop_windows(
        t[past_t], a[past_t], g[past_t], rt[past_r], v[past_r], 0.0, CFG["detection"]
    )
    assert estimate == first_stop_estimate(t[past_t], a[past_t], g[past_t], causal_windows, CFG)
    assert np.linalg.eigvalsh(estimate["gyro_mean_covariance"]).min() > 0


def test_correction_preserves_prefix_and_aligns_stationary_gravity():
    t, a, g, rt, v, windows, bias = known_stop()
    estimate = first_stop_estimate(t, a, g, windows, CFG)
    base = integrate_gyro(t, g, np.zeros(3))
    q, h, e = correct_after_stop(t, g, base, estimate, "perp_bias_tilt_fullgain", CFG)
    i = e["activation_index"]
    np.testing.assert_array_equal(q.as_quat()[:i], base.as_quat()[:i])
    np.testing.assert_allclose(
        q[i:].apply([0.0, 0.0, 1.0]), np.tile([0, 0, 1.0], (len(t) - i, 1)), atol=1e-12
    )
    np.testing.assert_allclose(h[i:], np.tile([bias[0], bias[1], 0], (len(t) - i, 1)))


def test_moving_radar_and_stale_data_cannot_certify_stop():
    t, a, g, rt, v, windows, bias = known_stop()
    moving = v.copy()
    moving[:, 0] = 2
    w = stop_windows(t, a, g, rt, moving, 0.0, CFG["detection"])
    assert first_stop_estimate(t, a, g, w, CFG) is None


def test_radar_gyro_stop_estimates_only_full_bias():
    t, a, g, rt, v, _, bias = known_stop()
    a[:] = [0.0, 0.0, 15.0]
    cfg = CFG["detection"]
    assert first_stop_estimate(t, a, g, stop_windows(t, a, g, rt, v, 0, cfg), CFG) is None
    estimate = first_stop_estimate(t, None, g, stop_windows(t, None, g, rt, v, 0, cfg), CFG)
    assert estimate["end"] == 10
    np.testing.assert_allclose(estimate["full_bias_rad_s"], bias, atol=1e-15)
    assert "force_mean_m_s2" not in estimate
    v[:, 0] = 0.3
    assert first_stop_estimate(t, None, g, stop_windows(t, None, g, rt, v, 0, cfg), CFG) is None
    sparse = rt[::20]
    w = stop_windows(t, a, g, sparse, np.zeros((len(sparse), 3)), 0.0, CFG["detection"])
    assert first_stop_estimate(t, a, g, w, CFG) is None
