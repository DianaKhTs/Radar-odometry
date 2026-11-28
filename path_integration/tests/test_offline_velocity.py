import json
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from dsp_project.offline_velocity import (
    integrate_linear,
    reconstruct_offline,
    smooth_velocity,
    timestamp_weights,
)

CFG = json.loads(Path("configs/msc_offline_smoothing.json").read_text())


def test_exact_integral_of_irregular_constant_acceleration_and_slope():
    t = np.array([0.0, 0.2, 0.9, 1.5, 3.0])
    v = np.array([4.0, -0.2, 0.5]) + t[:, None] * [0.3, 0.1, 0.02]
    q = np.linspace(0.13, 2.93, 61)
    expected = (q - q[0])[:, None] * [4.0, -0.2, 0.5] + 0.5 * (q**2 - q[0] ** 2)[:, None] * [
        0.3,
        0.1,
        0.02,
    ]
    assert_allclose(integrate_linear(t, v, q), expected, atol=1e-14)
    with pytest.raises(ValueError, match="bracketed"):
        integrate_linear(t, v, np.array([-0.1, 1.0]))


def test_jerk_penalty_preserves_linear_velocity_on_irregular_grid():
    t = np.cumsum(np.r_[0.0, np.random.default_rng(7).uniform(0.05, 0.09, 100)])
    v = [4.0, -0.2, 0.5] + t[:, None] * np.array([0.3, 0.1, 0.02])
    result, info = smooth_velocity(t, v, timestamp_weights(t), tau_s=0.3, order=2, loss="huber")
    assert info["converged"] and info["objective_increases"] == 0
    assert_allclose(result, v, atol=1e-9)


def test_huber_rejects_isolated_spike_and_is_time_reversal_symmetric():
    t = np.linspace(0, 10, 151)
    truth = np.tile([5.0, 0.0, 0.3], (len(t), 1))
    y = truth.copy()
    y[75, 0] += 20
    robust, info = smooth_velocity(
        t, y, timestamp_weights(t), tau_s=0.3, order=1, loss="huber", sigma_m_s=0.1
    )
    quadratic, _ = smooth_velocity(
        t, y, timestamp_weights(t), tau_s=0.3, order=1, loss="quadratic", sigma_m_s=0.1
    )
    assert np.linalg.norm(robust - truth) < np.linalg.norm(quadratic - truth) * 0.2
    reverse, _ = smooth_velocity(
        t, y[::-1], timestamp_weights(t), tau_s=0.3, order=1, loss="huber", sigma_m_s=0.1
    )
    assert_allclose(robust, reverse[::-1], atol=1e-10)
    assert info["objective_increases"] == 0


def test_masked_values_never_leak_and_long_gaps_cannot_be_bridged():
    t = np.arange(0, 4.001, 0.05)
    v = np.tile([3.0, 0.1, 0.2], (len(t), 1))
    q = np.arange(0.1, 3.91, 0.01)
    mask = ~((t >= 1) & (t < 1.4))
    vv = v.copy()
    vv[~mask] = np.nan
    for method in [CFG["methods"][1], CFG["methods"][4]]:
        a, p, _ = reconstruct_offline(
            t, v, mask, q, maximum_bracket_s=0.8, method=method, settings=CFG
        )
        b, pp, _ = reconstruct_offline(
            t, vv, mask, q, maximum_bracket_s=0.8, method=method, settings=CFG
        )
        assert_array_equal(a, b)
        assert_array_equal(p, pp)
        assert_allclose(p, (a - a[0])[:, None] * [3.0, 0.1, 0.2], atol=1e-12)
    mask = ~((t >= 1) & (t < 3))
    a, _, info = reconstruct_offline(
        t, v, mask, q, maximum_bracket_s=0.8, method=CFG["methods"][1], settings=CFG
    )
    assert info["long_gap_stop"] and a[-1] < 1


def test_real_braking_and_stop_are_not_removed_by_weak_smoothing():
    t = np.linspace(0, 8, 161)
    v = np.zeros((len(t), 3))
    v[:, 0] = np.clip(10 - 5 * (t - 2), 0, 10)
    y, _ = smooth_velocity(t, v, timestamp_weights(t), tau_s=0.1, order=1, loss="huber")
    assert np.max(abs(y[t > 5, 0])) < 0.02
    assert abs(np.trapezoid(y[:, 0] - v[:, 0], t)) < 0.05


def test_world_velocity_handles_rotated_extrinsics_lever_turn_and_slope():
    from scipy.spatial.transform import Rotation

    from dsp_project.offline_velocity import radar_to_world

    t = np.linspace(0, 3, 301)
    w = np.tile([0, 0, 0.4], (len(t), 1))
    r = Rotation.from_rotvec(t[:, None] * [0, 0, 0.4])
    ir = np.eye(4)
    ir[:3, :3] = Rotation.from_euler("xyz", [0.2, 0.1, -0.3]).as_matrix()
    ir[:3, 3] = [1.4, 0.2, -0.5]
    truth = np.tile([4.0, 0.3, 0.2], (len(t), 1))
    vr = (r.inv().apply(truth) + np.cross(w, ir[:3, 3])) @ ir[:3, :3]
    mask = np.ones(len(t), bool)
    mask[50:80] = False
    vr[~mask] = np.nan
    world = radar_to_world(t, vr, mask, t, w, r, ir)
    assert_allclose(world[mask], truth[mask], atol=2e-15)
    assert np.isnan(world[~mask]).all()


def test_interpolated_turn_retains_curvature_and_height_with_short_gap():
    t = np.linspace(0, 10, 151)
    v = np.column_stack([8 * np.cos(0.3 * t), 8 * np.sin(0.3 * t), np.full(len(t), 0.2)])
    mask = ~((t >= 4) & (t < 4.25))
    q = np.linspace(0, 10, 2001)
    qt, p, _ = reconstruct_offline(
        t, v, mask, q, maximum_bracket_s=0.8, method=CFG["methods"][1], settings=CFG
    )
    truth = np.column_stack(
        [8 / 0.3 * np.sin(0.3 * qt), 8 / 0.3 * (1 - np.cos(0.3 * qt)), 0.2 * qt]
    )
    assert np.max(np.linalg.norm(p[:, :2] - truth[:, :2], axis=1)) < 0.02
    assert_allclose(p[:, 2], truth[:, 2], atol=1e-14)


def test_fixed_scoring_yaw_prevents_method_specific_realigning():
    from scipy.spatial.transform import Rotation

    from dsp_project.evaluation import evaluate_positions, horizontal_metrics

    t = np.linspace(0, 20, 201)
    ref = np.column_stack([4 * t, np.zeros_like(t), np.zeros_like(t)])
    p = Rotation.from_rotvec([0, 0, 0.2]).apply(ref)
    rot = Rotation.from_quat(np.tile([0, 0, 0, 1], (len(t), 1)))
    _, auto = evaluate_positions(t, p, rot, t, ref, [1, 0, 0])
    _, fixed = evaluate_positions(t, p, rot, t, ref, [1, 0, 0], initial_yaw_rad=0.0)
    assert horizontal_metrics(auto)["horizontal_rmse_m"] < 1e-12
    assert horizontal_metrics(fixed)["horizontal_rmse_m"] > 5
