"""Synthetic reliability selection, boundary-conditioned bias cancellation and finite priors."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from dsp_project.velocity_bridge import bridge_velocity, lateral_regularization, temporal_confidence

CFG = json.loads(Path("configs/msc_velocity_bridge.json").read_text())


def test_inertial_detrending_preserves_real_acceleration_but_flags_jump():
    t = np.arange(0, 20, 0.05)
    v = np.column_stack([2 * t, np.zeros(len(t)), np.zeros(len(t))])
    fraction = np.ones(len(t)) * 0.8
    condition = np.ones(len(t)) * 5
    recovered = np.zeros(len(t), bool)
    c, e = temporal_confidence(t, v, v.copy(), fraction, condition, recovered, CFG["quality"], -20)
    np.testing.assert_array_equal(c, 1)
    noisy = v.copy()
    noisy[200, 0] += 5
    c, e = temporal_confidence(t, noisy, v, fraction, condition, recovered, CFG["quality"], -20)
    assert e["temporal"][200] and c[200] == 0.05 and c[100] == 1


def test_bridge_cancels_constant_acceleration_bias_and_retains_boundaries():
    t = np.linspace(0, 2, 41)
    v = np.column_stack([3 + t, np.zeros(len(t)), np.zeros(len(t))])
    integrated = np.column_stack([t * t, np.zeros(len(t)), np.zeros(len(t))])
    c = np.ones(len(t)) * 0.05
    c[[0, -1]] = 1
    a, events = bridge_velocity(t, v, integrated, c, CFG["bridge"], inertial=True)
    b, _ = bridge_velocity(
        t, v, integrated + t[:, None] * np.array([0.3, -0.2, 0.1]), c, CFG["bridge"], inertial=True
    )
    np.testing.assert_allclose(a, b, atol=1e-14)
    np.testing.assert_array_equal(a[[0, -1]], v[[0, -1]])
    assert events[0]["status"] == "bridged"
    long, _ = bridge_velocity(t * 10, v, integrated, c, CFG["bridge"], inertial=True)
    np.testing.assert_array_equal(long, v)


def test_lateral_prior_is_finite_and_retains_body_forward_and_normal():
    q = Rotation.from_euler("xyz", [[0.1, 0.2, 0.3], [0.2, -0.1, 0.5]])
    body = np.array([[4.0, 2.0, 0.3], [5.0, 2.0, 0.4]])
    before = q.apply(body)
    after = lateral_regularization(
        before, q, np.zeros((2, 3)), np.array([1.0, 0.05]), CFG["lateral"]
    )
    corrected = q.inv().apply(after)
    np.testing.assert_allclose(corrected[:, [0, 2]], body[:, [0, 2]], atol=1e-14)
    np.testing.assert_allclose(corrected[0], body[0], atol=1e-14)
    assert 0 < corrected[1, 1] < body[1, 1]
