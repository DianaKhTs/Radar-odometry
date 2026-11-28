"""Known planar solutions, dynamic clutter and unsupported integration intervals."""

import numpy as np
import pytest

from dsp_project.planar_velocity import fit_planar_velocity, integrate_planar_segments


def test_planar_static_scene_recovery_and_sign():
    theta = np.linspace(-1, 1, 80)
    truth = np.array([7.0, -0.7])
    doppler = -np.column_stack([np.cos(theta), np.sin(theta)]) @ truth
    for method in ["ols", "cauchy", "ransac"]:
        fit = fit_planar_velocity(theta, doppler, method=method, rng=np.random.default_rng(5))
        np.testing.assert_allclose(fit.velocity, truth, atol=1e-8)
        assert fit.converged
    with pytest.raises(ValueError, match="Rank-deficient"):
        fit_planar_velocity(np.zeros(10), np.zeros(10))


def test_robust_fit_and_zero_doppler_contamination():
    rng = np.random.default_rng(50)
    theta = rng.uniform(-1, 1, 200)
    design = -np.column_stack([np.cos(theta), np.sin(theta)])
    truth = np.array([6.0, 0.2])
    doppler = design @ truth + rng.normal(0, 0.05, len(theta))
    doppler[:40] = rng.uniform(-12, 12, 40)
    fit = fit_planar_velocity(theta, doppler, method="ransac", rng=rng, trials=100)
    assert np.linalg.norm(fit.velocity - truth) < 0.1
    # A majority of rig-fixed/zero-Doppler detections can produce a false stop.
    doppler[:160] = 0
    false_stop = fit_planar_velocity(theta, doppler, method="cauchy")
    assert np.linalg.norm(false_stop.velocity) < 0.1
    assert np.linalg.norm(false_stop.velocity - truth) > 5


def test_turn_integration_and_gaps():
    t = np.linspace(0, 2 * np.pi, 1001)
    v = np.column_stack([np.ones(len(t)), np.zeros(len(t))])
    p, segments = integrate_planar_segments(t, v, t, np.ones(len(t), bool), max_gap=0.1)
    np.testing.assert_allclose(p[-1], 0, atol=1e-10)
    np.testing.assert_allclose(p[250], [1, 1], atol=1e-5)
    mask = np.ones(len(t), bool)
    mask[500] = False
    v[500] = np.nan
    p, segments = integrate_planar_segments(t, v, t, mask, max_gap=0.1)
    assert segments[500] == -1 and np.isnan(p[500]).all()
    assert segments[501] == 1
    np.testing.assert_array_equal(p[501], [0, 0])
    with pytest.raises(ValueError):
        integrate_planar_segments(t[::-1], v, t, mask, max_gap=0.1)
