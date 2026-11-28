import numpy as np

from dsp_project.fixed_lag import advance_boundary
from dsp_project.offline_velocity import smooth_velocity


def test_fixed_lag_boundary_preserves_quadratic_solution():
    time = np.array([0.0, 0.1, 0.2, 0.5, 0.57, 0.8, 1.0])
    obs = np.random.default_rng(12).normal(size=(len(time), 3))
    weights = np.array([0.05, 0.03, 0.07, 0.08, 0.04, 0.09, 0.05])
    tau = 0.3
    full, _ = smooth_velocity(time, obs, weights, tau_s=tau, order=1, loss="quadratic")
    prior, rhs = 0.0, np.zeros(3)
    for stop in range(1, len(time) - 1):
        i = stop - 1
        prior, rhs = advance_boundary(
            weights[i], obs[i], prior, rhs, tau**2 / (time[stop] - time[i])
        )
        v, w = obs[stop:].copy(), weights[stop:].copy()
        v[0] = (w[0] * v[0] + rhs) / (w[0] + prior)
        w[0] += prior
        result, _ = smooth_velocity(time[stop:], v, w, tau_s=tau, order=1, loss="quadratic")
        np.testing.assert_allclose(result, full[stop:], atol=1e-13, rtol=0)
