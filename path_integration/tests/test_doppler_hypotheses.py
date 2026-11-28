"""Known competing scene motions, finite-state persistence and invalid-value isolation."""

import json
from pathlib import Path

import numpy as np

from dsp_project.doppler_hypotheses import (
    cauchy_derivatives,
    hypothesis_evidence,
    select_temporal_hypotheses,
)

CFG = json.loads(Path("configs/msc_doppler_hypotheses.json").read_text())


def test_spatial_support_can_favor_distributed_background_over_dense_foreground():
    rng = np.random.default_rng(19)
    # Background across many tiles; one dense moving group occupies a narrow sector.
    az = np.r_[rng.uniform(-0.9, 0.9, 600), rng.uniform(0.05, 0.08, 1800)]
    ranges = np.r_[rng.uniform(5, 70, 600), rng.uniform(21, 22, 1800)]
    elevation = rng.uniform(-0.15, 0.15, len(az))
    p = np.column_stack([np.sin(az), elevation, np.cos(az)])
    p = p / np.linalg.norm(p, axis=1)[:, None] * ranges[:, None]
    rays = p / ranges[:, None]
    background = np.array([0.0, 0.0, 8.0])
    foreground = np.array([0.0, 0.0, 2.0])
    d = np.r_[-rays[:600] @ background, -rays[600:] @ foreground]
    a = hypothesis_evidence(p, d, background, CFG)
    b = hypothesis_evidence(p, d, foreground, CFG)
    assert a["fraction"] < b["fraction"]
    assert a["balanced_fraction"] > b["balanced_fraction"]


def test_temporal_selection_preserves_acceleration_and_ignores_invalid_candidates():
    t = np.arange(20) * 0.1
    a = np.column_stack([t, np.zeros(len(t)), np.zeros(len(t))])
    v = np.stack([a, a + np.array([5.0, 0.0, 0.0])], axis=1)
    valid = np.ones((len(t), 2), bool)
    valid[[0, -1], 1] = False
    unary = np.zeros(valid.shape)
    unary[:, 0] = 0.1
    chosen, _ = select_temporal_hypotheses(t, v, valid, unary, a, CFG)
    np.testing.assert_array_equal(chosen, 0)
    v[~valid] = 1e20
    again, _ = select_temporal_hypotheses(t, v, valid, unary, a, CFG)
    np.testing.assert_array_equal(chosen, again)
    v[~valid] = np.nan
    again, _ = select_temporal_hypotheses(t, v, valid, unary, a, CFG)
    np.testing.assert_array_equal(chosen, again)


def test_cauchy_hessian_matches_gradient_finite_difference():
    rng = np.random.default_rng(7)
    xyz = rng.normal(size=(100, 3))
    rays = xyz / np.linalg.norm(xyz, axis=1)[:, None]
    truth = np.array([1.0, -0.3, 4.0])
    doppler = -rays @ truth
    gradient, hessian = cauchy_derivatives(xyz, doppler, truth, 0.25)
    np.testing.assert_allclose(gradient, 0, atol=1e-12)
    assert np.linalg.eigvalsh(hessian).min() > 0
    eps = 1e-5
    numeric = np.column_stack(
        [
            (
                cauchy_derivatives(xyz, doppler, truth + axis * eps, 0.25)[0]
                - cauchy_derivatives(xyz, doppler, truth - axis * eps, 0.25)[0]
            )
            / (2 * eps)
            for axis in np.eye(3)
        ]
    )
    np.testing.assert_allclose(hessian, numeric, rtol=1e-8, atol=1e-8)
