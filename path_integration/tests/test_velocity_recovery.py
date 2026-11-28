import json
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from dsp_project.doppler_hypotheses import hypothesis_evidence
from dsp_project.velocity import fit_robust_velocity, fit_velocity
from dsp_project.velocity_recovery import continuous_support, fit_l1_velocity, recovery_support


@pytest.mark.parametrize("solver", ["highs", "highs-ipm"])
def test_l1_signed_three_dimensional_velocity_and_outliers(solver):
    # Repeated full-rank rays make a known LAD solution despite arbitrary outliers.
    xyz = np.tile(np.eye(3), (20, 1))
    truth = np.array([-3.0, 2.0, -0.5])
    d = -xyz @ truth
    d[-9:] += 30
    fit, info = fit_l1_velocity(xyz, d, solver=solver)
    assert info["success"]
    assert_allclose(fit.velocity, truth, atol=1e-7)
    assert info["primal_max_violation_m_s"] < 1e-5
    assert np.linalg.norm(fit_velocity(xyz, d).velocity - truth) > 1


def test_seeded_cauchy_continuation_matches_uninterrupted_iterations():
    rng = np.random.default_rng(2)
    xyz = rng.normal(size=(300, 3))
    u = xyz / np.linalg.norm(xyz, axis=1)[:, None]
    d = -u @ [5.0, -0.2, 0.4] + rng.normal(0, 0.05, 300)
    d[:80] += rng.normal(3, 2, 80)
    first, _, _ = fit_robust_velocity(xyz, d, loss_scale=0.25, max_iterations=3)
    continued, ok, n = fit_robust_velocity(
        xyz, d, loss_scale=0.25, max_iterations=97, initial_velocity=first.velocity
    )
    whole, wholeok, total = fit_robust_velocity(xyz, d, loss_scale=0.25, max_iterations=100)
    assert ok and wholeok and n + 3 == total
    assert_array_equal(continued.velocity, whole.velocity)
    with pytest.raises(ValueError, match="Initial velocity"):
        fit_robust_velocity(xyz, d, loss_scale=0.25, initial_velocity=[np.nan, 0, 0])


def test_rank_deficient_l1_and_unsupported_recovery_reject():
    with pytest.raises(ValueError, match="Rank-deficient"):
        fit_l1_velocity(np.tile([1, 0, 0], (40, 1)), np.zeros(40))
    xyz = np.tile(np.eye(3), (20, 1))
    fit = fit_velocity(xyz, np.zeros(60))
    cfg = json.loads(Path("configs/msc_velocity_recovery.json").read_text())["support"]
    assert recovery_support(xyz, fit, cfg)["accepted"]
    fit.residuals[:] = 10
    assert not recovery_support(xyz, fit, cfg)["accepted"]


def test_planar_recovery_and_spatial_evidence_preserve_observable_rank():
    bearings = np.deg2rad(np.tile([-40, -20, 20, 40], 16))
    rays = np.column_stack([np.cos(bearings), np.sin(bearings)])
    points = 8 * rays
    truth = np.array([4.0, -0.4])
    doppler = -rays @ truth
    doppler[-4:] += 8.0
    seed, info = fit_l1_velocity(points, doppler)
    assert info["success"]
    assert_allclose(seed.velocity, truth, atol=1e-7)
    robust, ok, _ = fit_robust_velocity(points, doppler, loss_scale=0.48, initial_velocity=truth)
    assert ok
    assert_allclose(robust.velocity, truth, atol=0.01)
    recovery = json.loads(Path("configs/msc_velocity_recovery.json").read_text())["support"]
    support = recovery_support(points, robust, recovery)
    assert support["accepted"] and support["rank"] == 2
    spatial = json.loads(Path("configs/msc_doppler_hypotheses.json").read_text())
    evidence = hypothesis_evidence(points, doppler, robust.velocity, spatial)
    assert evidence["admissible"]
    assert evidence["balanced_fraction"] == pytest.approx(60 / 64)
    with pytest.raises(ValueError, match="Rank-deficient"):
        fit_l1_velocity(np.tile([1, 0], (40, 1)), np.zeros(40))


def test_age_fail_stop_never_restarts_after_future_measurements():
    t = np.arange(0, 3.01, 0.1)
    rt = np.array([0.0, 0.1, 0.2, 2.9, 3.0])
    mask = np.ones(5, bool)
    age, stop = continuous_support(t, rt, mask, 0.6)
    assert age[stop] > 0.6
    assert t[stop] >= 0.8
    assert age[-1] == 0 and stop < len(t) - 1
    a, s = continuous_support(t[:15], rt[:3], mask[:3], 0.6)
    assert s == stop
    assert_array_equal(a, age[:15])


def test_horizontal_metrics_known_drift_and_height_independence():
    from dsp_project.evaluation import horizontal_metrics

    t = np.arange(0, 20.01, 0.1)
    ref = np.column_stack([t, np.zeros_like(t), 0.2 * t])
    p = ref + np.column_stack([np.zeros_like(t), 0.1 * t, 3 * t])
    data = {"time": t, "reference": ref, "initial_aligned": p, "yaw_aligned": p}
    m = horizontal_metrics(data)
    assert_allclose(m["horizontal_rmse_m"], np.sqrt(np.mean((0.1 * t) ** 2)))
    assert_allclose(m["horizontal_endpoint_m"], 2.0)
    assert_allclose(list(m["horizontal_increment_rmse_m"].values()), [0.1, 1.0])
    p[:, 2] = 0
    assert horizontal_metrics(data) == m


def test_recovery_selection_uses_admission_and_comparable_objective():
    from dsp_project.velocity_recovery import RecoveryCandidate, choose_recovery

    def candidate(ok, cost):
        return RecoveryCandidate(None, ok, {"cauchy_objective": cost})

    values = {
        "extend_cauchy": candidate(True, 100.0),
        "l1_cauchy": candidate(True, 70.0),
        "l1_fallback": candidate(True, 1.0),
    }
    assert choose_recovery(values) == "extend_cauchy"
    assert choose_recovery(values, compare_cost=True) == "l1_cauchy"
    values["l1_cauchy"] = candidate(False, 1.0)
    assert choose_recovery(values, compare_cost=True) == "extend_cauchy"
    values["extend_cauchy"] = candidate(False, 100.0)
    assert choose_recovery(values) == "l1_fallback"
    values["l1_fallback"] = candidate(False, 1.0)
    assert choose_recovery(values) is None


def test_l1_timeout_never_returns_an_unvalidated_velocity(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(
        "dsp_project.velocity_recovery.linprog",
        lambda *a, **kw: SimpleNamespace(success=False, status=1, message="Time limit", nit=4),
    )
    fit, info = fit_l1_velocity(np.tile(np.eye(3), (3, 1)), np.zeros(9))
    assert fit is None and not info["success"] and info["status"] == 1


def test_lazy_cascade_skips_lp_after_an_admitted_extension(monkeypatch):
    from dsp_project.velocity_recovery import choose_recovery, recover_velocity

    cfg = json.loads(Path("configs/msc_velocity_recovery.json").read_text())
    xyz = np.tile(np.eye(3), (20, 1))
    d = -xyz @ [2.0, 0.1, -0.2]
    original = fit_velocity(xyz, d)

    def unexpected(*a, **kw):
        raise AssertionError("LP should not run")

    monkeypatch.setattr("dsp_project.velocity_recovery.fit_l1_velocity", unexpected)
    out = recover_velocity(xyz, d, original, cfg, mode="cascade")
    assert set(out) == {"extend_cauchy", "extend_numeric"}
    assert choose_recovery(out) == "extend_cauchy"
