"""Bounded numerical parity checks, separate from full recording replays."""

import numpy as np
import pytest
from recordings import capon_frames, radical_rotations

from radar_odometry import load_pcd

pytestmark = pytest.mark.regression


def test_upstream_numerical_equivalence(root):
    """Compare migrated primitives with the original code on identical sensor inputs."""
    import runpy

    from radar_odometry import RecoveryConfig, recover
    from radar_odometry.recovery import spatial_support
    from radar_odometry.solvers import irls
    from radar_odometry.temporal import huber_seed

    legacy = runpy.run_path(str(root / "src/dsp_project/velocity.py"))
    hypotheses = runpy.run_path(str(root / "src/dsp_project/doppler_hypotheses.py"))
    folder = root / "data/raw/mscrad4r/LOOP_A0/3_RADAR/PCD"
    for index in (0, 3131, 4054):
        scan = load_pcd(folder / f"{index:06d}.pcd", index)
        design = -scan.rays
        seed = np.linalg.lstsq(design, scan.doppler, rcond=None)[0]
        expected, ok, _ = legacy["fit_robust_velocity"](
            scan.points, scan.doppler, loss_scale=0.25, max_iterations=200, tolerance=1e-7
        )
        value, converged = irls(design, scan.doppler, seed, 0.25, 200)
        assert converged == ok
        np.testing.assert_allclose(value, expected.velocity, rtol=0, atol=1e-10)
        if ok:
            actual = recover(scan, RecoveryConfig())
            np.testing.assert_allclose(actual.velocity, expected.velocity, rtol=0, atol=1e-10)
        config = dict(
            support_band_m_s=0.5,
            tile_azimuth_deg=10.0,
            tile_range_m=10.0,
            minimum_tile_points=10,
            cauchy_scale_m_s=0.25,
            minimum_fraction=0.1,
            maximum_condition=100.0,
            maximum_speed_m_s=40.0,
        )
        expected = hypotheses["hypothesis_evidence"](scan.points, scan.doppler, value, config)
        actual = spatial_support(scan, value, forward_axis=2, lateral_axis=0)
        assert actual == pytest.approx(expected["balanced_fraction"], abs=1e-15)

    legacy_smoother = runpy.run_path(str(root / "src/dsp_project/offline_velocity.py"))
    stamps_ns = np.arange(60, dtype=np.int64) * 100_000_000
    time = stamps_ns * 1e-9
    observations = np.random.default_rng(42).normal(size=(60, 3))
    confidence = np.linspace(0.05, 1.0, 60)
    q = legacy_smoother["timestamp_weights"](time) * confidence
    profile = 0.3 + 0.7 * (1 - (confidence[:-1] + confidence[1:]) / 2)
    expected, _ = legacy_smoother["smooth_velocity"](
        time,
        observations,
        q,
        tau_s=0.3,
        order=1,
        loss="huber",
        derivative_scale=(profile / 0.3) ** 2,
    )
    actual, ok = huber_seed(stamps_ns, observations, confidence)
    assert ok
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)


def test_continuity_matches_upstream_prefix(root):
    """Original gyro gauge isolates radar parity over 120 frames."""
    from itertools import islice

    from radar_odometry import DopplerContinuity

    q = radical_rotations(root)
    with np.load(root / "results/20261128-radical-mode-continuity-01/velocity.npz") as data:
        expected = data["velocity"][:120]
    solver = DopplerContinuity()
    states = [solver.estimate(scan, q[i]) for i, scan in enumerate(islice(capon_frames(root), 120))]
    actual = np.array([s.velocity if s.velocity is not None else [np.nan, np.nan] for s in states])
    np.testing.assert_array_equal(np.isfinite(actual), np.isfinite(expected))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-6)


def test_frozen_sources(root):
    import hashlib
    import json
    from pathlib import Path

    manifest = json.loads(Path(__file__).with_name("upstream_manifest.json").read_text())
    for name, expected in manifest["source_sha256"].items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected, name
