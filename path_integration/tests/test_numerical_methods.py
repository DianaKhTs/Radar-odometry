"""Physical and optimization checks for the migration primitives."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from radar_odometry import (
    Calibration,
    DopplerContinuity,
    ImuSample,
    RadarPointCloud,
    RecoveryConfig,
    Status,
    moving_initialization,
    reconstruct_offline,
    recover,
    stationary_initialization,
)
from radar_odometry.recovery import spatial_support
from radar_odometry.solvers import irls, least_absolute, ransac
from radar_odometry.temporal import huber_seed

T = 1_700_000_000_000_000_001


def cloud(t, velocity, count=100):
    p = np.random.default_rng(42).normal(size=(count, len(velocity)))
    rays = p / np.linalg.norm(p, axis=1)[:, None]
    return RadarPointCloud(t, p, -rays @ velocity)


@pytest.mark.parametrize("dimensions", [2, 3])
def test_robust_solvers(dimensions):
    truth = np.arange(1, dimensions + 1, dtype=float)
    scan = cloud(T, truth)
    design = -scan.rays
    corrupted = scan.doppler.copy()
    corrupted[:20] += 15
    lad = least_absolute(design, corrupted)
    assert_allclose(lad, truth, atol=1e-8)
    assert_allclose(ransac(design, corrupted).velocity, truth, atol=1e-8)
    fit, converged = irls(design, corrupted, np.zeros(dimensions), 0.25)
    assert converged
    assert_allclose(fit, truth, atol=0.01)
    config = RecoveryConfig(initial_iterations=1, minimum_points=10)
    result = recover(RadarPointCloud(T, scan.points, corrupted), config)
    assert result.status == Status.RECOVERED
    assert_allclose(result.velocity, truth, atol=0.01)
    assert result.reason in ("extended", "lad_seed", "lad")


def test_degenerate_solvers():
    scan = RadarPointCloud(T, [[1.0, 0.0], [2.0, 0.0]], [0.0, 0.0])
    assert recover(scan).status == Status.REJECTED
    assert ransac(-scan.rays, scan.doppler) is None


def test_spatial_support_resists_dense_cluster():
    # One tile of dense moving returns, two tiles of sparse static returns.
    points = np.array([[10.0, 0.0]] * 200 + [[0.0, 20.0]] * 20 + [[-20.0, 0.0]] * 20)
    rays = points / np.linalg.norm(points, axis=1)[:, None]
    d = -rays @ np.array([2.0, 1.0])
    d[:200] = -rays[:200] @ np.array([8.0, 1.0])
    scan = RadarPointCloud(T, points, d)
    axes = dict(forward_axis=0, lateral_axis=1)
    assert spatial_support(scan, [2.0, 1.0], **axes) > spatial_support(scan, [8.0, 4.0], **axes)


def test_stationary_tilt_bias_and_reconstruction():
    tilt = Rotation.from_euler("xy", [0.2, -0.1])
    force = tilt.inv().apply([0.0, 0.0, 9.80665])
    bias = np.array([0.01, -0.02, 0.03])
    samples = [ImuSample(T + i * 10_000_000, bias, force) for i in range(101)]
    result = stationary_initialization(samples)
    assert result.reason == ""
    assert_allclose(result.gyro_bias, bias, atol=1e-15)
    assert_allclose(
        Rotation.from_quat(result.orientation_xyzw).apply(force), [0, 0, 9.80665], atol=1e-12
    )
    frames = [
        cloud(samples[-1].timestamp_ns, [1.0, 0.0, 0.0]),
        cloud(samples[-1].timestamp_ns + 100_000_000, [1.0, 0.0, 0.0]),
    ]
    end = ImuSample(frames[-1].timestamp_ns, bias, force)
    state = reconstruct_offline([samples[-1], end], frames, initialization=result)[-1]
    assert_allclose(state.velocity, Rotation.from_quat(result.orientation_xyzw).apply([1, 0, 0]))
    assert stationary_initialization(samples[:1]).orientation_xyzw is None


def test_moving_initialization_removes_acceleration():
    tilt = Rotation.from_euler("xy", [0.2, -0.1])
    a = np.array([2.0, -0.3, 0.0])
    force = tilt.inv().apply(a + [0, 0, 9.80665])
    samples = [ImuSample(T + i * 10_000_000, [0, 0, 0], force) for i in range(101)]
    velocities = tilt.inv().apply([[0, 0, 0], a])
    result = moving_initialization(samples, velocities, Calibration())
    assert result.reason == ""
    r = Rotation.from_quat(result.orientation_xyzw)
    assert_allclose(r.apply(tilt.inv().apply([0, 0, 9.80665])), [0, 0, 9.80665], atol=1e-10)
    # Accelerometer alone would misinterpret acceleration as tilt.
    assert np.linalg.norm(r.apply(force)[:2]) > 1.0


def test_moving_turn_includes_lever_arm():
    t = np.linspace(0, 1, 1001)
    yaw = Rotation.from_rotvec(t[:, None] * [0, 0, 1.0])
    v = np.array([3.0, 0.0, 0.0])
    gravity = np.array([0.0, 0.0, 9.80665])
    # Constant world velocity, rotating IMU. Zero world acceleration.
    samples = [
        ImuSample(T + int(s * 1e9), [0, 0, 1], q.inv().apply(gravity))
        for s, q in zip(t, yaw, strict=True)
    ]
    cal = Calibration(translation_imu_radar=[2, 0, 0])
    endpoints = yaw[[0, -1]].inv().apply(np.array([v, v])) + [0, 2, 0]
    result = moving_initialization(samples, endpoints, cal)
    assert result.reason == ""
    assert_allclose(Rotation.from_quat(result.orientation_xyzw).apply(gravity), gravity, atol=1e-9)


def test_huber_seed_constant_and_outlier():
    ns = T + np.arange(31, dtype=np.int64) * 100_000_000
    truth = np.tile([2.0, 1.0, 0.0], (31, 1))
    seed, ok = huber_seed(ns, truth, np.ones(31))
    assert ok
    assert_allclose(seed, truth, atol=1e-12)
    corrupted = truth.copy()
    corrupted[15, 0] += 20
    seed, ok = huber_seed(ns, corrupted, np.ones(31))
    assert ok and abs(seed[15, 0] - 2) < 1
    assert_allclose(seed[:, 1:], truth[:, 1:], atol=1e-12)


def test_continuity_bootstrap_fallback_and_stale_history():
    solver = DopplerContinuity()
    results = []
    for i in range(12):
        scan = cloud(T + i * 50_000_000, [3.0, 1.0])
        results.append(solver.estimate(scan, Rotation.identity()))
    assert results[0].status == Status.REJECTED
    assert_allclose(results[-1].velocity, [3, 1], atol=1e-8)
    # Empty current scan can use a fresh prior, with no claimed measured support.
    empty = RadarPointCloud(T + 600_000_000, np.empty((0, 2)), [])
    fallback = solver.estimate(empty, Rotation.identity())
    assert fallback.status == Status.PREDICTED and fallback.support == 0
    stale = RadarPointCloud(T + 3_000_000_000, np.empty((0, 2)), [])
    assert solver.estimate(stale, Rotation.identity()).status == Status.REJECTED


def test_continuity_transports_history_during_turn():
    solver = DopplerContinuity()
    world = np.array([4.0, 1.0, 0.0])
    for i in range(20):
        rotation = Rotation.from_euler("z", i * 0.01)
        velocity = rotation.inv().apply(world)[:2]
        result = solver.estimate(cloud(T + i * 20_000_000, velocity), rotation)
    assert_allclose(result.velocity, velocity, atol=1e-8)


def test_offline_confidence_marks_future_dependency():
    from radar_odometry.temporal import radar_confidence

    times = T + np.arange(31, dtype=np.int64) * 500_000_000
    fraction = np.ones(31)
    fraction[25] = 0.2
    confidence, flags = radar_confidence(times, fraction, np.ones(31), np.zeros(31, bool), T)
    assert flags.sum() == 1 and confidence[25] == 0.05
    assert_allclose(confidence[:21], 1.0)
    # Halfway to the flagged scan, the two-sided taper already reduces confidence.
    shifted = times.copy()
    shifted[24] += 250_000_000
    confidence, _ = radar_confidence(shifted, fraction, np.ones(31), np.zeros(31, bool), T)
    assert confidence[24] == pytest.approx(0.525)


def test_spatial_reselection_changes_competing_local_minimum():
    from radar_odometry import select_spatial
    from radar_odometry.types import VelocityEstimate

    angle = np.deg2rad(np.repeat([0, 20, 40, 60, 80, 100, 120, 140], 20))
    points = 30 * np.column_stack([np.cos(angle), np.sin(angle)])
    points = np.vstack([np.repeat(points[:1], 300, axis=0), points])
    rays = points / np.linalg.norm(points, axis=1)[:, None]
    truth = np.array([2.0, 1.0])
    competing = np.array([8.0, 4.0])
    doppler = -rays @ truth
    doppler[:300] = -rays[:300] @ competing
    scan = RadarPointCloud(T, points, doppler)
    residual = doppler + rays @ competing
    baseline = VelocityEstimate(competing, Status.MEASURED, 300, residual)
    selected = select_spatial(scan, baseline, truth, forward_axis=0, lateral_axis=1)
    assert selected.reason == "spatial"
    # Dense contaminants retain finite Cauchy influence, so truth is not the optimum.
    assert np.linalg.norm(selected.velocity - truth) < np.linalg.norm(competing - truth) / 2
    residual = doppler + rays @ selected.velocity
    gradient = 2 * rays.T @ (residual / (0.25**2 + residual**2)) / len(rays)
    assert_allclose(gradient, 0, atol=1e-5)


def test_lad_fallback_when_cauchy_budget_is_exhausted():
    scan = cloud(T, [3.0, 1.0])
    doppler = scan.doppler.copy()
    doppler[:20] += 15
    result = recover(
        RadarPointCloud(T, scan.points, doppler),
        RecoveryConfig(initial_iterations=1, maximum_iterations=1),
    )
    assert result.status == Status.RECOVERED and result.reason == "lad"
    assert_allclose(result.velocity, [3, 1], atol=1e-8)
