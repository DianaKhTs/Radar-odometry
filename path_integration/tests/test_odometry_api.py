"""Analytical inputs, with 1e-8 absolute tolerance for double-precision fits."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from radar_odometry import (
    Calibration,
    DopplerVelocityEstimator,
    ImuSample,
    RadarPointCloud,
    Status,
    reconstruct_offline,
)

T = 1_700_000_000_000_000_001
S = 10**9
ATOL = 1e-8


def scan(t, v):
    points = np.random.default_rng(42).normal(size=(40, len(v)))
    rays = points / np.linalg.norm(points, axis=1)[:, None]
    return RadarPointCloud(t, points, -rays @ v)


def imu(t, w=0):
    return ImuSample(t, [0, 0, w], [0, 0, 9.81])


@pytest.mark.parametrize("v", [[3, -1], [3, -1, 0.4]])
def test_signed_velocity(v):
    fit = DopplerVelocityEstimator().estimate(scan(T, v))
    assert fit.status == Status.MEASURED and fit.support == 40
    assert_allclose(fit.velocity, v, atol=ATOL)
    assert_allclose(fit.residuals, 0, atol=ATOL)


def test_outliers_and_geometry():
    cloud = scan(T, [4, -2])
    y = cloud.doppler.copy()
    y[:8] += 10
    fit = DopplerVelocityEstimator().estimate(RadarPointCloud(T, cloud.points, y))
    assert fit.support == 32
    # Cauchy has bounded but nonzero influence at 40 loss scales.
    assert_allclose(fit.velocity, [4, -2], atol=0.01)
    bad = RadarPointCloud(T, [[1, 0], [2, 0]], [1, 2])
    result = DopplerVelocityEstimator().estimate(bad)
    assert result.status == Status.REJECTED and result.velocity is None


def test_periodic_recovery():
    cloud = scan(T, [12, -4])
    wrapped = RadarPointCloud(T, cloud.points, (cloud.doppler + 5) % 10 - 5)
    solver = DopplerVelocityEstimator(doppler_period=10)
    assert solver.estimate(wrapped).status == Status.REJECTED
    result = solver.estimate(wrapped, prior=[11, -3])
    assert result.status == Status.RECOVERED
    assert_allclose(result.velocity, [12, -4], atol=ATOL)
    assert_allclose(DopplerVelocityEstimator().estimate(cloud).velocity, [12, -4], atol=ATOL)


def test_mount_bias_offset_and_pure_rotation():
    cal = Calibration([[0, -1, 0], [1, 0, 0], [0, 0, 1]], [2, 0, 0], [0, 0, 0.1], -7)
    states = reconstruct_offline(
        [imu(T, 1.1), imu(T + S, 1.1)],
        [scan(t + 7, [2, 0]) for t in (T, T + S)],
        calibration=cal,
        maximum_bracket_s=1,
    )
    last = states[-1]
    assert last.timestamp_ns == T + S
    assert_allclose(last.position, 0, atol=ATOL)
    assert_allclose(last.velocity, 0, atol=ATOL)
    assert_allclose(last.orientation, [0, 0, np.sin(0.5), np.cos(0.5)], atol=ATOL)


@pytest.mark.parametrize("v", [[0, 0], [3, -2]])
def test_irregular_integration(v):
    times = [T, T + 1, T + 123456789, T + S]
    states = reconstruct_offline(
        [imu(T), imu(T + S)], [scan(t, v) for t in times], maximum_bracket_s=1
    )
    assert [s.timestamp_ns for s in states] == times
    for s in states:
        assert_allclose(s.position, np.array([*v, 0]) * (s.timestamp_ns - T) * 1e-9, atol=1e-14)


def test_turn():
    ts = [T, T + S // 2, T + S]
    samples = [imu(t, np.pi / 2) for t in ts]
    frames = [scan(t, [1, 0]) for t in ts]
    batch = reconstruct_offline(samples, frames)
    assert_allclose(batch[-1].position, [(1 + np.sqrt(2)) / 4] * 2 + [0], atol=ATOL)


def test_rejected_and_unbracketed_scans():
    samples = [imu(T), imu(T + S)]
    missing = RadarPointCloud(T + S // 2, np.empty((0, 2)), [])
    assert reconstruct_offline(samples, [missing]) == []
    times = [T - 1, T, T + 800_000_000, T + S + 1]
    frames = [scan(t, [1, 0]) for t in times]
    frames.insert(2, missing)
    states = reconstruct_offline(samples, frames)
    assert [s.timestamp_ns for s in states] == times[1:3]
    assert_allclose(states[-1].position, [0.8, 0, 0], atol=ATOL)
