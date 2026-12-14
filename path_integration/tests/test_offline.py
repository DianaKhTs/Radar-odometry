"""Known-motion tests for assembled offline reconstruction."""

import numpy as np
from numpy.testing import assert_allclose

from radar_odometry import ImuSample, RadarPointCloud, reconstruct_offline


def test_constant_velocity_and_long_gap():
    start = 1_700_000_000_000_000_001
    imu = [ImuSample(start + i * 10_000_000, [0, 0, 0], [0, 0, 9.80665]) for i in range(201)]
    points = np.random.default_rng(42).normal(size=(40, 3))
    rays = points / np.linalg.norm(points, axis=1)[:, None]
    velocity = np.array([3.0, 1.0, 0.2])
    scans = [
        RadarPointCloud(start + dt, points, -rays @ velocity)
        for dt in (0, 100_000_000, 200_000_000, 2_000_000_000)
    ]
    states = reconstruct_offline(imu, scans)
    assert len(states) == 3
    assert_allclose(states[-1].position, velocity * 0.2, atol=1e-10)
    assert states[0].timestamp_ns == start


def test_midpoint_gyro_between_radar_knots():
    start = 1_700_000_000_000_000_001
    imu = [
        ImuSample(start, [0, 0, 0], [0, 0, 9.81]),
        ImuSample(start + 1_000_000_000, [0, 0, 2], [0, 0, 9.81]),
    ]
    points = np.random.default_rng(42).normal(size=(40, 2))
    rays = points / np.linalg.norm(points, axis=1)[:, None]
    scans = [
        RadarPointCloud(start + dt, points, -rays @ np.array([1.0, 0.0])) for dt in (0, 500_000_000)
    ]
    states = reconstruct_offline(imu, scans)
    assert_allclose(states[-1].orientation, [0, 0, np.sin(0.25), np.cos(0.25)], atol=1e-10)
    assert_allclose(states[-1].velocity, [np.cos(0.5), np.sin(0.5), 0], atol=1e-10)


def test_bias_activation_preserves_attitude():
    from scipy.spatial.transform import Rotation

    from radar_odometry.attitude import offline_attitude

    samples = [ImuSample(i * 100_000_000, [0.0, 0.0, 1.0], [0, 0, 9.81]) for i in range(11)]
    time, rotation, rates = offline_attitude(samples, None, np.array([0.0, 0.0, 0.2]), 500_000_000)
    expected = np.where(time <= 0.5, time, 0.5 + 0.8 * (time - 0.5))
    assert_allclose(rotation.as_rotvec()[:, 2], expected, atol=1e-12)
    assert_allclose(rates[4], [0, 0, 1.0])
    assert_allclose(rates[5], [0, 0, 0.8])
    assert_allclose(
        (rotation[5].inv() * Rotation.from_rotvec([0, 0, 0.5])).magnitude(), 0, atol=1e-12
    )
