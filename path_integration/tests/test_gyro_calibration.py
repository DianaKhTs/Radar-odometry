import numpy as np
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from dsp_project.gyro_calibration import (
    fit_frame_rotation,
    integrate_gyro,
    relative_vectors,
    supported_intervals,
)


def test_relative_rotations_preserve_frame_conjugation():
    time = np.linspace(0, 4, 401)
    gyro = np.column_stack([0.15 * np.sin(time), 0.12 * np.cos(time), np.ones_like(time) * 0.2])
    q = integrate_gyro(time, gyro, np.zeros(3))
    c = Rotation.from_rotvec([0.2, -0.1, 0.3])
    starts = np.arange(0, 3, 0.5)
    increments = relative_vectors(time, q, starts, starts + 1)
    transformed = relative_vectors(time, c * q * c.inv(), starts, starts + 1)
    assert_allclose(transformed, c.apply(increments), atol=1e-12)


def test_frame_fit_recovers_excited_axes_and_freezes_planar_spin():
    rng = np.random.default_rng(42)
    predicted = rng.normal(size=(100, 3)) * 0.1
    correction = Rotation.from_rotvec(np.deg2rad([1, -2, 0.5]))
    recovered, info = fit_frame_rotation(correction.apply(predicted), predicted)
    assert info["observable_rotation_directions"] == 3
    assert (recovered.inv() * correction).magnitude() < 1e-8
    predicted = np.column_stack([np.zeros(100), np.zeros(100), np.linspace(0.02, 0.3, 100)])
    correction = Rotation.from_rotvec(np.deg2rad([1, -2, 0]))
    recovered, info = fit_frame_rotation(correction.apply(predicted), predicted)
    assert info["observable_rotation_directions"] == 2
    assert_allclose(recovered.as_rotvec()[2], 0, atol=1e-12)
    assert (recovered.inv() * correction).magnitude() < 1e-8


def test_gap_support_includes_clock_search_margin():
    time = np.r_[np.arange(0, 1, 0.01), np.arange(1.1, 2, 0.01)]
    valid = supported_intervals(
        time, np.array([0.2, 0.8, 1.2]), np.array([0.5, 1.2, 1.5]), 0.05, 0.03
    )
    assert valid.tolist() == [True, False, True]


def test_clock_offset_sign_and_known_time_shift():
    time = np.linspace(0, 8, 1601)
    gyro = np.column_stack([np.sin(time) * 0.1, np.cos(0.7 * time) * 0.1, np.sin(2 * time) * 0.3])
    q = integrate_gyro(time, gyro, np.zeros(3))
    starts = np.arange(1, 6, 0.5)
    truth = relative_vectors(time, q, starts, starts + 0.5)
    # Gyro time=t-0.04 for the same physical sample, hence correction tau=+0.04.
    shifted_time = time - 0.04
    lags = np.linspace(-0.08, 0.08, 33)
    errors = [
        np.mean((relative_vectors(shifted_time, q, starts, starts + 0.5, lag) - truth) ** 2)
        for lag in lags
    ]
    assert_allclose(lags[np.argmin(errors)], 0.04, atol=1e-12)


def test_time_varying_bias_control_requires_the_known_bias_history():
    time = np.linspace(0, 10, 1001)
    truth = np.tile([0, 0, 0.2], (len(time), 1))
    bias = np.column_stack([time * 0.0002, time * -0.0001, np.zeros_like(time)])
    corrected = integrate_gyro(time, truth + bias - bias, np.zeros(3))
    drifting = integrate_gyro(time, truth + bias, np.zeros(3))
    expected = Rotation.from_rotvec([0, 0, 2])
    assert (corrected[-1].inv() * expected).magnitude() < 1e-10
    assert (drifting[-1].inv() * expected).magnitude() > 0.005


def test_calibrated_frame_and_lidar_origin_conversion_agree_on_a_turn():
    from dsp_project.trajectory import reconstruct

    time = np.linspace(0, 2, 201)
    rate = 0.3
    lidar_from_imu = np.eye(4)
    lidar_from_imu[:3, :3] = Rotation.from_euler("xyz", [2, -3, 5], degrees=True).as_matrix()
    lidar_from_imu[:3, 3] = [0.1, 0.2, 0.3]
    lidar_from_radar = np.eye(4)
    lidar_from_radar[:3, 3] = [1, 0, 0.1]
    imu_from_radar = np.linalg.solve(lidar_from_imu, lidar_from_radar)
    c = Rotation.from_matrix(lidar_from_imu[:3, :3])
    gyro = np.tile(c.inv().apply([0, 0, rate]), (len(time), 1))
    radar_velocity = np.tile(
        np.array([2, 0, 0]) + np.cross([0, 0, rate], [1, 0, 0.1]), (len(time), 1)
    )
    p, r, _ = reconstruct(
        time,
        np.zeros_like(gyro),
        gyro,
        c,
        np.zeros(3),
        np.zeros(3),
        radar_time=time,
        radar_velocity=radar_velocity,
        imu_from_radar=imu_from_radar,
    )
    imu_from_lidar = np.linalg.solve(lidar_from_imu, np.eye(4))
    p_lidar = p + r.apply(imu_from_lidar[:3, 3])
    r_lidar = r * c.inv()
    analytic = np.column_stack(
        [2 / rate * np.sin(rate * time), 2 / rate * (1 - np.cos(rate * time)), np.zeros_like(time)]
    )
    assert_allclose(p_lidar - p_lidar[0], analytic, atol=2e-6)
    assert_allclose(r_lidar[-1].as_rotvec(), [0, 0, rate * time[-1]], atol=1e-12)
