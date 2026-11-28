import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from dsp_project.evaluation import evaluate_trajectory
from dsp_project.trajectory import reconstruct, stationary_initialization


def test_turning_trajectory_and_rotational_lever_arm() -> None:
    t = np.linspace(0, 1, 101)
    omega = np.pi / 2
    gyro = np.tile([0, 0, omega], (101, 1))
    transform = np.eye(4)
    transform[0, 3] = 1
    p, r, _ = reconstruct(
        t,
        np.zeros((101, 3)),
        gyro,
        Rotation.identity(),
        np.zeros(3),
        np.zeros(3),
        radar_time=t,
        radar_velocity=np.tile([2, omega, 0], (101, 1)),
        imu_from_radar=transform,
    )
    assert_allclose(p[-1], [2 / omega, 2 / omega, 0], atol=2e-5)
    assert_allclose(r[-1].apply([1, 0, 0]), [0, 1, 0], atol=1e-12)


def test_stationary_imu_tilt_and_bias() -> None:
    t = np.linspace(0, 1, 101)
    physical = Rotation.from_rotvec([0.1, -0.2, 0])
    accel = np.tile(physical.inv().apply([0, 0, 9.81]), (101, 1))
    gyro = np.tile([0.01, -0.02, 0.003], (101, 1))
    r, bg, ba = stationary_initialization(accel, gyro, np.zeros((20, 3)))
    p, _, _ = reconstruct(t, accel, gyro, r, bg, ba)
    assert_allclose(p, 0, atol=1e-12)


def test_dropouts_fail_explicitly() -> None:
    t = np.linspace(0, 1, 101)
    with pytest.raises(ValueError, match="age"):
        reconstruct(
            t,
            np.zeros((101, 3)),
            np.zeros((101, 3)),
            Rotation.identity(),
            np.zeros(3),
            np.zeros(3),
            radar_time=np.array([0.0]),
            radar_velocity=np.zeros((1, 3)),
            imu_from_radar=np.eye(4),
            max_radar_age=0.2,
        )
    with pytest.raises(ValueError, match="gates"):
        stationary_initialization(
            np.tile([0, 0, 9.81], (20, 1)), np.zeros((20, 3)), np.ones((20, 3))
        )


def test_constant_acceleration_imu_integration() -> None:
    t = np.linspace(0, 2, 201)
    p, _, _ = reconstruct(
        t,
        np.tile([1, 0, 9.80665], (201, 1)),
        np.zeros((201, 3)),
        Rotation.identity(),
        np.zeros(3),
        np.zeros(3),
    )
    assert_allclose(p[-1], [2, 0, 0], atol=1e-12)


def test_metric_rigid_invariance_without_scale_fitting() -> None:
    t = np.linspace(0, 12, 121)
    p = np.column_stack([np.sin(t), np.cos(t), t / 10])
    r = Rotation.identity(len(t))
    rigid = Rotation.from_rotvec([0.1, 0.2, 0.3])
    gt = rigid.apply(p) + [5, -2, 4]
    gr = rigid * r
    metrics, _ = evaluate_trajectory(t, p, r, gt, gr)
    assert metrics["ate_se3_rmse_m"] < 1e-12
    assert metrics["initial_pose_position_rmse_m"] < 1e-12
    assert metrics["rpe"]["1"]["translation_rmse_m"] < 1e-12
    scaled, _ = evaluate_trajectory(t, 2 * p, r, gt, gr)
    assert scaled["ate_se3_rmse_m"] > 0.5


def test_optional_coasting_acceleration_and_reacquisition():
    t = np.linspace(0, 2, 201)
    threshold = 0.5
    start = t[np.flatnonzero(t > threshold)[0]]
    duration = 1.5 - start
    p, _, _ = reconstruct(
        t,
        np.tile([1, 0, 9.80665], (len(t), 1)),
        np.zeros((len(t), 3)),
        Rotation.identity(),
        np.zeros(3),
        np.zeros(3),
        radar_time=np.array([0.0, 1.5]),
        radar_velocity=np.array([[1.0, 0, 0], [1 + duration, 0, 0]]),
        imu_from_radar=np.eye(4),
        max_radar_age=2.0,
        inertial_coast_after_s=threshold,
    )
    assert_allclose(p[150], [start + duration + 0.5 * duration**2, 0, 0], atol=1e-12)
    assert_allclose(p[-1], [p[150, 0] + (1 + duration) * 0.5, 0, 0], atol=1e-12)
    assert np.max(np.linalg.norm(np.diff(p, axis=0), axis=1)) < 0.021


def test_optional_coasting_preserves_nominal_turns():
    t = np.linspace(0, 1, 101)
    args = (
        t,
        np.tile([0, 0, 9.80665], (len(t), 1)),
        np.tile([0, 0, 0.2], (len(t), 1)),
        Rotation.identity(),
        np.zeros(3),
        np.zeros(3),
    )
    kwargs = dict(
        radar_time=t, radar_velocity=np.tile([1, 0, 0], (len(t), 1)), imu_from_radar=np.eye(4)
    )
    original = reconstruct(*args, **kwargs)
    coast = reconstruct(*args, **kwargs, inertial_coast_after_s=0.6)
    assert_allclose(coast[0], original[0], atol=0, rtol=0)
    assert_allclose(coast[1].as_quat(), original[1].as_quat(), atol=0, rtol=0)


def test_coasting_velocity_stays_in_world_axes_during_yaw():
    t = np.linspace(0, 1, 101)
    p, r, _ = reconstruct(
        t,
        np.tile([0, 0, 9.80665], (len(t), 1)),
        np.tile([0, 0, 1.0], (len(t), 1)),
        Rotation.identity(),
        np.zeros(3),
        np.zeros(3),
        radar_time=np.array([0.0]),
        radar_velocity=np.array([[1.0, 0, 0]]),
        imu_from_radar=np.eye(4),
        max_radar_age=2.0,
        inertial_coast_after_s=0.5,
    )
    start = np.flatnonzero(t > 0.5)[0]
    expected = p[start] + (t[-1] - t[start]) * np.array([np.cos(t[start]), np.sin(t[start]), 0])
    assert_allclose(p[-1], expected, atol=1e-12)
    assert_allclose(r[-1].as_rotvec(), [0, 0, 1], atol=1e-12)


def test_explicit_moving_initial_velocity_for_inertial_control():
    t = np.linspace(0, 1, 101)
    p, _, _ = reconstruct(
        t,
        np.tile([0, 0, 9.80665], (len(t), 1)),
        np.zeros((len(t), 3)),
        Rotation.identity(),
        np.zeros(3),
        np.zeros(3),
        initial_velocity=np.array([4.0, 0, 0]),
    )
    assert_allclose(p[-1], [4, 0, 0], atol=1e-12)


def test_position_only_metrics_keep_scale_and_height():
    from dsp_project.evaluation import evaluate_positions

    t = np.linspace(0, 20, 401)
    p = np.column_stack([5 * t, np.sin(t), t * 0.1])
    r = Rotation.identity(len(t))
    yaw = Rotation.from_rotvec([0, 0, 0.3])
    gt = yaw.apply(p) + [10, -5, 2]
    metrics, _ = evaluate_positions(t, p, r, t, gt, [1, 0, 0])
    assert metrics["ate_yaw_translation_rmse_m"] < 1e-10
    assert metrics["endpoint_error_m"] < 1e-10
    scaled, _ = evaluate_positions(t, 2 * p, r, t, gt, [1, 0, 0])
    assert scaled["ate_yaw_translation_rmse_m"] > 10
    drift = p.copy()
    drift[:, 2] += t
    bad, _ = evaluate_positions(t, drift, r, t, gt, [1, 0, 0])
    assert bad["endpoint_vertical_error_m"] > 18


def test_per_observation_tilt_gains_apply_only_at_measurement_time():
    from scipy.spatial.transform import Rotation

    t = np.linspace(0, 1, 101)
    a = np.tile([0, 0, 9.80665], (len(t), 1))
    g = np.zeros_like(a)
    initial = Rotation.from_rotvec([0.1, 0, 0])
    obs = np.full_like(a, np.nan)
    obs[50] = a[50]
    gains = np.zeros(len(t))
    args = (t, a, g, initial, np.zeros(3), np.zeros(3))
    _, baseline, _ = reconstruct(*args)
    _, disabled, _ = reconstruct(*args, tilt_measurements=obs, tilt_gain_history=gains)
    assert_allclose(disabled.as_quat(), baseline.as_quat(), atol=1e-15)
    gains[50] = 1.0
    _, corrected, _ = reconstruct(
        *args, tilt_measurements=obs, tilt_gain_history=gains, max_tilt_correction_deg=10
    )
    assert_allclose(corrected[:50].as_quat(), baseline[:50].as_quat(), atol=1e-15)
    assert_allclose(corrected[50:].as_rotvec(), 0, atol=1e-12)
