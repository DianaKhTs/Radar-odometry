import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from dsp_project.gyro_calibration import integrate_gyro
from dsp_project.imu_bias import BiasWindows
from dsp_project.radar_calibration import CalibrationWindows, corrected_transform, fit_calibration


def motion():
    t = np.linspace(0, 12, 1201)
    omega = np.column_stack([0.2 * np.sin(t), 0.18 * np.cos(0.7 * t), 0.3 + 0.1 * np.sin(0.5 * t)])
    q = integrate_gyro(t, omega, np.zeros(3))
    vw = np.column_stack([5 + 2 * np.sin(0.7 * t), np.cos(0.9 * t), 0.5 * np.sin(1.3 * t)])
    aw = np.column_stack([1.4 * np.cos(0.7 * t), -0.9 * np.sin(0.9 * t), 0.65 * np.cos(1.3 * t)])
    a = q.inv().apply(aw + [0, 0, 9.80665])
    ir = np.eye(4)
    ir[:3, :3] = Rotation.from_rotvec([0.1, 0.3, -0.2]).as_matrix()
    ir[:3, 3] = [1.4, 0, -0.94]
    return t, a, omega, q, vw, ir


def test_nominal_equivalence_and_rotation_lever_time_jacobians():
    t, a, w, q, vw, ir = motion()
    vr = (q.inv().apply(vw) + np.cross(w, ir[:3, 3])) @ ir[:3, :3]
    # Offset queries avoid the nondifferentiable piecewise interpolation knots.
    starts = np.arange(1.003, 10, 0.5)
    ends = starts + 0.5
    windows = BiasWindows(t, a, w, t, vr, ir, starts, ends)
    problem = CalibrationWindows(windows, t, vr)
    assert_allclose(
        problem.gravity(np.zeros(3), np.zeros(3)),
        windows.gravity(np.zeros(3), np.zeros(3)),
        atol=1e-12,
    )
    jac = problem.calibration_jacobian()
    numerical = []
    for j in range(7):
        x = np.eye(7)[j] * 1e-6
        plus = problem.gravity(np.zeros(3), np.zeros(3), x[:3], x[3:6], x[6])
        minus = problem.gravity(np.zeros(3), np.zeros(3), -x[:3], -x[3:6], -x[6])
        numerical.append((plus - minus).ravel() / 2e-6)
    assert_allclose(jac, np.column_stack(numerical), atol=2e-8, rtol=2e-6)
    with pytest.raises(ValueError, match="outside validated support"):
        problem.radar_endpoints(0.21)


def test_known_rotation_and_radar_timestamp_shift_are_recovered():
    t, a, w, q, vw, ir = motion()
    delta = np.array([0.008, -0.012, 0.006])
    truth = corrected_transform(ir, delta, np.zeros(3))
    vr = (q.inv().apply(vw) + np.cross(w, truth[:3, 3])) @ truth[:3, :3]
    tau = 0.04
    recorded_time = t - tau
    starts = np.arange(1, 10, 0.5)
    ends = starts + 0.5
    windows = BiasWindows(t, a, w, recorded_time, vr, ir, starts, ends)
    problem = CalibrationWindows(windows, recorded_time, vr)
    at_truth = problem.gravity(np.zeros(3), np.zeros(3), delta, np.zeros(3), tau)
    expected = q[100].inv().apply([0, 0, 9.80665])
    assert_allclose(at_truth, np.tile(expected, (len(starts), 1)), atol=2e-5)
    fit = fit_calibration(
        problem, np.ones(len(starts), bool), dict(rotation=True, time=True), max_nfev=35
    )
    assert fit["success"] and not fit["bound_hit"]
    assert_allclose(fit["rotation_delta_imu_rad"], delta, atol=2e-4)
    assert abs(fit["radar_assignment_shift_s"] - tau) < 2e-4


def test_pure_yaw_cannot_observe_vertical_lever_component():
    t = np.linspace(0, 8, 801)
    w = np.tile([0, 0, 0.2], (len(t), 1))
    a = np.tile([0, 1.6, 9.80665], (len(t), 1))
    vr = np.tile([8, 0, 0], (len(t), 1))
    starts = np.arange(1, 7, 0.5)
    ends = starts + 0.5
    windows = BiasWindows(t, a, w, t, vr, np.eye(4), starts, ends)
    problem = CalibrationWindows(windows, t, vr)
    assert_allclose(problem.calibration_jacobian()[:, 5], 0, atol=1e-14)
    transform = corrected_transform(np.eye(4), [0.01, 0.02, 0.03], [0.1, 0.2, 0.3])
    assert_allclose(transform[:3, 3], [0.1, 0.2, 0.3])


def test_time_derivative_is_resolved_at_large_unix_epochs():
    t, a, w, q, vw, ir = motion()
    vr = (q.inv().apply(vw) + np.cross(w, ir[:3, 3])) @ ir[:3, :3]
    origin = 1_680_000_000.0
    starts = np.arange(1.003, 10, 0.5) + origin
    ends = starts + 0.5
    windows = BiasWindows(t + origin, a, w, t + origin, vr, ir, starts, ends)
    problem = CalibrationWindows(windows, t + origin, vr)
    eps = 1e-7
    numeric = (
        problem.gravity(np.zeros(3), np.zeros(3), lag=eps)
        - problem.gravity(np.zeros(3), np.zeros(3), lag=-eps)
    ).ravel() / (2 * eps)
    assert np.linalg.norm(numeric) > 0.1
    assert_allclose(numeric, problem.calibration_jacobian()[:, 6], atol=2e-7, rtol=2e-5)


def test_reflector_projection_units_distortion_and_positive_depth():
    from dsp_project.radar_calibration import project_reflectors

    xyz = np.array([[0.0, 0, 2], [1.0, 0, 2]])
    k = np.array([400.0, 400, 320, 240])
    assert_allclose(project_reflectors(xyz, np.eye(4), k), [[320, 240], [520, 240]])
    assert_allclose(project_reflectors(xyz, np.eye(4), k, [0.1, 0, 0, 0]), [[320, 240], [525, 240]])
    with pytest.raises(ValueError, match="behind camera"):
        project_reflectors(np.array([[0, 0, -1]]), np.eye(4), k)
