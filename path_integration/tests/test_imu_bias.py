import numpy as np
from numpy.testing import assert_allclose

from dsp_project.gyro_calibration import integrate_gyro
from dsp_project.imu_bias import BiasWindows, fit_bias


def make_motion():
    t = np.arange(0, 12.001, 0.01)
    omega = np.column_stack([0.1 * np.sin(t), 0.12 * np.cos(0.7 * t), 0.2 + 0.05 * np.sin(t)])
    q = integrate_gyro(t, omega, np.zeros(3))
    bg = np.array([0.002, -0.001, 0.003])
    ba = np.array([0.03, -0.02, 0.05])
    world_acc = np.tile([0.3, 0.1, 0.0], (len(t), 1))
    force = q.inv().apply(world_acc + [0, 0, 9.80665]) + ba
    world_v = np.column_stack([4 + 0.3 * t, 0.1 * t, np.zeros_like(t)])
    ir = np.eye(4)
    ir[:3, 3] = [1.4, 0, -0.94]
    vr = q.inv().apply(world_v) + np.cross(omega, ir[:3, 3])
    starts = np.arange(0, 11, 1.0)
    ends = starts + 1
    data = BiasWindows(t, force, omega + bg, t, vr, ir, starts, ends)
    return data, bg, ba


def test_integrated_bias_equation_with_known_motion_and_lever_arm():
    data, bg, ba = make_motion()
    assert_allclose(data.gravity(bg, ba), np.tile([0, 0, 9.80665], (11, 1)), atol=2e-12)
    assert np.linalg.norm(data.gravity(np.zeros(3), np.zeros(3)) - [0, 0, 9.80665]) > 0.1


def test_conditionally_identifiable_gyro_bias_is_recovered_synthetically():
    data, bg, ba = make_motion()
    # Known accelerometer calibration isolates gyro-bias recovery from tilt/bias ambiguity.
    data.accel -= ba
    result = fit_bias(data, np.ones(11, bool), "free_bg_zero_ba", max_nfev=20)
    assert result["success"]
    assert_allclose(result["gyro_bias_rad_s"], bg, atol=2e-7)
    assert result["fit"]["gravity_residual_rmse_m_s2"] < 1e-6


def test_gravity_only_cannot_observe_yaw_gyro_bias_without_motion_information():
    t = np.arange(0, 8.01, 0.01)
    a = np.tile([0, 0, 9.80665], (len(t), 1))
    w = np.zeros_like(a)
    start = np.arange(0, 7.0)
    end = start + 1
    data = BiasWindows(t, a, w, t, np.zeros_like(a), np.eye(4), start, end)
    assert_allclose(
        data.gravity([0, 0, 0.01], np.zeros(3)), data.gravity(np.zeros(3), np.zeros(3)), atol=1e-12
    )


def test_inter_window_imu_gaps_cannot_define_a_common_gravity_gauge():
    import pytest

    t = np.r_[np.linspace(0, 1, 101), np.linspace(2, 3, 101)]
    a = np.tile([0, 0, 9.80665], (len(t), 1))
    with pytest.raises(ValueError, match="inter-window IMU gap"):
        BiasWindows(
            t,
            a,
            np.zeros_like(a),
            t,
            np.zeros_like(a),
            np.eye(4),
            np.array([0.0, 2.0]),
            np.array([1.0, 3.0]),
        )
