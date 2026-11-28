import numpy as np
import pytest

from dsp_project.inertial_velocity import (
    acceleration_integrals,
    gap_smoothing_profile,
    innovation_scale,
)
from dsp_project.offline_velocity import smooth_velocity


def test_constant_turn_with_rotational_lever_arm():
    from scipy.spatial.transform import Rotation

    from dsp_project.offline_velocity import radar_to_world

    t = np.linspace(0, 2, 2001)
    omega = np.tile([0.0, 0.0, 0.2], (len(t), 1))
    rotation = Rotation.from_rotvec(omega * t[:, None])
    transform = np.eye(4)
    transform[:3, 3] = [1.0, 0.0, 0.0]
    radar_body = np.tile([2.0, 0.2, 0.0], (len(t), 1))
    world_v = radar_to_world(t, radar_body, np.ones(len(t), bool), t, omega, rotation, transform)
    # IMU origin follows radius10m circle; accelerometer includes +g support force.
    specific_force = np.tile([0.0, 0.4, 9.80665], (len(t), 1))
    acceleration = rotation.apply(specific_force) + [0, 0, -9.80665]
    dv, _ = acceleration_integrals(t, acceleration, np.array([t[0], t[-1]]))
    np.testing.assert_allclose(world_v[-1] - world_v[0], dv[-1], atol=3e-9)


def test_exact_acceleration_integrals_on_irregular_clock():
    t = np.array([0.0, 0.1, 0.4, 1.0, 2.0])
    a = np.column_stack([2 + 3 * t, np.zeros(len(t)), np.zeros(len(t))])
    q = np.array([0.0, 0.17, 0.63, 1.5, 2.0])
    dv, dp = acceleration_integrals(t, a, q)
    np.testing.assert_allclose(dv[:, 0], 2 * q + 1.5 * q * q)
    np.testing.assert_allclose(dp[:, 0], q * q + 0.5 * q**3)
    with pytest.raises(ValueError):
        acceleration_integrals(t, a, [-0.1])


def test_correlated_bias_uncertainty_grows_and_gap_profile_is_local():
    scale = innovation_scale(
        np.array([0.1, 1.0]),
        np.zeros((2, 3)),
        radar_sigma=0.3,
        accel_density=0.01,
        bias_sigma=0.2,
        tilt_sigma_rad=0.02,
        timing_sigma_s=0.01,
        acceleration_scale=3,
    )
    assert scale[1] > scale[0] > 0.6
    t = np.r_[np.arange(0, 1, 0.05), np.arange(1.5, 3, 0.05)]
    tau = gap_smoothing_profile(t)
    assert tau[0] == 0.3 and tau[-1] == 0.3 and tau.max() == 1


def test_default_smoother_control_and_constant_velocity():
    t = np.linspace(0, 2, 41)
    y = np.tile([2.0, -1.0, 0.4], (len(t), 1))
    q = np.ones(len(t)) * 0.05
    kwargs = dict(tau_s=0.3, order=1, loss="huber")
    a, _ = smooth_velocity(t, y, q, **kwargs)
    b, _ = smooth_velocity(t, y, q, derivative_scale=np.ones(len(t) - 1), **kwargs)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(a, y, atol=1e-12)
