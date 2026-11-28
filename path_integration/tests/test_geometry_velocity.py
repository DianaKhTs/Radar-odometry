import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from dsp_project.geometry_velocity import (
    correlated_doppler_covariance,
    fuse_velocity,
    temporal_velocity_prior,
    transverse_prior,
)


def test_shared_noise_does_not_disappear_by_duplicating_returns():
    rng = np.random.default_rng(19)
    xyz = rng.normal(size=(100, 3))
    groups = np.arange(100) % 8
    weights = np.ones(100)
    c = correlated_doppler_covariance(xyz, weights, groups, 0.1)
    doubled = correlated_doppler_covariance(
        np.tile(xyz, (2, 1)), np.tile(weights, 2), np.tile(groups, 2), 0.1
    )
    assert_allclose(c, doubled, atol=1e-15)
    assert np.linalg.eigvalsh(c).min() > 0
    assert_allclose(correlated_doppler_covariance(xyz, weights, groups, 0), 0)


def test_weak_direction_gets_more_prior_influence_and_posterior_is_psd():
    c = np.diag([0.01, 0.01, 1.0])
    v, p, k = fuse_velocity(np.ones(3), c, np.eye(3), np.zeros(3), np.eye(3) * 0.1)
    assert k[2, 2] > k[0, 0]
    assert v[2] < v[0]
    assert_allclose(p, p.T, atol=1e-15)
    assert np.linalg.eigvalsh(p).min() > 0
    with pytest.raises(ValueError, match="Positive definite"):
        fuse_velocity(np.ones(3), c, np.eye(3), np.zeros(3), np.zeros((3, 3)))


def test_finite_vehicle_constraint_preserves_uphill_motion_and_rotational_origin():
    ir = np.eye(4)
    ir[:3, :3] = Rotation.from_rotvec([0.1, 0.2, -0.1]).as_matrix()
    ir[:3, 3] = [1.4, 0, -0.94]
    vi = Rotation.from_euler("xyz", [2, -3, 1], degrees=True).as_matrix()
    point = np.array([-1.0, 0, -0.8])
    omega = np.array([0.1, 0.05, 0.2])
    true_v_vehicle = np.array([8.0, 0, 0])
    vel_imu = vi.T @ true_v_vehicle - np.cross(omega, point)
    vel_radar = ir[:3, :3].T @ (vel_imu + np.cross(omega, ir[:3, 3]))
    cfg = dict(lateral_std_m_s=0.3, normal_std_m_s=0.15, frame_std_deg=3, point_std_m=1.0)
    h, y, r = transverse_prior(ir, vi, point, omega, np.eye(3) * 0.0001, 8.0, cfg, [1, 2])
    assert_allclose(h @ vel_radar, y, atol=1e-14)
    fused, _, _ = fuse_velocity(vel_radar, np.eye(3), h, y, r)
    recovered = vi @ (ir[:3, :3] @ fused - np.cross(omega, ir[:3, 3]) + np.cross(omega, point))
    assert_allclose(recovered, true_v_vehicle, atol=1e-14)
    world_from_vehicle = Rotation.from_euler("y", -8, degrees=True)
    assert_allclose(world_from_vehicle.apply(recovered)[2], 8 * np.sin(np.deg2rad(8)), atol=1e-14)


def test_strong_measurements_can_override_normal_motion_prior():
    cfg = dict(lateral_std_m_s=0.3, normal_std_m_s=0.15, frame_std_deg=0, point_std_m=0.0)
    h, y, r = transverse_prior(
        np.eye(4), np.eye(3), np.zeros(3), np.zeros(3), np.eye(3) * 1e-10, 5, cfg, [2]
    )
    v, _, _ = fuse_velocity(np.array([5.0, 0, 0.8]), np.eye(3) * 1e-6, h, y, r)
    assert v[2] > 0.799


def test_temporal_prior_transports_velocity_and_lever_without_flattening():
    ir = np.eye(4)
    ir[:3, 3] = [1.4, 0, -0.94]
    d = Rotation.from_rotvec([0.08, -0.03, 0.2]).as_matrix()
    w0 = np.array([0, 0.02, 0.2])
    w1 = np.array([0.1, 0.05, 0.15])
    previous = np.array([8.0, 0.2, 0.7])
    expected = d @ (previous - np.cross(w0, ir[:3, 3])) + np.cross(w1, ir[:3, 3])
    v, c = temporal_velocity_prior(previous, np.eye(3) * 0.01, ir, d, w0, w1, 0.07, 3.0)
    assert_allclose(v, expected)
    assert np.linalg.eigvalsh(c).min() >= 0.01


def test_covariance_model_does_not_fabricate_rank_missing_information():
    xyz = np.array([[1.0, 0, 0], [0, 0, 1], [1, 0, 1], [2, 0, 1]])
    with pytest.raises(ValueError, match="Rank-deficient"):
        correlated_doppler_covariance(xyz, np.ones(4), np.arange(4), 0.1)
