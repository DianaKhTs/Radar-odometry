import copy

import numpy as np
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from dsp_project.eskf import ESKF


def test_measurement_jacobian_finite_difference() -> None:
    f = ESKF(
        Rotation.from_rotvec([0.2, -0.1, 0.3]),
        np.array([0.01, -0.02, 0.03]),
        np.zeros(3),
        np.full(12, 0.001),
    )
    f.velocity = np.array([4.0, -0.3, 0.2])
    tr = np.eye(4)
    tr[:3, :3] = Rotation.from_rotvec([0.01, -0.03, 0.1]).as_matrix()
    tr[:3, 3] = [0.1, -0.2, 0.3]
    gyro = np.array([0.2, 0.3, -0.4])
    h, j = f.prediction(gyro, tr)
    eps = 1e-6
    numerical = np.zeros((3, 15))
    for i in range(15):
        g = copy.deepcopy(f)
        delta = np.zeros(15)
        delta[i] = eps
        g.position += delta[:3]
        g.velocity += delta[3:6]
        g.rotation = g.rotation * Rotation.from_rotvec(delta[6:9])
        g.gyro_bias += delta[9:12]
        g.accel_bias += delta[12:15]
        numerical[:, i] = (g.prediction(gyro, tr)[0] - h) / eps
    assert_allclose(numerical, j, atol=3e-6)


def test_stationary_filter_psd_and_vertical_bias_recovery() -> None:
    f = ESKF(Rotation.identity(), np.zeros(3), np.zeros(3), np.full(12, 0.0001))
    for k in range(1500):
        f.propagate(np.array([0.0, 0, 9.90665]), np.zeros(3), 0.01)
        if k % 10 == 0:
            f.update(np.zeros(3), np.eye(3) * 0.01**2, np.zeros(3), np.eye(4))
    assert abs(f.accel_bias[2] - 0.1) < 0.005
    assert np.linalg.norm(f.velocity) < 0.005
    assert np.linalg.eigvalsh(f.covariance).min() > -1e-12
    assert_allclose(f.rotation.as_matrix().T @ f.rotation.as_matrix(), np.eye(3), atol=1e-12)


def test_gated_measurement_preserves_state() -> None:
    f = ESKF(Rotation.identity(), np.zeros(3), np.zeros(3), np.ones(12) * 0.001)
    prior = f.covariance.copy()
    update = f.update(np.ones(3) * 100, np.eye(3) * 0.01, np.zeros(3), np.eye(4))
    assert not update["accepted"]
    assert_allclose(f.velocity, 0)
    assert_allclose(f.covariance, prior)


def test_process_covariance_matches_finite_difference_transition() -> None:
    f = ESKF(
        Rotation.from_rotvec([0.1, -0.2, 0.3]),
        np.array([0.01, 0.02, -0.01]),
        np.array([0.02, -0.03, 0.01]),
        np.zeros(12),
    )
    f.velocity = np.array([3.0, 0.5, -0.1])
    prior = f.covariance.copy()
    dt = 1e-5
    eps = 1e-6
    ac = np.array([0.1, -0.2, 9.8])
    gyro = np.array([0.2, 0.3, -0.4])
    nominal = copy.deepcopy(f)
    nominal.propagate(ac, gyro, dt)
    jac = np.empty((15, 15))
    for i in range(15):
        pert = copy.deepcopy(f)
        d = np.zeros(15)
        d[i] = eps
        pert.position += d[:3]
        pert.velocity += d[3:6]
        pert.rotation = pert.rotation * Rotation.from_rotvec(d[6:9])
        pert.gyro_bias += d[9:12]
        pert.accel_bias += d[12:15]
        pert.propagate(ac, gyro, dt)
        error = np.r_[
            pert.position - nominal.position,
            pert.velocity - nominal.velocity,
            (nominal.rotation.inv() * pert.rotation).as_rotvec(),
            pert.gyro_bias - nominal.gyro_bias,
            pert.accel_bias - nominal.accel_bias,
        ]
        jac[:, i] = error / eps
    assert_allclose(nominal.covariance, jac @ prior @ jac.T, atol=2e-10)


def test_event_stream_only_fuses_fresh_measurements_and_can_freeze_bias() -> None:
    from dsp_project.fusion_experiment import filter_stream

    t = np.linspace(0, 2, 201)
    rt = np.array([0.0, 0.3, 0.6, 1.5, 2.0])
    bias = np.array([0.01, -0.02, 0.003])
    _, _, diag = filter_stream(
        t,
        np.tile([0, 0, 9.80665], (201, 1)),
        np.tile(bias, (201, 1)),
        rt,
        np.zeros((5, 3)),
        np.tile(np.eye(3) * 0.01, (5, 1, 1)),
        Rotation.identity(),
        bias,
        np.zeros(3),
        np.eye(4),
        np.full(12, 0.001),
        np.eye(3) * 1e-6,
        16.266236,
        freeze_gyro_bias=True,
    )
    assert len(diag["updates"]) == 5
    assert_allclose(diag["final_gyro_bias"], bias)
    assert diag["min_covariance_eigenvalue"] > -1e-12


def test_continuous_noise_density_variance_is_independent_of_sample_rate() -> None:
    # Brownian integral variance is density² * elapsed time, not density² / dt.
    for group, state_slice in [
        (0, slice(3, 6)),
        (1, slice(6, 9)),
        (2, slice(9, 12)),
        (3, slice(12, 15)),
    ]:
        for dt in (0.01, 0.02):
            densities = np.zeros(12)
            densities[3 * group : 3 * group + 3] = 0.001
            f = ESKF(
                Rotation.identity(),
                np.zeros(3),
                np.zeros(3),
                densities,
                covariance=np.zeros((15, 15)),
            )
            for _ in range(round(1 / dt)):
                f.propagate(np.zeros(3), np.zeros(3), dt)
            assert_allclose(np.diag(f.covariance)[state_slice], 1e-6, rtol=1e-12)
            if group == 0:
                assert_allclose(np.diag(f.covariance)[:3], 1e-6 / 3, rtol=2e-4)


def test_filter_stream_explicit_initial_world_velocity():
    from dsp_project.fusion_experiment import filter_stream

    t = np.linspace(0, 1, 101)
    p, _, _ = filter_stream(
        t,
        np.tile([0, 0, 9.80665], (len(t), 1)),
        np.zeros((len(t), 3)),
        np.array([0.0]),
        np.array([[4.0, 0, 0]]),
        np.eye(3)[None] * 0.01,
        Rotation.identity(),
        np.zeros(3),
        np.zeros(3),
        np.eye(4),
        np.zeros(12),
        np.zeros((3, 3)),
        16.0,
        initial_velocity=np.array([4.0, 0, 0]),
    )
    assert_allclose(p[-1], [4, 0, 0], atol=1e-12)
