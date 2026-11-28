import numpy as np
from numpy.testing import assert_allclose

from dsp_project.uncertainty import bearing_jacobians, conditional_covariance, transport_covariance


def test_angle_derivatives() -> None:
    az, el = 0.4, -0.2

    def bearing(a: float, e: float) -> np.ndarray:
        return np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])

    u, ja, je = bearing_jacobians(bearing(az, el)[None, :])
    eps = 1e-6
    assert_allclose(ja[0], (bearing(az + eps, el) - bearing(az - eps, el)) / (2 * eps), atol=1e-9)
    assert_allclose(je[0], (bearing(az, el + eps) - bearing(az, el - eps)) / (2 * eps), atol=1e-9)
    assert_allclose(u[0], bearing(az, el))


def test_noise_propagation_monte_carlo() -> None:
    rng = np.random.default_rng(91)
    xyz = rng.normal(size=(80, 3))
    u = xyz / np.linalg.norm(xyz, axis=1)[:, None]
    w = rng.uniform(0.1, 1, len(xyz))
    sigma = rng.uniform(0.02, 0.1, len(xyz))
    cov = conditional_covariance(xyz, np.array([5.0, 0, 0]), sigma, np.zeros(80), np.zeros(80), w)
    gain = np.linalg.solve(u.T @ (w[:, None] * u), u.T * w)
    errors = gain @ (rng.normal(size=(80, 10000)) * sigma[:, None])
    assert_allclose(np.diag(np.cov(errors)), np.diag(cov), rtol=0.04)
    assert np.linalg.eigvalsh(cov).min() > 0


def test_no_spurious_precision_with_weak_elevation() -> None:
    rng = np.random.default_rng(1)
    xyz = rng.normal(size=(200, 3))
    xyz[:, 2] *= 0.01
    sigma = np.full(200, 0.1)
    c = conditional_covariance(xyz, np.ones(3), sigma, np.zeros(200), np.zeros(200), np.ones(200))
    assert c[2, 2] > 100 * c[0, 0]


def test_lever_arm_covariance_transport() -> None:
    out = transport_covariance(
        np.diag([1.0, 2.0, 3.0]), np.eye(3), np.array([2.0, 0, 0]), np.eye(3) * 0.01
    )
    assert_allclose(out, np.diag([1.0, 2.04, 3.04]))
