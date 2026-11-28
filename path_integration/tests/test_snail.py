from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

from dsp_project.pcd import read_pcd
from dsp_project.snail import load_imu, load_transforms, scan_paths
from dsp_project.velocity import fit_robust_velocity, fit_velocity


def test_binary_pcd_and_truncation(tmp_path: Path) -> None:
    header = (
        b"FIELDS x doppler\nSIZE 4 4\nTYPE F F\nCOUNT 1 1\n"
        b"WIDTH 2\nHEIGHT 1\nPOINTS 2\nDATA binary\n"
    )
    path = tmp_path / "sample.pcd"
    path.write_bytes(header + np.array([[1, -3], [2, -4]], dtype="<f4").tobytes())
    assert_allclose(read_pcd(path)["doppler"], [-3, -4])
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="payload"):
        read_pcd(path)


def test_imu_excludes_orientation_and_rejects_bad_time(tmp_path: Path) -> None:
    data = np.zeros((3, 11))
    data[:, 0] = [1, 2, 3]
    data[:, 3] = 9.81
    data[:, 7:] = np.nan  # Orientation is explicitly not an estimator input.
    path = tmp_path / "imu.txt"
    np.savetxt(path, data)
    _, accel, gyro = load_imu(path)
    assert accel.shape == gyro.shape == (3, 3)
    data[2, 0] = 2
    np.savetxt(path, data)
    with pytest.raises(ValueError, match="timestamps"):
        load_imu(path)


def test_transform_direction(tmp_path: Path) -> None:
    path = tmp_path / "tf.launch"
    path.write_text(
        '<launch><node type="static_transform_publisher" '
        'args="1 2 3 0 0 0 1 /body /radar 100" /></launch>'
    )
    transform = load_transforms(path)["body_T_radar"]
    assert_allclose(transform @ [0, 0, 0, 1], [1, 2, 3, 1])


def test_scan_index_mismatch(tmp_path: Path) -> None:
    (tmp_path / "times.txt").write_text("1.0\n2.0\n")
    with pytest.raises(ValueError, match="mismatch"):
        scan_paths(tmp_path)


@pytest.mark.parametrize("truth", [[0, 0, 0], [12, -0.4, 0.2]])
def test_velocity_recovery_and_sign(truth: list[float]) -> None:
    xyz = np.array([[1.0, 0, 0], [1, 1, 0], [1, 0, 1], [1, -1, -1]])
    u = xyz / np.linalg.norm(xyz, axis=1)[:, None]
    for sigma in (None, [0.02, 0.03, 0.04, 0.02]):
        assert_allclose(fit_velocity(xyz, -u @ truth, sigma).velocity, truth, atol=1e-12)


def test_degenerate_geometry_and_invalid_sigma() -> None:
    with pytest.raises(ValueError, match="Rank-deficient"):
        fit_velocity([[1, 0, 0]] * 4, [-1] * 4)
    with pytest.raises(ValueError, match="standard deviations"):
        fit_velocity(np.eye(3), [-1] * 3, [1, 0, 1])


def test_cauchy_with_moving_target_outliers() -> None:
    rng = np.random.default_rng(42)
    xyz = rng.normal(size=(600, 3))
    xyz[:, 0] = abs(xyz[:, 0]) + 0.2
    truth = np.array([8.0, -0.2, 0.1])
    d = -(xyz / np.linalg.norm(xyz, axis=1)[:, None]) @ truth
    d += rng.normal(0, 0.02, len(d))
    d[:80] += 5.0
    robust, converged, _ = fit_robust_velocity(xyz, d, loss_scale=0.1)
    assert converged
    assert np.linalg.norm(robust.velocity - truth) < 0.02
    assert np.linalg.norm(fit_velocity(xyz, d).velocity - truth) > 0.3


def test_constant_sigma_is_equivalent_to_ols() -> None:
    rng = np.random.default_rng(5)
    xyz = rng.normal(size=(100, 3))
    d = rng.normal(size=100)
    assert_allclose(
        fit_velocity(xyz, d, np.full(100, 0.25)).velocity, fit_velocity(xyz, d).velocity, atol=1e-12
    )


def test_irls_reports_iteration_limit() -> None:
    rng = np.random.default_rng(4)
    _, converged, count = fit_robust_velocity(
        rng.normal(size=(50, 3)),
        rng.normal(size=50),
        loss_scale=0.1,
        max_iterations=1,
        tolerance=1e-15,
    )
    assert not converged and count == 1
