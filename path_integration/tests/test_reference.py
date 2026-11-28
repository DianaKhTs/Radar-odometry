import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from dsp_project.reference import Reference
from dsp_project.velocity import fit_ransac_velocity, fit_robust_velocity


def test_reference_turning_lever_arm_and_axes() -> None:
    t = np.linspace(0, 1, 11)
    r = Rotation.from_euler("z", (0.5 * t)[:, None])
    ref = Reference(t, np.zeros((11, 3)), r, r.apply(np.tile([2.0, 0, 0], (11, 1))))
    extrinsic = np.eye(4)
    extrinsic[:3, :3] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    extrinsic[:3, 3] = [1, 0, 0]
    result = ref.radar_velocity(t[1:-1], extrinsic)
    assert_allclose(result, np.tile([0.5, -2, 0], (9, 1)), atol=1e-12)
    with pytest.raises(ValueError, match="extrapolation"):
        ref.radar_velocity(np.array([-1.0]), extrinsic)


def test_reference_gap_mask() -> None:
    t = np.array([0.0, 0.1, 0.2, 0.9, 1.0, 1.1])
    ref = Reference(t, np.zeros((6, 3)), Rotation.identity(6), np.zeros((6, 3)))
    assert not ref.valid_times(np.array([0.5]))[0]


def test_ransac_and_welsch_reject_outliers() -> None:
    rng = np.random.default_rng(42)
    xyz = rng.normal(size=(500, 3))
    u = xyz / np.linalg.norm(xyz, axis=1)[:, None]
    truth = np.array([5.0, -0.4, 0.2])
    d = -u @ truth + rng.normal(0, 0.01, len(xyz))
    d[:50] += 4
    fit = fit_ransac_velocity(xyz, d, rng=np.random.default_rng(9))
    assert_allclose(fit.velocity, truth, atol=0.005)
    robust, converged, _ = fit_robust_velocity(xyz, d, loss="welsch", loss_scale=0.25)
    assert converged
    assert_allclose(robust.velocity, truth, atol=0.005)
