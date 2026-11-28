import numpy as np
import pytest
from numpy.testing import assert_allclose

from dsp_project.mscrad4r import load_raw_imu, native_rays


def test_msc_imu_excludes_fused_orientation(tmp_path):
    data = np.zeros((3, 13))
    data[:, 0] = np.arange(3)
    data[:, 1] = 1700000000
    data[:, 2] = np.arange(3) * 5000000
    data[:, 3:9] = np.arange(6)
    data[:, 9:] = np.nan  # Fused orientation is never returned as input.
    p = tmp_path / "IMU.txt"
    np.savetxt(p, data)
    t, a, g = load_raw_imu(p)
    assert_allclose(a, np.tile([0, 1, 2], (3, 1)))
    assert_allclose(g, np.tile([3, 4, 5], (3, 1)))
    assert_allclose(np.diff(t), 0.005, atol=2e-7)
    data[2, 2] = data[1, 2]
    np.savetxt(p, data)
    with pytest.raises(ValueError, match="Nonmonotonic"):
        load_raw_imu(p)


def test_native_pcd_angles_define_radar_rays():
    c = np.array([(0, 0), (90, 0), (0, 90)], dtype=[("alpha", "f8"), ("beta", "f8")])
    assert_allclose(native_rays(c), [[0, 0, 1], [1, 0, 0], [0, 1, 0]], atol=1e-15)


def test_native_angles_are_projected_not_spherical():
    c = np.array([(45, 45), (135, -45)], dtype=[("alpha", "f8"), ("beta", "f8")])
    assert_allclose(native_rays(c), np.array([[1, 1, 1], [1, 1, -1]]) / np.sqrt(3), atol=1e-15)


def test_moving_bootstrap_compensates_acceleration():
    import json
    from pathlib import Path

    from scipy.spatial.transform import Rotation

    from dsp_project.mscrad4r import moving_initialization

    cfg = json.loads(Path("configs/msc_evaluation.json").read_text())
    t = np.linspace(0, 7, 1401)
    rt = np.arange(0, 7, 0.05)
    physical = Rotation.from_rotvec([0.08, -0.1, 0])
    a = np.tile(physical.inv().apply([1.0, 0, 9.80665]), (len(t), 1))
    g = np.zeros_like(a)
    velocity = physical.inv().apply(np.column_stack([3 + rt, np.zeros((len(rt), 2))]))
    cov = np.tile(np.eye(3) * 0.01, (len(rt), 1, 1))
    k, r, v, p, _, _ = moving_initialization(t, a, g, rt, velocity, cov, np.eye(4), cfg)
    assert_allclose(r.apply(physical.inv().apply([0, 0, 1])), [0, 0, 1], atol=1e-12)
    assert_allclose(v, r.apply(velocity[np.searchsorted(rt, t[k], side="right") - 1]), atol=1e-12)
    assert np.linalg.eigvalsh(p).min() > 0


def test_geodetic_reference_to_enu_axes_and_metres():
    from dsp_project.mscrad4r import geodetic_enu

    fix = np.array([[0.0, 0, 0], [0, 0, 2], [0, 0.00001, 0], [0.00001, 0, 0]])
    enu = geodetic_enu(fix)
    assert_allclose(enu[0], 0, atol=1e-12)
    assert_allclose(enu[1], [0, 0, 2], atol=1e-12)
    assert_allclose(enu[2, :2], [1.11319491, 0], atol=1e-7)
    assert_allclose(enu[3, :2], [0, 1.10574276], atol=1e-7)


def test_moving_bootstrap_transports_gravity_and_rotational_lever_velocity():
    import json
    from pathlib import Path

    from scipy.spatial.transform import Rotation

    from dsp_project.mscrad4r import moving_initialization

    cfg = json.loads(Path("configs/msc_evaluation.json").read_text())
    t = np.arange(0, 7.001, 0.005)
    rt = np.arange(0, 7, 0.05)
    tilt = Rotation.from_rotvec([0.08, -0.1, 0])
    omega = np.array([0, 0, 0.2])
    # Constant world velocity and yaw rate: body velocity changes by transport only.
    r = tilt * Rotation.from_rotvec(t[:, None] * omega)
    rr = tilt * Rotation.from_rotvec(rt[:, None] * omega)
    a = r.inv().apply(np.tile([0, 0, 9.80665], (len(t), 1)))
    g = np.tile(omega, (len(t), 1))
    ir = np.eye(4)
    ir[:3, :3] = Rotation.from_rotvec([0.2, 0.4, -0.1]).as_matrix()
    ir[:3, 3] = [1.4, -0.02, -0.94]
    vi = rr.inv().apply(np.tile([8.0, 0, 0], (len(rt), 1)))
    velocity = (vi + np.cross(omega, ir[:3, 3])) @ ir[:3, :3]
    cov = np.tile(np.eye(3) * 0.01, (len(rt), 1, 1))
    k, init, v, _, _, _ = moving_initialization(t, a, g, rt, velocity, cov, ir, cfg)
    assert_allclose(init.apply(r[k].inv().apply([0, 0, 1])), [0, 0, 1], atol=2e-6)
    assert_allclose(np.linalg.norm(v), 8, atol=1e-12)
