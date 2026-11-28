import numpy as np
from numpy.testing import assert_allclose

from dsp_project.radar_odometry import planar_icp


def test_planar_icp_transform_direction() -> None:
    points = np.random.default_rng(5).normal(size=(300, 2)) * 4
    angle = 0.01
    r = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    translation = np.array([0.08, -0.03])
    previous = points @ r.T + translation
    result, info = planar_icp(points, previous, np.eye(3))
    assert info["converged"]
    assert_allclose(result[:2, :2], r, atol=1e-10)
    assert_allclose(result[:2, 2], translation, atol=1e-10)


def test_separate_radar_file_indices_and_timestamps(tmp_path):
    from dsp_project.radar_odometry import radar_only_trajectory

    points = np.random.default_rng(17).normal(size=(200, 3)) * 4 + [15, 0, 0]
    c = np.column_stack([points, np.zeros(len(points))]).astype("<f4")
    header = (
        b"FIELDS x y z doppler\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\n"
        b"WIDTH 200\nHEIGHT 1\nPOINTS 200\nDATA binary\n"
    )
    for stem in ["000000", "000001"]:
        (tmp_path / f"{stem}.pcd").write_bytes(header + c.tobytes())
    p, _, _ = radar_only_trajectory(
        tmp_path,
        ["000000", "000001"],
        np.zeros((2, 3)),
        np.eye(4),
        np.eye(4),
        np.array([100.0, 100.1]),
        scan_times=np.array([100.0, 100.1]),
    )
    assert_allclose(p, 0, atol=1e-12)
