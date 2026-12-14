"""Analytical inputs, with 1e-8 absolute tolerance for double-precision fits."""

import subprocess
import sys

import numpy as np
from numpy.testing import assert_allclose

from radar_odometry import (
    ImuSample,
    load_pcd,
    load_range_angle,
    reconstruct_offline,
)

T = 1_700_000_000_000_000_001
S = 10**9
ATOL = 1e-8


def test_adapters_and_cli(tmp_path):
    pcd = tmp_path / "scan.pcd"
    rows = np.array([[2, 0, 0, -2], [0, 3, 0, 1]], dtype="<f4")
    pcd.write_bytes(
        b"FIELDS x y z doppler\nSIZE 4 4 4 4\nTYPE F F F F\n"
        b"WIDTH 2\nHEIGHT 1\nPOINTS 2\nDATA binary\n" + rows.tobytes()
    )
    cloud = load_pcd(pcd, T)
    paths = []
    for i in range(3):
        path = tmp_path / f"{i}.npz"
        points = rows if i < 2 else rows[:0]
        np.savez(
            path,
            timestamp_ns=T + i * S // 2,
            x_m=points[:, 0],
            y_m=points[:, 1],
            radial_velocity_m_s=points[:, 3],
        )
        paths.append(path)
    frames = list(map(load_range_angle, paths))
    assert frames[0].timestamp_ns == cloud.timestamp_ns == T
    assert_allclose(frames[0].rays, cloud.rays[:, :2])
    assert_allclose(frames[0].doppler, cloud.doppler)
    assert frames[-1].points.shape == (0, 2)
    np.savez(
        tmp_path / "imu.npz",
        timestamp_ns=[T, T + S],
        angular_velocity=[[0, 0, 0]] * 2,
        specific_force=[[0, 0, 9.81]] * 2,
    )
    subprocess.run(
        [sys.executable, "-m", "radar_odometry", "imu.npz", *paths, "-o", "out.npz"],
        cwd=tmp_path,
        check=True,
    )
    expected = reconstruct_offline(
        [ImuSample(t, [0, 0, 0], [0, 0, 9.81]) for t in (T, T + S)], frames
    )
    with np.load(tmp_path / "out.npz") as data:
        assert data["timestamp_ns"].tolist() == [T, T + S // 2]
        assert data["status"].tolist() == ["measured", "measured"]
        assert_allclose(data["position_m"], [s.position for s in expected], atol=ATOL)
        assert_allclose(data["position_m"][1], [1, -0.5, 0], atol=ATOL)
        assert_allclose(data["orientation_xyzw"], [s.orientation for s in expected], atol=ATOL)


def test_range_angle_filter(tmp_path):
    path = tmp_path / "points.npz"
    np.savez(
        path,
        timestamp_ns=T,
        x_m=[0.9, 1.0, 2.0],
        y_m=[0.0, 0.0, 0.0],
        radial_velocity_m_s=[-1.0, -2.0, -3.0],
        angle_at_search_edge=[False, False, True],
    )
    cloud = load_range_angle(path, min_range=1.0, reject_edges=True)
    assert_allclose(cloud.points, [[1.0, 0.0]])
    assert_allclose(cloud.doppler, [-2.0])


def test_cli_calibration_and_quality(tmp_path):
    import json

    frame = tmp_path / "frame.npz"
    np.savez(
        frame,
        timestamp_ns=T,
        x_m=[2.0, 0.0],
        y_m=[0.0, 2.0],
        radial_velocity_m_s=[-2.0, 0.0],
        power_to_noise_db=[8.0, 9.0],
        coherence=[0.5, 0.8],
    )
    cloud = load_range_angle(frame)
    assert_allclose(cloud.quality["coherence"], [0.5, 0.8])
    np.savez(
        tmp_path / "imu.npz",
        timestamp_ns=[T, T + S],
        angular_velocity=[[0, 0, 1]] * 2,
        specific_force=[[0, 0, 9.81]] * 2,
    )
    settings = {
        "calibration": {"translation_imu_radar": [0, 1, 0], "gyro_bias": [0, 0, 1]},
        "initialization": {"timestamp_ns": T, "orientation_xyzw": [0, 0, 1, 0]},
        "recovery": {"scale": 0.3},
    }
    (tmp_path / "config.json").write_text(json.dumps(settings))
    subprocess.run(
        [
            sys.executable,
            "-m",
            "radar_odometry",
            "imu.npz",
            "frame.npz",
            "--config",
            "config.json",
            "-o",
            "out.npz",
        ],
        cwd=tmp_path,
        check=True,
    )
    with np.load(tmp_path / "out.npz") as result:
        assert_allclose(result["velocity_m_s"], [[-2, 0, 0]], atol=ATOL)
        assert result["fit_support"].tolist() == [2]
        assert result["status"].tolist() == ["measured"]
