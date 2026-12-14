"""Dataset adapters and frozen sensor-derived gyro gauge for regression tests."""

from contextlib import ExitStack
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from planar_reference import fit_planar_velocity

from radar_odometry import load_range_angle


def capon_frames(root):
    with ExitStack() as stack:
        files = {}
        for path in sorted(root.glob("in_car_all_hann-*.zip")):
            archive = stack.enter_context(ZipFile(path))
            for name in archive.namelist():
                if "/points_capon/frame_" in name and name.endswith(".npz") and "(" not in name:
                    i = int(Path(name).stem[6:])
                    assert i not in files
                    files[i] = (archive, name)
        assert len(files) == 10030
        for i in range(len(files)):
            archive, name = files[i]
            yield load_range_angle(BytesIO(archive.read(name)), min_range=1.0, reject_edges=True)


def baseline_available(cloud, i, method):
    if len(cloud.points) < 8:
        return False
    threshold = 0.6001041411563194
    try:
        fit = fit_planar_velocity(
            np.arctan2(cloud.points[:, 1], cloud.points[:, 0]),
            cloud.doppler,
            method=method,
            scale=threshold if method == "ransac" else 0.4800833129250555,
            rng=np.random.default_rng(1729 + i),
        )
    except ValueError:
        return False
    return fit.converged and fit.condition <= 20 and (abs(fit.residuals) <= threshold).sum() >= 8


def radical_rotations(root):
    """Frozen sensor-derived midpoint integration and retrospective gyro calibration."""
    import json
    import runpy

    from scipy.spatial.transform import Rotation, Slerp

    source = root / "results/20261117-radical-planar-02/imu.npz"
    with np.load(source) as data:
        ns, rates = data["gyro_ns"], data["gyro"]
    with np.load(root / "results/20261128-radical-past-unwrap-01/velocity.npz") as data:
        scans_ns = data["timestamp_ns"]
    bias = np.array(
        json.loads((root / "results/20261128-radical-stops-01/calibration.json").read_text())[
            "gyro_bias_optical_rad_s"
        ]
    )
    time = (ns - scans_ns[0]) * 1e-9
    radar_time = (scans_ns - scans_ns[0]) * 1e-9
    lo = np.searchsorted(time, radar_time[0], side="right") - 1
    hi = np.searchsorted(time, radar_time[-1]) + 1
    integrate = runpy.run_path(str(root / "src/dsp_project/gyro_calibration.py"))["integrate_gyro"]
    q = Slerp(time[lo:hi], integrate(time[lo:hi], rates[lo:hi], bias))(radar_time)
    optical = Rotation.from_matrix([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
    q = optical.inv() * q[0].inv() * q * optical
    return q
