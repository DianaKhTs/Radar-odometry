"""MSC text exports: native radar axes and raw IMU channels, never AHRS inputs."""

from pathlib import Path

import numpy as np


def load_export(
    path: Path, columns: int, *, finite_columns: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Read index/sec/nsec followed by channels; preserve native sample timestamps."""
    data = np.loadtxt(path, ndmin=2)
    finite_columns = columns if finite_columns is None else finite_columns
    if data.shape[1] != columns or len(data) < 2 or not np.isfinite(data[:, :finite_columns]).all():
        raise ValueError(f"Unexpected MSC export shape/nonfinite data: {path}")
    if not np.array_equal(data[:, 0], np.arange(len(data))):
        raise ValueError(f"Non-contiguous MSC sample indices: {path}")
    if np.any(data[:, :3] != np.floor(data[:, :3])) or np.any(
        (data[:, 2] < 0) | (data[:, 2] >= 1e9)
    ):
        raise ValueError(f"Invalid MSC timestamp components: {path}")
    time = data[:, 1] + data[:, 2] * 1e-9
    if np.any(np.diff(time) <= 0):
        raise ValueError(f"Nonmonotonic MSC timestamps: {path}")
    return time, data[:, 3:]


def load_raw_imu(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Export columns: index/sec/nsec, accel xyz, gyro xyz, quaternion (ignored)."""
    time, data = load_export(path, 13, finite_columns=9)
    return time, data[:, :3], data[:, 3:6]


def native_rays(cloud: np.ndarray) -> np.ndarray:
    """Recover rays from projected alpha=atan2(x,z), beta=atan(y/z).

    Beta is not spherical elevation. With beta in [-90,90], the vector below
    retains the z sign encoded in alpha, including points behind the sensor.
    XYZ/range is preferable for fitting when present; this is an angle QA control.
    """
    alpha = np.deg2rad(cloud["alpha"].astype(float))
    beta = np.deg2rad(cloud["beta"].astype(float))
    ray = np.column_stack(
        [
            np.sin(alpha) * np.cos(beta),
            np.cos(alpha) * np.sin(beta),
            np.cos(alpha) * np.cos(beta),
        ]
    )
    return ray / np.linalg.norm(ray, axis=1)[:, None]


def load_calibration(folder: Path) -> tuple[np.ndarray, dict]:
    """Compose T_I_R = inv(T_C0_I) T_C0_R using the supplied left-camera reports."""
    import re

    report = (folder / "CALIBRATION_CAMERA_IMU.txt").read_text()
    camera = (folder / "CALIBRATION_CAMERA.txt").read_text()
    # The calibration's cam0 principal point identifies the separately named LEFT camera.
    pp = re.search(r"Principal point: \[([^]]+)\]", report).group(1)
    pp = np.fromstring(pp, sep=",")
    left = camera.split("2. Camera2")[0]
    if not all(f"{value:.8f}"[:8] in left for value in pp):
        raise ValueError("Common left camera identity was not verified")
    block = re.search(r"T_ci:.*?\n(\[\[.*?\]\])", report, re.S).group(1)
    ci = np.fromstring(block.replace("[", "").replace("]", ""), sep=" ").reshape(4, 4)
    text = (folder / "CALIBRATION_CAMERA_RADAR.txt").read_text()
    rotation = np.array(
        [
            [float(v) for v in line.split()]
            for line in text.split("1. Rotation Matrix")[1].splitlines()[1:4]
        ]
    )
    translation = np.fromstring(text.split("2. Translation")[1].splitlines()[1], sep=" ")
    cr = np.eye(4)
    cr[:3, :3] = rotation
    cr[:3, 3] = translation
    for transform in [ci, cr]:
        if not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=2e-7):
            raise ValueError("Invalid calibration rotation")
        if not np.isclose(np.linalg.det(transform[:3, :3]), 1, atol=2e-7):
            raise ValueError("Invalid calibration handedness")
    ir = np.linalg.solve(ci, cr)
    return ir, {
        "T_camera0_imu": ci.tolist(),
        "T_camera0_radar": cr.tolist(),
        "T_imu_radar": ir.tolist(),
        "camera_identity": "cam0 matched to LEFT by intrinsics",
        "timestamp_correction_s": 0.0,
        "warning": "camera-IMU shift is not radar-IMU latency; no RTK lever arm known",
    }


def moving_initialization(t, accel, gyro, rt, velocity, covariance, ir, config):
    """Causal first-full-window radar/IMU gravity bootstrap; zero, uncertain bias priors.

    This is a separately declared moving-start protocol, never a stationarity test.
    No reference, quaternion, GPS or future measurements are accepted.
    """
    from scipy.spatial.transform import Rotation

    from dsp_project.eskf import skew
    from dsp_project.tilt_aiding import gravity_observations

    end_index = int(np.searchsorted(rt, rt[0] + config["bootstrap_s"]))
    if end_index >= len(rt):
        raise ValueError("Insufficient moving bootstrap support")
    k = int(np.searchsorted(t, rt[end_index]))
    cfg = dict(
        config["tilt"], window_s=config["bootstrap_s"], update_interval_s=config["bootstrap_s"]
    )
    obs, evidence = gravity_observations(
        t[: k + 1],
        accel[: k + 1],
        gyro[: k + 1],
        np.zeros(3),
        np.zeros(3),
        rt[: end_index + 1],
        velocity[: end_index + 1],
        covariance[: end_index + 1],
        ir,
        cfg,
    )
    if not np.isfinite(obs[k]).all():
        raise ValueError(f"First moving gravity window failed: {evidence[-1:]!r}")
    initial = Rotation.align_vectors([[0.0, 0, 1]], [obs[k] / np.linalg.norm(obs[k])])[0]
    local_v = ir[:3, :3] @ velocity[end_index] - np.cross(gyro[k], ir[:3, 3])
    initial_v = initial.apply(local_v)
    gyro_cov = np.eye(3) * config["kalibr_noise"][1] ** 2 / np.median(np.diff(t[: k + 1]))
    local_cov = ir[:3, :3] @ covariance[end_index] @ ir[:3, :3].T
    local_cov += skew(ir[:3, 3]) @ gyro_cov @ skew(ir[:3, 3]).T
    latent = np.diag(
        np.r_[
            np.full(3, 1e-8),
            np.ones(3),
            np.deg2rad([config["initial_tilt_std_deg"]] * 2 + [config["initial_yaw_std_deg"]]) ** 2,
            np.full(3, config["gyro_bias_prior_std_rad_s"] ** 2),
            np.full(3, config["accel_bias_prior_std_m_s2"] ** 2),
        ]
    )
    latent[3:6, 3:6] = local_cov
    jac = np.eye(15)
    r = initial.as_matrix()
    jac[3:6, 3:6] = r
    jac[3:6, 6:9] = -r @ skew(local_v)
    jac[3:6, 9:12] = -r @ skew(ir[:3, 3])
    prior = jac @ latent @ jac.T
    return (
        k,
        initial,
        initial_v,
        prior,
        gyro_cov,
        {
            "end_unix_s": float(t[k]),
            "gravity_vector_imu_m_s2": obs[k].tolist(),
            "initial_velocity_world_m_s": initial_v.tolist(),
            "initial_rotation_xyzw": initial.as_quat().tolist(),
            "gyro_bias_rad_s": [0.0, 0.0, 0.0],
            "accel_bias_m_s2": [0.0, 0.0, 0.0],
            "evidence": evidence,
            "state_covariance": prior.tolist(),
            "role": "moving radar/IMU bootstrap; inertial control shares these initial inputs",
        },
    )


def geodetic_enu(fix):
    """Evaluation-only WGS84 [latitude deg, longitude deg, altitude m] to local ENU.

    Treat supplied altitude as ellipsoidal; its actual datum remains a QA limitation.
    """
    lat, lon, h = np.deg2rad(fix[:, 0]), np.deg2rad(fix[:, 1]), fix[:, 2]
    e2 = 6.6943799901413165e-3
    n = 6378137 / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    ecef = np.column_stack(
        [
            (n + h) * np.cos(lat) * np.cos(lon),
            (n + h) * np.cos(lat) * np.sin(lon),
            (n * (1 - e2) + h) * np.sin(lat),
        ]
    )
    phi, lam = lat[0], lon[0]
    r = np.array(
        [
            [-np.sin(lam), np.cos(lam), 0],
            [-np.sin(phi) * np.cos(lam), -np.sin(phi) * np.sin(lam), np.cos(phi)],
            [np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)],
        ]
    )
    return (ecef - ecef[0]) @ r.T


def velocity_covariance(
    xyz: np.ndarray, velocity: np.ndarray, residuals: np.ndarray, config: dict
) -> np.ndarray:
    """Native Oculii conditional Doppler/bearing covariance with explicit floors.

    Robust influences are held fixed; contamination, extrinsics and temporal
    correlation are outside this engineering model. No fitted SNAIL floors.
    """
    from dsp_project.uncertainty import conditional_covariance

    flu = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0.0]])
    std = config["covariance"]
    influence = 1 / (1 + (residuals / config["cauchy_scale_m_s"]) ** 2)
    bearing = np.full(len(xyz), np.deg2rad(std["bearing_std_deg"]))
    cf = conditional_covariance(
        xyz @ flu.T,
        flu @ velocity,
        np.full(len(xyz), std["doppler_std_m_s"]),
        bearing,
        bearing,
        influence,
    )
    return flu.T @ cf @ flu + np.diag(np.array(std["floor_std_native_m_s"]) ** 2)
