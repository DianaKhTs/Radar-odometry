"""MSC calibration and evaluation-only reference coordinates."""

from pathlib import Path

import numpy as np


def load_calibration(folder: Path) -> np.ndarray:
    """Compose T_I_R = inv(T_C0_I) T_C0_R using the supplied left-camera reports."""
    import re

    report = (folder / "CALIBRATION_CAMERA_IMU.txt").read_text()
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
    return np.linalg.solve(ci, cr)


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
