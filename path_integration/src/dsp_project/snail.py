"""Readers for SNAIL file exports; no fused orientation is returned as IMU input."""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation


def load_imu(path: Path) -> tuple[NDArray, NDArray, NDArray]:
    """Return Unix seconds, raw specific force (m/s²), angular rate (rad/s)."""
    raw = np.loadtxt(path, ndmin=2)
    if raw.shape[1] != 11 or not np.isfinite(raw[:, :7]).all():
        raise ValueError("Expected finite SNAIL timestamp/acceleration/gyro columns")
    if len(raw) < 2 or np.any(np.diff(raw[:, 0]) <= 0):
        raise ValueError("IMU timestamps must increase strictly")
    return raw[:, 0], raw[:, 1:4], raw[:, 4:7]


def load_transforms(path: Path) -> dict[str, NDArray]:
    """Return T_parent_child mapping child coordinates into parent coordinates."""
    result = {}
    for node in ET.parse(path).getroot().findall("node"):
        if node.attrib.get("type") != "static_transform_publisher":
            continue
        args = node.attrib["args"].split()
        if len(args) != 10:
            raise ValueError("Expected translation, xyzw quaternion, parent, child, period")
        numbers = np.array(list(map(float, args[:7])))
        if not np.isfinite(numbers).all() or not np.isclose(np.linalg.norm(numbers[3:]), 1):
            raise ValueError("Invalid extrinsic quaternion")
        key = f"{args[7].lstrip('/')}_T_{args[8].lstrip('/')}"
        if key in result:
            raise ValueError("Duplicate transform")
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_quat(numbers[3:]).as_matrix()
        transform[:3, 3] = numbers[:3]
        result[key] = transform
    if not result:
        raise ValueError("No static transforms found")
    return result


def scan_paths(folder: Path) -> list[Path]:
    """Follow the recorded times index and require an exact cloud/index match."""
    stamps = (folder / "times.txt").read_text().split()
    times = np.array(list(map(float, stamps)))
    if len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError(f"Invalid or nonmonotonic radar time index: {folder}")
    paths = [folder / f"{t}.pcd" for t in stamps]
    if {p.name for p in paths} != {p.name for p in folder.glob("*.pcd")}:
        raise ValueError(f"Radar index/file mismatch: {folder}")
    return paths
