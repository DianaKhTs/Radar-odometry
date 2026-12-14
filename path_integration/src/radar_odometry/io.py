"""Adapters preserve scan order and assume positive-receding Doppler."""

import numpy as np

from .pcd import read_pcd
from .types import ImuSample, RadarPointCloud


def load_range_angle(path, *, min_range=0.0, reject_edges=False):
    with np.load(path, allow_pickle=False) as data:
        points = np.stack((data["x_m"], data["y_m"]), axis=1)
        ranges = data["range_m"] if "range_m" in data else np.linalg.norm(points, axis=1)
        keep = ranges >= min_range
        if reject_edges:
            keep &= ~data["angle_at_search_edge"]
        quality = {
            name: data[name][keep] for name in ("power_to_noise_db", "coherence") if name in data
        }
        return RadarPointCloud(
            data["timestamp_ns"].item(), points[keep], data["radial_velocity_m_s"][keep], quality
        )


def load_pcd(path, timestamp_ns):
    data = read_pcd(path)

    return RadarPointCloud(timestamp_ns, np.column_stack([data[k] for k in "xyz"]), data["doppler"])


def iter_imu(path):
    """Read IMU samples lazily in recording order."""
    with np.load(path) as data:
        for row in zip(
            data["timestamp_ns"], data["angular_velocity"], data["specific_force"], strict=True
        ):
            yield ImuSample(*row)


def save_trajectory(path, states):
    np.savez(
        path,
        timestamp_ns=[s.timestamp_ns for s in states],
        position_m=[s.position for s in states],
        orientation_xyzw=[s.orientation for s in states],
        velocity_m_s=[s.velocity for s in states],
        status=[s.estimate.status.value for s in states],
        fit_reason=[s.estimate.reason for s in states],
        fit_support=[s.estimate.support for s in states],
    )
