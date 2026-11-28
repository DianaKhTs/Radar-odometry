"""Evaluation-only TLS reference, with explicit sensor-origin transformations."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation, Slerp


@dataclass(frozen=True)
class Reference:
    time: NDArray
    position: NDArray
    rotation: Rotation
    velocity: NDArray

    @classmethod
    def load(cls, path: Path) -> "Reference":
        """Read time, world position, xyzw world-from-lidar, world velocity."""
        expected = (
            "#time(sec),M_p_L_x,M_p_L_y,M_p_L_z,M_q_L_x,M_q_L_y,"
            "M_q_L_z,M_q_L_w,M_v_L_x,M_v_L_y,M_v_L_z"
        )
        with path.open() as stream:
            if stream.readline().strip() != expected:
                raise ValueError("Unexpected TLS reference column definitions")
        a = np.loadtxt(path, delimiter=",", ndmin=2)
        if a.shape[1] != 11 or len(a) < 3 or not np.isfinite(a).all():
            raise ValueError("Invalid TLS reference samples")
        if np.any(np.diff(a[:, 0]) <= 0):
            raise ValueError("Reference timestamps must increase strictly")
        if not np.allclose(np.linalg.norm(a[:, 4:8], axis=1), 1, atol=1e-5):
            raise ValueError("Reference quaternion is not unit length")
        return cls(a[:, 0], a[:, 1:4], Rotation.from_quat(a[:, 4:8]), a[:, 8:11])

    def valid_times(self, times: NDArray, max_gap: float = 0.2) -> NDArray:
        """Mask extrapolation and large bracketing gaps, including angular-rate support."""
        times = np.asarray(times)
        j = np.clip(np.searchsorted(self.time, times), 1, len(self.time) - 1)
        gaps = np.diff(self.time)
        return (
            np.isfinite(times)
            & (times >= self.time[1])
            & (times <= self.time[-2])
            & (gaps[j - 1] <= max_gap)
            & (gaps[np.maximum(j - 2, 0)] <= max_gap)
            & (gaps[np.minimum(j, len(gaps) - 1)] <= max_gap)
        )

    def radar_velocity(
        self, times: NDArray, lidar_from_radar: NDArray, max_gap: float = 0.2
    ) -> NDArray:
        """Radar-origin velocity in radar axes; includes omega cross lever arm.

        Angular rates come from reference orientation increments at interval
        midpoints. This is reference construction, never an estimator input.
        """
        times = np.asarray(times, dtype=float)
        if not self.valid_times(times, max_gap).all():
            raise ValueError("Reference extrapolation or unsupported time gap")
        local = self.time - self.time[0]
        query = times - self.time[0]
        world_from_lidar = Slerp(local, self.rotation)(query)
        velocity_world = np.column_stack([np.interp(query, local, v) for v in self.velocity.T])
        omega = (self.rotation[:-1].inv() * self.rotation[1:]).as_rotvec() / np.diff(local)[:, None]
        midpoint = (local[:-1] + local[1:]) / 2
        omega_lidar = np.column_stack([np.interp(query, midpoint, w) for w in omega.T])
        velocity_lidar = world_from_lidar.inv().apply(velocity_world)
        velocity_lidar += np.cross(omega_lidar, lidar_from_radar[:3, 3])
        return velocity_lidar @ lidar_from_radar[:3, :3]
