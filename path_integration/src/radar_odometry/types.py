"""SI units. Sensor timestamps are integer nanoseconds on a common clock."""

from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray


def _array(value):
    array = np.array(value, dtype=float, copy=True)
    array.flags.writeable = False

    return array


@dataclass
class ImuSample:
    """IMU axes, rad/s and specific force in m/s²."""

    timestamp_ns: int
    angular_velocity: NDArray
    specific_force: NDArray

    def __post_init__(self):
        self.angular_velocity = _array(self.angular_velocity)
        self.specific_force = _array(self.specific_force)


@dataclass
class RadarPointCloud:
    """Radar XY or XYZ in metres, positive radial velocity means receding."""

    timestamp_ns: int
    points: NDArray
    doppler: NDArray
    quality: dict[str, NDArray] = field(default_factory=dict)

    def __post_init__(self):
        self.points = _array(self.points)
        self.doppler = _array(self.doppler)
        self.quality = {name: _array(values) for name, values in self.quality.items()}

    @property
    def rays(self):
        return self.points / np.linalg.norm(self.points, axis=1, keepdims=True)


@dataclass
class Calibration:
    """Rotate radar into IMU axes. Translation is radar origin in IMU metres.
    Add time_offset_ns to radar timestamps to obtain IMU time.
    """

    rotation_imu_radar: NDArray = field(default_factory=lambda: np.eye(3))
    translation_imu_radar: NDArray = field(default_factory=lambda: np.zeros(3))
    gyro_bias: NDArray = field(default_factory=lambda: np.zeros(3))
    time_offset_ns: int = 0

    def __post_init__(self):
        self.rotation_imu_radar = _array(self.rotation_imu_radar)
        self.translation_imu_radar = _array(self.translation_imu_radar)
        self.gyro_bias = _array(self.gyro_bias)


class Status(StrEnum):
    MEASURED = "measured"
    RECOVERED = "recovered"
    REJECTED = "rejected"
    PREDICTED = "predicted"


@dataclass(frozen=True)
class VelocityEstimate:
    """Radar-frame velocity has only the observed dimensions."""

    velocity: NDArray | None
    status: Status
    support: int
    residuals: NDArray
    reason: str = ""


@dataclass(frozen=True)
class OdometryState:
    """World metres and m/s, orientation is IMU to world quaternion XYZW."""

    timestamp_ns: int
    position: NDArray
    orientation: NDArray
    velocity: NDArray
    estimate: VelocityEstimate
