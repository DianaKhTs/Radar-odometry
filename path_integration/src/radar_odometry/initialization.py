"""Gravity initialization on an explicitly supplied sensor-only prefix."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Initialization:
    """Attitude at the last prefix sample. Yaw remains an arbitrary gauge."""

    timestamp_ns: int
    orientation_xyzw: np.ndarray | None
    gyro_bias: np.ndarray
    reason: str = ""


def stationary_initialization(
    samples,
    *,
    minimum_duration_s=1.0,
    gravity_tolerance=0.4,
    maximum_gyro_std=0.01,
    maximum_force_std=0.1,
):
    """Requires an externally certified stop. Low variation alone cannot certify rest."""
    if len(samples) < 2:
        return Initialization(0, None, np.zeros(3), "insufficient stationary prefix")

    timestamp = samples[-1].timestamp_ns
    force = np.array([s.specific_force for s in samples])
    rates = np.array([s.angular_velocity for s in samples])
    duration = (timestamp - samples[0].timestamp_ns) * 1e-9
    mean = force.mean(axis=0)
    stable = (
        duration >= minimum_duration_s
        and np.max(force.std(axis=0)) <= maximum_force_std
        and np.max(rates.std(axis=0)) <= maximum_gyro_std
        and abs(np.linalg.norm(mean) - 9.80665) <= gravity_tolerance
    )

    if not stable:
        return Initialization(timestamp, None, np.zeros(3), "stationary gates failed")

    rotation = Rotation.align_vectors([[0.0, 0.0, 1.0]], [mean / np.linalg.norm(mean)])[0]

    return Initialization(timestamp, rotation.as_quat(), rates.mean(axis=0))


def gyro_rotations(samples, bias):
    """Midpoint angular rate on each interval, relative to the first IMU sample."""
    time = np.array([s.timestamp_ns - samples[0].timestamp_ns for s in samples]) * 1e-9
    rates = np.array([s.angular_velocity for s in samples]) - bias
    increments = Rotation.from_rotvec((rates[:-1] + rates[1:]) * 0.5 * np.diff(time)[:, None])
    rotation = Rotation.identity()
    quaternions = [rotation.as_quat()]

    for increment in increments:
        rotation = rotation * increment
        quaternions.append(rotation.as_quat())

    return time, Rotation.from_quat(quaternions)


def moving_initialization(
    samples, endpoint_velocity, calibration, *, gravity_tolerance=0.4, maximum_imu_gap_s=0.03
):
    """Compensate mean force with radar delta-v, both transported to final IMU axes.

    Radar endpoint velocities must correspond exactly to the supplied IMU prefix
    endpoints. Pass only already observed samples. Gyro bias comes from calibration,
    accelerometer bias is assumed zero. This does not estimate biases from motion.
    """
    if len(samples) < 2:
        return Initialization(0, None, calibration.gyro_bias, "insufficient moving prefix")

    time, rotations = gyro_rotations(samples, calibration.gyro_bias)
    timestamp = samples[-1].timestamp_ns

    if np.max(np.diff(time)) > maximum_imu_gap_s:
        return Initialization(timestamp, None, calibration.gyro_bias, "IMU gap")

    transport = rotations[-1].inv() * rotations
    force = np.array([s.specific_force for s in samples])
    rates = np.array([samples[i].angular_velocity for i in (0, -1)]) - calibration.gyro_bias
    velocity = np.asarray(endpoint_velocity) @ calibration.rotation_imu_radar.T
    velocity -= np.cross(rates, calibration.translation_imu_radar)
    gravity = (
        np.trapezoid(transport.apply(force), time, axis=0)
        - velocity[-1]
        + transport[0].apply(velocity[0])
    ) / time[-1]

    if abs(np.linalg.norm(gravity) - 9.80665) > gravity_tolerance:
        return Initialization(timestamp, None, calibration.gyro_bias, "gravity magnitude gate")

    rotation = Rotation.align_vectors([[0.0, 0.0, 1.0]], [gravity / np.linalg.norm(gravity)])[0]

    return Initialization(timestamp, rotation.as_quat(), calibration.gyro_bias.copy())
