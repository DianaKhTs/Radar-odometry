"""Physical dead-reckoning baselines; no reference data are accepted here."""

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation


def _correct_tilt(rotation: Rotation, force: NDArray, gain: float, limit_deg: float) -> Rotation:
    """Shortest gravity-direction correction; no gravity-axis rotation observation."""
    norm = np.linalg.norm(force)
    if not 9 < norm < 11:
        raise ValueError("Invalid stationary gravity observation")
    predicted = rotation.inv().apply([0, 0, 1.0])
    delta = Rotation.align_vectors([predicted], [force / norm])[0].as_rotvec()
    delta *= min(gain, np.deg2rad(limit_deg) / max(np.linalg.norm(delta), 1e-15))
    return rotation * Rotation.from_rotvec(delta)


def stationary_initialization(
    accel: NDArray, gyro: NDArray, radar_velocity: NDArray | None = None, gravity: float = 9.80665
) -> tuple[Rotation, NDArray, NDArray]:
    """Check stationary samples, initialize tilt and biases with yaw as a gauge.

    Gates: gyro std norm <=0.01 rad/s, accel std norm <=0.2 m/s², radar
    speed P95 <=0.05 m/s. Acceleration cannot separate tilt from constant
    tangential bias: only its gravity-magnitude consistency is corrected.
    """
    samples = (accel, gyro) if radar_velocity is None else (accel, gyro, radar_velocity)
    for a in samples:
        if a.ndim != 2 or a.shape[1] != 3 or len(a) < 3 or not np.isfinite(a).all():
            raise ValueError("Initialization requires finite (N,3) stationary samples")
    if (
        np.linalg.norm(gyro.std(axis=0)) > 0.01
        or np.linalg.norm(accel.std(axis=0)) > 0.2
        or (
            radar_velocity is not None
            and np.percentile(np.linalg.norm(radar_velocity, axis=1), 95) > 0.05
        )
    ):
        raise ValueError("Stationary initialization gates failed")

    mean = accel.mean(axis=0)
    if not 9 < np.linalg.norm(mean) < 11:
        raise ValueError("Unexpected stationary specific-force magnitude")
    rotation = Rotation.align_vectors([[0.0, 0.0, 1.0]], [mean / np.linalg.norm(mean)])[0]
    accel_bias = mean - rotation.inv().apply([0, 0, gravity])
    return rotation, gyro.mean(axis=0), accel_bias


def reconstruct(
    time: NDArray,
    accel: NDArray,
    gyro: NDArray,
    initial_rotation: Rotation,
    gyro_bias: NDArray,
    accel_bias: NDArray,
    *,
    radar_time: NDArray | None = None,
    radar_velocity: NDArray | None = None,
    imu_from_radar: NDArray | None = None,
    max_radar_age: float = 0.6,
    max_imu_gap: float = 0.03,
    gravity: float = 9.80665,
    gyro_bias_history: NDArray | None = None,
    tilt_measurements: NDArray | None = None,
    tilt_gain: float = 0.2,
    tilt_gain_history: NDArray | None = None,
    max_tilt_correction_deg: float = 0.5,
    inertial_coast_after_s: float | None = None,
    initial_velocity: NDArray | None = None,
) -> tuple[NDArray, Rotation, NDArray]:
    """Return IMU-origin position, world-from-IMU rotation, and radar age.

    Position is zero; velocity defaults to zero for stationary starts. An explicit
    world-frame initial_velocity supports separately declared moving-start protocols. Midpoint
    SO(3) gyro increments use actual dt. Radar updates are applied at the first
    IMU sample at/after arrival, holding radar-axis velocity between updates;
    lever-arm correction and world rotation continue at IMU rate. Stop rather
    than fabricate motion beyond configured measurement age/gap limits.
    With no radar, integrate raw specific force plus gravity (IMU-only baseline).
    Optional coasting switches from held radar velocity to raw inertial propagation
    once radar age exceeds its threshold, until the next fresh measurement. The
    configured maximum age still bounds support. Reacquisition resets velocity,
    never position. The default preserves the original radar/gyro baseline.
    Optional (N,3) bias history is causal and held over each integration step.
    Optional tilt_gain_history supplies a causal per-arrival gain in [0,1].
    Optional tilt rows contain gravity observations plus accel bias in IMU axes;
    all-NaN rows mean no observation. Corrections act at sample time, preserve
    the unobserved gravity-axis rotation and never change past poses/position.
    """
    time = np.asarray(time, float)
    if (
        not np.isfinite([max_radar_age, max_imu_gap, gravity]).all()
        or min(max_radar_age, max_imu_gap, gravity) <= 0
    ):
        raise ValueError("Positive finite integration limits and gravity required")
    for bias in (gyro_bias, accel_bias):
        if np.asarray(bias).shape != (3,) or not np.isfinite(bias).all():
            raise ValueError("Bias vectors must be finite (3,)")
    if time.ndim != 1 or len(time) < 2 or not np.isfinite(time).all():
        raise ValueError("Invalid IMU timestamps")
    dt = np.diff(time)
    if np.any(dt <= 0) or np.any(dt > max_imu_gap):
        raise ValueError("Nonmonotonic time or unsupported IMU gap")
    if accel.shape != (len(time), 3) or gyro.shape != accel.shape:
        raise ValueError("IMU samples must have shape (N,3)")
    if not np.isfinite(accel).all() or not np.isfinite(gyro).all():
        raise ValueError("Nonfinite IMU sample")
    bias = np.tile(gyro_bias, (len(time), 1)) if gyro_bias_history is None else gyro_bias_history
    if bias.shape != gyro.shape or not np.isfinite(bias).all():
        raise ValueError("Bias history must be finite (N,3)")
    if tilt_measurements is not None:
        if (
            tilt_measurements.shape != accel.shape
            or not np.all(
                np.isfinite(tilt_measurements).all(axis=1) | np.isnan(tilt_measurements).all(axis=1)
            )
            or not 0 < tilt_gain <= 1
            or not np.isfinite(max_tilt_correction_deg)
            or max_tilt_correction_deg <= 0
        ):
            raise ValueError("Invalid tilt observations/gain/limit")
    gains = (
        np.full(len(time), tilt_gain)
        if tilt_gain_history is None
        else np.asarray(tilt_gain_history)
    )
    if (
        gains.shape != time.shape
        or not np.isfinite(gains).all()
        or np.any((gains < 0) | (gains > 1))
    ):
        raise ValueError("Tilt gains must be finite (N,) in [0,1]")
    use_radar = radar_time is not None
    if inertial_coast_after_s is not None and (
        not use_radar
        or not np.isfinite(inertial_coast_after_s)
        or not 0 < inertial_coast_after_s <= max_radar_age
    ):
        raise ValueError("Coasting requires radar and a positive threshold within maximum age")
    if not use_radar and (radar_velocity is not None or imu_from_radar is not None):
        raise ValueError("Radar timestamps are required")
    if use_radar:
        if radar_velocity is None or imu_from_radar is None:
            raise ValueError("Radar velocities and extrinsics are required")
        if (
            imu_from_radar.shape != (4, 4)
            or not np.isfinite(imu_from_radar).all()
            or not np.allclose(imu_from_radar[3], [0, 0, 0, 1])
            or not np.allclose(
                imu_from_radar[:3, :3].T @ imu_from_radar[:3, :3], np.eye(3), atol=1e-8
            )
            or not np.isclose(np.linalg.det(imu_from_radar[:3, :3]), 1)
        ):
            raise ValueError("Extrinsic must be a proper rigid transform")
        if (
            len(radar_time) < 1
            or np.any(np.diff(radar_time) <= 0)
            or radar_velocity.shape != (len(radar_time), 3)
            or not np.isfinite(radar_time).all()
            or not np.isfinite(radar_velocity).all()
        ):
            raise ValueError("Invalid radar samples")
        index = np.searchsorted(radar_time, time, side="right") - 1
        age = time - radar_time[np.maximum(index, 0)]
        if np.any(index < 0) or np.any(age > max_radar_age):
            raise ValueError("Radar measurement age exceeds supported limit")
    else:
        age = np.full(len(time), np.nan)

    p = np.zeros((len(time), 3))
    v = np.zeros_like(p)
    if initial_velocity is not None:
        if np.asarray(initial_velocity).shape != (3,) or not np.isfinite(initial_velocity).all():
            raise ValueError("Initial velocity must be finite world-frame (3,)")
        v[0] = initial_velocity
    quaternions = np.empty((len(time), 4))
    rotation = initial_rotation
    coasting_velocity = None

    for k, step in enumerate(dt):
        if tilt_measurements is not None and np.isfinite(tilt_measurements[k]).all():
            rotation = _correct_tilt(
                rotation, tilt_measurements[k] - accel_bias, gains[k], max_tilt_correction_deg
            )
        quaternions[k] = rotation.as_quat()

        omega = 0.5 * (gyro[k] + gyro[k + 1]) - bias[k]
        midpoint = rotation * Rotation.from_rotvec(omega * step / 2)
        if use_radar:
            body_v = imu_from_radar[:3, :3] @ radar_velocity[index[k]]
            body_v -= np.cross(omega, imu_from_radar[:3, 3])
            coasting = inertial_coast_after_s is not None and age[k] > inertial_coast_after_s
            if coasting:
                if coasting_velocity is None:
                    coasting_velocity = rotation.apply(body_v)
                acceleration = midpoint.apply(0.5 * (accel[k] + accel[k + 1]) - accel_bias)
                acceleration += [0, 0, -gravity]
                v[k] = coasting_velocity
                p[k + 1] = p[k] + v[k] * step + 0.5 * acceleration * step**2
                coasting_velocity = coasting_velocity + acceleration * step
            else:
                coasting_velocity = None
                v[k] = rotation.apply(body_v)
                p[k + 1] = p[k] + midpoint.apply(body_v) * step
        else:
            acceleration = midpoint.apply(0.5 * (accel[k] + accel[k + 1]) - accel_bias)
            acceleration += [0, 0, -gravity]
            p[k + 1] = p[k] + v[k] * step + 0.5 * acceleration * step**2
            v[k + 1] = v[k] + acceleration * step

        rotation = rotation * Rotation.from_rotvec(omega * step)
        quaternions[k + 1] = rotation.as_quat()

    if tilt_measurements is not None and np.isfinite(tilt_measurements[-1]).all():
        rotation = _correct_tilt(
            rotation, tilt_measurements[-1] - accel_bias, gains[-1], max_tilt_correction_deg
        )
        quaternions[-1] = rotation.as_quat()
    if use_radar:
        body_v = imu_from_radar[:3, :3] @ radar_velocity[index[-1]]
        v[-1] = rotation.apply(body_v - np.cross(gyro[-1] - bias[-1], imu_from_radar[:3, 3]))
    return p, Rotation.from_quat(quaternions), age
