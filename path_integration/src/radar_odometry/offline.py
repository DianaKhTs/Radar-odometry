"""Whole-recording recovery and reselection with midpoint gyro interpolation."""

import numpy as np
from scipy.spatial.transform import Slerp

from .attitude import offline_attitude
from .recovery import RecoveryConfig, inlier_mask, recover, select_spatial
from .temporal import huber_seed, radar_confidence, timestamp_weights
from .types import Calibration, OdometryState, Status


def _confidence(frames, fits, stamps, config, start_ns):
    fraction, condition = [], []

    for frame, fit in zip(frames, fits, strict=True):
        mask = inlier_mask(fit.residuals, fit.velocity, config)
        fraction.append(mask.mean())
        geometry = frame.rays[mask]
        condition.append(np.linalg.cond(geometry) if len(geometry) >= geometry.shape[1] else np.inf)

    recovered = np.array([f.status == Status.RECOVERED for f in fits])
    confidence, _ = radar_confidence(
        stamps, np.array(fraction), np.array(condition), recovered, start_ns
    )

    return confidence


def _motion_at_scans(imu, initialization, bias, activation, query, translation):
    time, rotations, rates = offline_attitude(imu, initialization, bias, activation)
    orientation = Slerp(time, rotations)(query)
    omega = np.column_stack([np.interp(query, time, axis) for axis in rates.T])

    return orientation, np.cross(omega, translation)


def _world_velocity(fits, motion, mounting):
    orientation, lever = motion
    native = np.array([fit.velocity for fit in fits])

    return orientation.apply(native @ mounting.T - lever)



def _reselect(frames, fits, stamps, nominal, confidence, motion, mounting, config):
    orientation, lever = motion
    world = _world_velocity(fits, motion, mounting)
    seed, converged = huber_seed(stamps, world, confidence, nominal_weights=nominal)

    if not converged:
        return fits

    radar_seed = (orientation.inv().apply(seed) + lever) @ mounting
    forward, lateral = (2, 0) if mounting.shape[1] == 3 else (0, 1)
    target = np.zeros(len(stamps), bool)

    for mark in stamps[confidence < 1]:
        target |= abs(stamps - mark) <= 500_000_000

    for i in np.flatnonzero(target):
        fits[i] = select_spatial(
            frames[i], fits[i], radar_seed[i], config, forward_axis=forward, lateral_axis=lateral
        )

    return fits


def _integrate(stamps, fits, motion, mounting):
    orientation, _ = motion
    world = _world_velocity(fits, motion, mounting)
    position = np.zeros((len(stamps), 3))

    if len(stamps) > 1:
        steps = (world[:-1] + world[1:]) * 0.5 * np.diff(stamps)[:, None] * 1e-9
        position[1:] = np.cumsum(steps, axis=0)

    return [
        OdometryState(int(t), p, q, v, f)
        for t, p, q, v, f in zip(stamps, position, orientation.as_quat(), world, fits, strict=True)
    ]



def reconstruct_offline(
    imu,
    radar,
    calibration=None,
    *,
    initialization=None,
    recovery_config=None,
    maximum_bracket_s=0.8,
    bias_activation_ns=None,
):
    """Return accepted knots through the first unsupported bracket.

    This uses future samples. Supply an accepted initialization to set the world
    attitude and bias. Identity attitude is otherwise assumed. Input must contain
    at least two IMU samples and radar frames bracketed by the IMU clock.
    Rejected scans are omitted. No extrapolation or automatic restart is performed.
    """
    imu, radar = list(imu), list(radar)

    if not radar:
        return []

    calibration = calibration or Calibration()
    config = recovery_config or RecoveryConfig()
    bias = calibration.gyro_bias if initialization is None else initialization.gyro_bias
    origin = imu[0].timestamp_ns
    start_ns = origin if initialization is None else initialization.timestamp_ns
    stamps = np.array([c.timestamp_ns + calibration.time_offset_ns for c in radar], dtype=np.int64)
    covered = (stamps >= start_ns) & (stamps <= imu[-1].timestamp_ns)
    indices = np.flatnonzero(covered)

    if not len(indices):
        return []

    frames = [radar[i] for i in indices]
    stamps = stamps[indices]

    # Compute quadrature weights before dropping rejected scans.
    nominal = timestamp_weights(stamps) if len(stamps) > 1 else np.ones(1)
    fits = [recover(c, config) for c in frames]
    selected = np.flatnonzero([f.velocity is not None for f in fits])

    if not len(selected):
        return []

    gaps = np.flatnonzero(np.diff(stamps[selected]) * 1e-9 > maximum_bracket_s)

    if len(gaps):
        selected = selected[: gaps[0] + 1]

    frames = [frames[i] for i in selected]
    fits = [fits[i] for i in selected]
    stamps, nominal = stamps[selected], nominal[selected]
    query = (stamps - origin) * 1e-9

    mounting = calibration.rotation_imu_radar[:, : frames[0].points.shape[1]]
    translation = calibration.translation_imu_radar
    confidence = _confidence(frames, fits, stamps, config, start_ns)

    # Reselection uses the original zero-bias attitude. Only the final
    # integration applies the supplied gyro correction.
    motion = _motion_at_scans(imu, initialization, np.zeros(3), None, query, translation)
    fits = _reselect(frames, fits, stamps, nominal, confidence, motion, mounting, config)

    if np.any(bias):
        motion = _motion_at_scans(imu, initialization, bias, bias_activation_ns, query, translation)

    return _integrate(stamps, fits, motion, mounting)
