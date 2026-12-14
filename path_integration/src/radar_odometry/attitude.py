"""Offline midpoint attitude with continuous activation of a supplied gyro bias."""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .initialization import gyro_rotations


def offline_attitude(samples, initialization, bias, activation_ns=None):
    origin = samples[0].timestamp_ns
    time, baseline = gyro_rotations(samples, np.zeros(3))
    start = 0.0 if initialization is None else (initialization.timestamp_ns - origin) * 1e-9
    initial = (
        Rotation.identity()
        if initialization is None
        else Rotation.from_quat(initialization.orientation_xyzw)
    )
    baseline = initial * Slerp(time, baseline)(start).inv() * baseline
    activation = start if activation_ns is None else (activation_ns - origin) * 1e-9
    index = np.searchsorted(time, activation)
    rotations = baseline

    if index < len(samples) and np.any(bias):
        _, increments = gyro_rotations(samples[index:], bias)
        rotations = Rotation.concatenate([baseline[:index], baseline[index] * increments])

    rates = np.array([s.angular_velocity for s in samples])
    # Match the upstream instantaneous switch for lever-arm compensation.
    rates[index:] -= bias

    return time, rotations, rates
