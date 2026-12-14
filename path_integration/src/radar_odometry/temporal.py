"""Offline Huber reseeding. The output uses all samples in its supplied window."""

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve


def huber_seed(
    timestamp_ns,
    velocity,
    confidence,
    *,
    tau_s=0.3,
    sigma=0.3,
    delta=1.5,
    maximum_iterations=100,
    tolerance=1e-5,
    nominal_weights=None,
):
    """Time-weighted first-derivative penalty in world axes, matching upstream.

    Return (seed, converged). Nominal time weights must be formed before dropping
    scans. This function accepts a complete supported window without masked knots.
    """
    if len(timestamp_ns) < 2:
        return np.array(velocity, copy=True), True

    dt = np.diff(np.asarray(timestamp_ns, dtype=np.int64)) * 1e-9
    weights = timestamp_weights(timestamp_ns) if nominal_weights is None else nominal_weights
    weights = weights * confidence
    profile = 0.3 + 0.7 * (1 - (confidence[:-1] + confidence[1:]) / 2)
    derivative = diags([-1 / dt, 1 / dt], [0, 1], shape=(len(dt), len(dt) + 1), format="csc")
    penalty = derivative.T @ diags(dt * profile**2) @ derivative
    penalty *= tau_s**2 / 0.3**2
    value = np.array(velocity, dtype=float, copy=True)

    for _ in range(maximum_iterations):
        residual = abs((value - velocity) / sigma)
        robust = np.minimum(1.0, delta / np.maximum(residual, 1e-15))
        updated = np.column_stack(
            [
                spsolve(
                    penalty + diags(weights * robust[:, j]), weights * robust[:, j] * velocity[:, j]
                )
                for j in range(velocity.shape[1])
            ]
        )
        if abs(updated - value).max() <= tolerance:
            return updated, True
        value = updated

    return value, False


def timestamp_weights(timestamp_ns):
    """Form quadrature weights on the nominal clock before masking rejected scans."""
    dt = np.diff(np.asarray(timestamp_ns, dtype=np.int64)) * 1e-9

    return np.r_[dt[0] / 2, (dt[:-1] + dt[1:]) / 2, dt[-1] / 2]


def radar_confidence(timestamp_ns, fraction, condition, recovered, startup_ns):
    """Offline geometry/recovery taper from the radar-only upstream recipe.

    This is an engineering optimization weight. A future weak scan can reduce
    confidence before its timestamp. Never use this function in causal streaming.
    """
    time = (np.asarray(timestamp_ns) - startup_ns) * 1e-9
    flags = ((fraction < 0.5) | (condition > 20) | recovered) & (time > 10)
    confidence = np.ones(len(time))

    for mark in time[flags]:
        ramp = np.clip(abs(time - mark) / 0.5, 0, 1)
        confidence = np.minimum(confidence, 0.05 + 0.95 * ramp)

    confidence[time <= 10] = 1.0

    return confidence, flags
