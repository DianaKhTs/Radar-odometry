"""Short-horizon inertial velocity diagnostics; no reference data or filter states."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def acceleration_integrals(
    time: ArrayLike, acceleration: ArrayLike, query: ArrayLike
) -> tuple[NDArray, NDArray]:
    """Exact integrals of piecewise-linear WORLD acceleration from time[0].

    Return delta velocity and double integral (zero initial velocity/position).
    Caller must reject windows spanning IMU gaps. No extrapolation.
    """
    t, a, q = np.asarray(time, float), np.asarray(acceleration, float), np.asarray(query, float)
    if (
        t.ndim != 1
        or len(t) < 2
        or a.shape != (len(t), 3)
        or q.ndim != 1
        or not np.isfinite(np.r_[t, a.ravel(), q]).all()
        or np.any(np.diff(t) <= 0)
        or np.any(q < t[0])
        or np.any(q > t[-1])
    ):
        raise ValueError("Finite acceleration and bracketed query times required")
    h = np.diff(t)
    dv = np.vstack([np.zeros(3), np.cumsum((a[:-1] + a[1:]) * h[:, None] / 2, axis=0)])
    dp = np.vstack(
        [
            np.zeros(3),
            np.cumsum(
                dv[:-1] * h[:, None]
                + a[:-1] * h[:, None] ** 2 / 2
                + (a[1:] - a[:-1]) * h[:, None] ** 2 / 6,
                axis=0,
            ),
        ]
    )
    i = np.clip(np.searchsorted(t, q, side="right") - 1, 0, len(t) - 2)
    dt = (q - t[i])[:, None]
    slope = (a[i + 1] - a[i]) / h[i, None]
    return dv[i] + a[i] * dt + slope * dt**2 / 2, dp[i] + dv[i] * dt + a[
        i
    ] * dt**2 / 2 + slope * dt**3 / 6


def innovation_scale(
    dt: ArrayLike,
    delta_velocity: ArrayLike,
    *,
    radar_sigma: float,
    accel_density: float,
    bias_sigma: float,
    tilt_sigma_rad: float,
    timing_sigma_s: float,
    acceleration_scale: float,
) -> NDArray:
    """Conservative engineering score scales, NOT a calibrated innovation covariance.

    Isotropic radar floor; correlated common bias grows as dt, common tilt includes
    gravity leakage AND rotation of endpoint velocity difference. Terms added as
    standard deviations (triangle bound) to avoid claiming independence. Shared
    gyro/initialization correlations and extrinsic uncertainty remain uncalibrated.
    """
    dt = np.asarray(dt, float)
    dv = np.asarray(delta_velocity, float)
    values = np.array(
        [radar_sigma, accel_density, bias_sigma, tilt_sigma_rad, timing_sigma_s, acceleration_scale]
    )
    if (
        np.any(dt <= 0)
        or not np.isfinite(dt).all()
        or dv.shape != (len(dt), 3)
        or not np.isfinite(dv).all()
        or not np.isfinite(values).all()
        or np.any(values < 0)
        or radar_sigma <= 0
    ):
        raise ValueError("Positive durations/radar floor and finite uncertainty settings required")
    return (
        2 * radar_sigma
        + accel_density * np.sqrt(dt)
        + bias_sigma * dt
        + tilt_sigma_rad * (9.80665 * dt + np.linalg.norm(dv, axis=1))
        + 2 * timing_sigma_s * acceleration_scale
    )


def gap_smoothing_profile(
    time: ArrayLike,
    *,
    moderate: float = 0.3,
    strong: float = 1.0,
    gap_threshold: float = 0.15,
    taper: float = 0.5,
) -> NDArray:
    """Offline edge timescales: smoothly stronger only around accepted-knot gaps.

    No measurement confidence change. Missing data never enter this function.
    Longer unsupported gaps must be split BEFORE smoothing.
    """
    t = np.asarray(time, float)
    if (
        len(t) < 2
        or np.any(np.diff(t) <= 0)
        or not np.isfinite(t).all()
        or not 0 < moderate <= strong
        or min(gap_threshold, taper) <= 0
    ):
        raise ValueError("Invalid gap smoothing settings")
    h = np.diff(t)
    mid = (t[:-1] + t[1:]) / 2
    strength = np.zeros(len(h))
    for i in np.flatnonzero(h > gap_threshold):
        distance = np.maximum(np.maximum(t[i] - mid, mid - t[i + 1]), 0)
        strength = np.maximum(strength, np.maximum(0, 1 - distance / taper))
    return moderate + (strong - moderate) * strength
