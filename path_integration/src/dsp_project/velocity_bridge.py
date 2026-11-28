"""Radar/IMU reliability and finite two-sided inertial velocity bridges."""

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation


def radar_confidence(
    time: NDArray,
    static_fraction: NDArray,
    condition: NDArray,
    recovered: NDArray,
    config: dict,
    start: float,
    *,
    temporal: NDArray | None = None,
) -> tuple[NDArray, dict]:
    """Original radar geometry/recovery taper, with optional temporal evidence."""
    t = np.asarray(time, float)
    n = len(t)
    fraction = np.asarray(static_fraction, float)
    condition = np.asarray(condition, float)
    recovered = np.asarray(recovered, bool)
    temporal = np.zeros(n, bool) if temporal is None else np.asarray(temporal, bool)
    if (
        t.shape != (n,)
        or n < 2
        or np.any(np.diff(t) <= 0)
        or any(x.shape != (n,) for x in [fraction, condition, recovered, temporal])
        or not np.isfinite(np.r_[t, fraction, condition, start]).all()
        or np.any((fraction < 0) | (fraction > 1))
        or np.any(condition <= 0)
    ):
        raise ValueError("Invalid radar reliability inputs")
    weak = (np.asarray(static_fraction) < config["minimum_static_fraction"]) | (
        np.asarray(condition) > config["maximum_condition"]
    )
    flags = (weak | recovered | temporal) & (t > start + config["startup_guard_s"])
    confidence = np.ones(n)
    for stamp in t[flags]:
        ramp = np.clip(abs(t - stamp) / config["taper_s"], 0, 1)
        confidence = np.minimum(
            confidence, config["bad_confidence"] + (1 - config["bad_confidence"]) * ramp
        )
    confidence[t <= start + config["startup_guard_s"]] = 1
    return confidence, {
        "flags": flags,
        "weak_geometry": weak,
        "recovered": recovered,
        "temporal": temporal,
    }


def temporal_confidence(
    time: NDArray,
    velocity: NDArray,
    delta_velocity: NDArray,
    static_fraction: NDArray,
    condition: NDArray,
    recovered: NDArray,
    config: dict,
    start: float,
) -> tuple[NDArray, dict]:
    """Weight unreliable observations; neighborhood detrending preserves acceleration.

    delta_velocity is raw world-IMU acceleration integral at each accepted knot.
    Only accepted finite inputs allowed. All decisions use no reference poses.
    Low numerical confidence is not equivalent to a physically wrong observation.
    """
    t = np.asarray(time, float)
    v = np.asarray(velocity, float)
    a = np.asarray(delta_velocity, float)
    n = len(t)
    if (
        t.ndim != 1
        or n < 2
        or v.shape != (n, 3)
        or a.shape != v.shape
        or np.any(np.diff(t) <= 0)
        or not np.isfinite(np.r_[t, v.ravel(), a.ravel()]).all()
        or any(np.asarray(x).shape != (n,) for x in [static_fraction, condition, recovered])
        or not np.isfinite(np.r_[static_fraction, condition, start]).all()
        or np.any(np.asarray(static_fraction) < 0)
        or np.any(np.asarray(static_fraction) > 1)
        or np.any(np.asarray(condition) <= 0)
    ):
        raise ValueError("Invalid reliability streams")
    detrended = v - a
    temporal = np.zeros(n, bool)
    innovation = np.full(n, np.nan)
    for i in range(n):
        lo = np.searchsorted(t, t[i] - config["temporal_radius_s"])
        hi = np.searchsorted(t, t[i] + config["temporal_radius_s"], side="right")
        if min(i - lo, hi - i - 1) < config["minimum_neighbors_per_side"]:
            continue
        neighbors = np.r_[np.arange(lo, i), np.arange(i + 1, hi)]
        values = detrended[neighbors, :2]
        median = np.median(values, axis=0)
        distance = np.linalg.norm(values - median, axis=1)
        scale = max(
            config["temporal_minimum_error_m_s"],
            config["temporal_mad_multiplier"] * 1.4826 * np.median(distance),
        )
        innovation[i] = np.linalg.norm(detrended[i, :2] - median)
        temporal[i] = innovation[i] > scale
    confidence, evidence = radar_confidence(
        t, static_fraction, condition, recovered, config, start, temporal=temporal
    )
    return confidence, evidence | {"temporal_innovation": innovation}


def bridge_velocity(
    time: NDArray,
    smoothed: NDArray,
    integrated_acceleration: NDArray,
    confidence: NDArray,
    config: dict,
    *,
    inertial: bool,
) -> tuple[NDArray, list[dict]]:
    """Interpolate unreliable blocks with trusted endpoints and bounded IMU curvature.

    b=vL+s(vR-vL)+alpha*(A-A_L-s*(A_R-A_L)). A constant acceleration error
    cancels in the curvature term. This is a boundary-conditioned hypothesis,
    not an accelerometer calibration. Blend finitely with the radar smoother.
    """
    t = np.asarray(time, float)
    v = np.asarray(smoothed, float)
    a = np.asarray(integrated_acceleration, float)
    c = np.asarray(confidence, float)
    if (
        len(t) < 2
        or v.shape != (len(t), 3)
        or a.shape != v.shape
        or c.shape != t.shape
        or np.any(np.diff(t) <= 0)
        or not np.isfinite(np.r_[t, v.ravel(), a.ravel(), c]).all()
        or np.any(c <= 0)
        or np.any(c > 1)
    ):
        raise ValueError("Invalid bridge streams")
    trusted = c >= config["trusted_confidence"]
    out = v.copy()
    intervals = []
    for left, right in zip(np.flatnonzero(trusted)[:-1], np.flatnonzero(trusted)[1:], strict=True):
        if right == left + 1:
            continue
        duration = t[right] - t[left]
        event = {
            "left_index": int(left),
            "right_index": int(right),
            "start": float(t[left]),
            "end": float(t[right]),
            "duration_s": float(duration),
        }
        if duration > config["maximum_duration_s"]:
            intervals.append(dict(event, status="too_long"))
            continue
        indices = np.arange(left, right + 1)
        s = ((t[indices] - t[left]) / duration)[:, None]
        curve = a[indices] - a[left] - s * (a[right] - a[left])
        alpha = 1 / (1 + (duration / config["inertial_decay_s"]) ** 2) if inertial else 0.0
        proposed = v[left] + s * (v[right] - v[left]) + alpha * curve
        blend = (1 - c[indices])[:, None]
        out[indices] = v[indices] + blend * (proposed - v[indices])
        intervals.append(dict(event, status="bridged", inertial_curvature_weight=alpha))
    return out, intervals


def lateral_regularization(
    velocity: NDArray, rotation: Rotation, gyro: NDArray, confidence: NDArray, config: dict
) -> NDArray:
    """Finite V=IMU lateral proxy only; mounting/point uncertainty is explicit.

    Applied at IMU origin, not falsely called an axle constraint. Normal/forward
    body components remain unchanged; slopes remain represented by full rotation.
    """
    body = rotation.inv().apply(velocity)
    sigma2 = (
        config["std_m_s"] ** 2
        + (np.linalg.norm(body, axis=1) * np.sin(np.deg2rad(config["mount_std_deg"]))) ** 2
        + (np.linalg.norm(gyro, axis=1) * config["point_std_m"]) ** 2
    )
    observation_variance = config["measurement_std_m_s"] ** 2 / np.asarray(confidence)
    gain = (1 - confidence) * observation_variance / (observation_variance + sigma2)
    body[:, 1] *= 1 - gain
    return rotation.apply(body)
