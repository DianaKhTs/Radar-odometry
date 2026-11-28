"""Offline velocity interpolation and robust sparse smoothing, without pose truth.

World components are smoothed independently with finite acceleration/discrete
jerk penalties. Whole supported segments use future measurements; this is not
causal filtering. Long gaps and unbracketed edges remain unsupported.
"""

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve


def _observations(t: NDArray, y: NDArray) -> None:
    if (
        t.ndim != 1
        or len(t) < 2
        or y.shape != (len(t), 3)
        or not np.isfinite(np.r_[t, y.ravel()]).all()
        or np.any(np.diff(t) <= 0)
    ):
        raise ValueError("Finite increasing times and velocity (N,3), N>=2 required")


def timestamp_weights(t: NDArray) -> NDArray:
    """Nominal trapezoidal time weights, computed BEFORE measurement masking."""
    if t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Increasing nominal timestamps required")
    dt = np.diff(t)
    return np.r_[dt[0] / 2, (dt[:-1] + dt[1:]) / 2, dt[-1] / 2]


def smooth_velocity(
    t: NDArray,
    y: NDArray,
    measurement_time_weight: NDArray,
    *,
    tau_s: float,
    order: int,
    loss: str,
    sigma_m_s: float = 0.3,
    huber_delta: float = 1.5,
    maximum_iterations: int = 100,
    tolerance_m_s: float = 1e-5,
    derivative_scale: NDArray | None = None,
) -> tuple[NDArray, dict]:
    """Minimize time-weighted robust fidelity plus derivative penalty by IRLS.

    q_i retain nominal time weights after masking, not an inflated weight at gap
    boundaries. The returned residual weights are not covariance estimates.
    """
    _observations(t, y)
    q = np.asarray(measurement_time_weight, float)
    if (
        q.shape != t.shape
        or not np.isfinite(q).all()
        or np.any(q <= 0)
        or order not in {1, 2}
        or loss not in {"quadratic", "huber"}
        or not np.isfinite([tau_s, sigma_m_s, huber_delta, tolerance_m_s]).all()
        or min(tau_s, sigma_m_s, huber_delta, tolerance_m_s) <= 0
        or maximum_iterations < 1
    ):
        raise ValueError("Invalid smoothing settings/weights")
    n = len(t)
    dt = np.diff(t)
    if order == 1:
        derivative = diags([-1 / dt, 1 / dt], [0, 1], shape=(n - 1, n), format="csc")
        h = dt
    elif n >= 3:
        h = (dt[:-1] + dt[1:]) / 2
        derivative = diags(
            [1 / (h * dt[:-1]), -(1 / dt[:-1] + 1 / dt[1:]) / h, 1 / (h * dt[1:])],
            [0, 1, 2],
            shape=(n - 2, n),
            format="csc",
        )
    else:
        # Two endpoint observations determine a linear velocity, the jerk nullspace.
        return y.copy(), {
            "converged": True,
            "iterations": 0,
            "downweighted_fraction": 0.0,
            "objective": 0.0,
        }
    if derivative_scale is not None:
        ds = np.asarray(derivative_scale, float)
        if ds.shape != h.shape or not np.isfinite(ds).all() or np.any(ds <= 0):
            raise ValueError("Positive finite scale per derivative row required")
        h = h * ds
    penalty = (derivative.T @ diags(h) @ derivative) * tau_s ** (2 * order)
    x = y.copy()
    converged = False
    old_cost = None
    cost_increases = 0

    def objective(value):
        r = abs((value - y) / sigma_m_s)
        rho = (
            0.5 * r**2
            if loss == "quadratic"
            else np.where(r <= huber_delta, 0.5 * r**2, huber_delta * r - 0.5 * huber_delta**2)
        )
        return float(
            np.sum(q[:, None] * rho)
            + 0.5
            * np.sum(h[:, None] * (derivative @ value) ** 2)
            * tau_s ** (2 * order)
            / sigma_m_s**2
        )

    for _iteration in range(1, maximum_iterations + 1):
        residual = abs((x - y) / sigma_m_s)
        w = (
            np.ones_like(x)
            if loss == "quadratic"
            else np.minimum(1.0, huber_delta / np.maximum(residual, 1e-15))
        )
        candidate = np.column_stack(
            [spsolve(penalty + diags(q * w[:, j]), q * w[:, j] * y[:, j]) for j in range(3)]
        )
        if not np.isfinite(candidate).all():
            raise ValueError("Nonfinite smoother solution")
        cost = objective(candidate)
        if old_cost is not None and cost > old_cost + 1e-8 * (1 + abs(old_cost)):
            cost_increases += 1
        change = float(abs(candidate - x).max())
        x = candidate
        old_cost = cost
        if change <= tolerance_m_s or loss == "quadratic":
            converged = True
            break
    if not converged:
        raise ValueError(f"Smoother did not converge in {maximum_iterations} iterations")
    return x, {
        "converged": True,
        "iterations": _iteration,
        "objective": objective(x),
        "objective_increases": cost_increases,
        "maximum_measurement_change_m_s": float(abs(x - y).max()),
        "downweighted_fraction": float((abs((x - y) / sigma_m_s) > huber_delta).mean())
        if loss == "huber"
        else 0.0,
    }


def integrate_linear(t: NDArray, velocity: NDArray, query: NDArray) -> NDArray:
    """Exact piecewise-linear velocity integral, zero at query[0]; no extrapolation."""
    _observations(t, velocity)
    if (
        query.ndim != 1
        or len(query) < 1
        or not np.isfinite(query).all()
        or np.any(np.diff(query) <= 0)
        or query[0] < t[0]
        or query[-1] > t[-1]
    ):
        raise ValueError("Queries must be increasing and bracketed by velocity knots")
    dt = np.diff(t)
    prefix = np.vstack(
        [np.zeros(3), np.cumsum(0.5 * (velocity[:-1] + velocity[1:]) * dt[:, None], axis=0)]
    )
    i = np.minimum(np.searchsorted(t, query, side="right") - 1, len(t) - 2)
    delta = query - t[i]
    area = (
        prefix[i]
        + velocity[i] * delta[:, None]
        + 0.5 * (velocity[i + 1] - velocity[i]) / dt[i, None] * delta[:, None] ** 2
    )
    return area - area[0]


def reconstruct_offline(
    t: NDArray,
    y: NDArray,
    accepted: NDArray,
    query: NDArray,
    *,
    maximum_bracket_s: float,
    method: dict,
    settings: dict,
) -> tuple[NDArray, NDArray, dict]:
    """Use first connected bracketed segment, permanently stopping before long gaps.

    Masked/rejected velocity values are never read. Input y may contain NaNs in
    those rows. Return supported query prefix, positions and solver evidence.
    """
    if (
        t.ndim != 1
        or y.shape != (len(t), 3)
        or accepted.shape != t.shape
        or accepted.dtype != np.bool_
        or not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
        or query.ndim != 1
        or not len(query)
        or np.any(np.diff(query) <= 0)
        or not np.isfinite(query).all()
        or not np.isfinite(maximum_bracket_s)
        or maximum_bracket_s <= 0
    ):
        raise ValueError("Invalid offline streams")
    indices = np.flatnonzero(accepted)
    if len(indices) < 2:
        raise ValueError("At least two accepted observations required")
    obs = t[indices]
    start = int(np.searchsorted(obs, query[0], side="right") - 1)
    if start < 0:
        raise ValueError("Initial time lacks a left bracket")
    breaks = np.flatnonzero(np.diff(obs[start:]) > maximum_bracket_s)
    end = start + int(breaks[0]) + 1 if len(breaks) else len(indices)
    indices = indices[start:end]
    if len(indices) < 2:
        raise ValueError("Initial time lacks supported right bracket")
    qt = query[query <= t[indices[-1]]]
    if not len(qt):
        raise ValueError("No bracketed output interval")
    knots = t[indices]
    values = y[indices]
    _observations(knots, values)
    evidence = {
        "accepted_knots": len(indices),
        "last_bracket_unix_s": float(knots[-1]),
        "future_data_used": True,
        "long_gap_stop": bool(len(breaks)),
        "method": method,
    }
    if method["kind"] == "smooth":
        values, diagnostic = smooth_velocity(
            knots,
            values,
            timestamp_weights(t)[indices],
            tau_s=method["tau_s"],
            order=method["order"],
            loss=method["loss"],
            sigma_m_s=settings["measurement_sigma_m_s"],
            huber_delta=settings["huber_delta"],
            maximum_iterations=settings["maximum_iterations"],
            tolerance_m_s=settings["tolerance_m_s"],
        )
        evidence["solver"] = diagnostic
    elif method["kind"] != "linear":
        raise ValueError("Unknown offline velocity method")
    return qt, integrate_linear(knots, values, qt), evidence


def radar_to_world(
    radar_time, radar_velocity, accepted, imu_time, gyro, orientation, imu_from_radar
):
    """World velocity at observation times, preserving the IMU-origin lever correction.

    orientation is world-from-IMU at every raw IMU timestamp. Rejected/masked
    velocity rows are ignored, including nonfinite sentinel values.
    """
    from scipy.spatial.transform import Slerp

    if (
        radar_velocity.shape != (len(radar_time), 3)
        or accepted.shape != radar_time.shape
        or accepted.dtype != np.bool_
        or gyro.shape != (len(imu_time), 3)
        or len(orientation) != len(imu_time)
        or np.any(np.diff(imu_time) <= 0)
        or np.any(np.diff(radar_time) <= 0)
    ):
        raise ValueError("Invalid radar/gyro transformation streams")
    query = radar_time[accepted]
    if not len(query) or query[0] < imu_time[0] or query[-1] > imu_time[-1]:
        raise ValueError("Radar observations lack IMU orientation support")
    omega = np.column_stack([np.interp(query, imu_time, c) for c in gyro.T])
    body = radar_velocity[accepted] @ imu_from_radar[:3, :3].T - np.cross(
        omega, imu_from_radar[:3, 3]
    )
    if not np.isfinite(body).all():
        raise ValueError("Nonfinite accepted velocity")
    rotation = Slerp(imu_time - imu_time[0], orientation)(query - imu_time[0])
    result = np.full_like(radar_velocity, np.nan, dtype=float)
    result[accepted] = rotation.apply(body)
    return result
