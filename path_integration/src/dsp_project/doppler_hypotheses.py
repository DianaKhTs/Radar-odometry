"""Spatially balanced Doppler support and offline finite-state motion selection."""

import numpy as np
from numpy.typing import NDArray


def cauchy_derivatives(
    xyz: NDArray, doppler: NDArray, velocity: NDArray, scale: float
) -> tuple[NDArray, NDArray]:
    """Gradient/Hessian of mean log(1+(residual/scale)^2), native radar velocity."""
    p, d, v = np.asarray(xyz, float), np.asarray(doppler, float), np.asarray(velocity, float)
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or d.shape != (len(p),)
        or v.shape != (3,)
        or not np.isfinite(np.r_[p.ravel(), d, v, scale]).all()
        or scale <= 0
        or len(p) < 3
        or np.any(np.linalg.norm(p, axis=1) <= 0)
    ):
        raise ValueError("Invalid Cauchy derivative inputs")
    rays = p / np.linalg.norm(p, axis=1)[:, None]
    residual = d + rays @ v
    denominator = scale**2 + residual**2
    gradient = 2 * rays.T @ (residual / denominator) / len(p)
    weights = (scale**2 - residual**2) / denominator**2
    hessian = 2 * (rays.T @ (rays * weights[:, None])) / len(p)
    return gradient, (hessian + hessian.T) / 2


def hypothesis_evidence(xyz: NDArray, doppler: NDArray, velocity: NDArray, config: dict) -> dict:
    """Evaluate every hypothesis on identical detections; tile means reduce density dominance.

    This is geometric consensus, not a stationary-object classifier or covariance.
    For 3D radar points +z is forward and +x is lateral. For planar points
    the columns are forward and lateral, respectively.
    """
    p = np.asarray(xyz, float)
    d = np.asarray(doppler, float)
    v = np.asarray(velocity, float)
    if (
        p.ndim != 2
        or p.shape[1] not in (2, 3)
        or d.shape != (len(p),)
        or v.shape != (p.shape[1],)
        or not np.isfinite(np.r_[p.ravel(), d, v]).all()
    ):
        raise ValueError("Invalid Doppler hypothesis")
    ranges = np.linalg.norm(p, axis=1)
    dimensions = p.shape[1]
    if len(p) < dimensions or np.any(ranges <= 0):
        raise ValueError("Undefined radar rays")
    rays = p / ranges[:, None]
    residual = d + rays @ v
    inlier = abs(residual) <= config["support_band_m_s"]
    forward, lateral = (0, 1) if dimensions == 2 else (2, 0)
    tile = np.column_stack(
        [
            np.floor(
                np.rad2deg(np.arctan2(p[:, lateral], p[:, forward])) / config["tile_azimuth_deg"]
            ),
            np.floor(ranges / config["tile_range_m"]),
        ]
    )
    _, ids = np.unique(tile, axis=0, return_inverse=True)
    count = np.bincount(ids)
    support = np.bincount(ids, weights=inlier.astype(float))
    occupied = count >= config["minimum_tile_points"]
    balanced = float(np.mean(support[occupied] / count[occupied])) if occupied.any() else 0.0
    singular = np.linalg.svd(rays[inlier], compute_uv=False)
    rank = int(np.linalg.matrix_rank(rays[inlier])) if inlier.any() else 0
    condition = float(singular[0] / singular[-1]) if rank == dimensions else 1e12
    fraction = float(inlier.mean())
    return {
        "fraction": fraction,
        "balanced_fraction": balanced,
        "condition": condition,
        "cauchy_mean_cost": float(np.mean(np.log1p((residual / config["cauchy_scale_m_s"]) ** 2))),
        "occupied_tiles": int(occupied.sum()),
        "inlier_tiles": int(np.sum(support[occupied] >= 3)),
        "admissible": bool(
            rank == dimensions
            and fraction >= config["minimum_fraction"]
            and condition <= config["maximum_condition"]
            and np.linalg.norm(v) <= config["maximum_speed_m_s"]
        ),
    }


def select_temporal_hypotheses(
    time: NDArray,
    velocity: NDArray,
    valid: NDArray,
    unary: NDArray,
    integrated_acceleration: NDArray,
    config: dict,
) -> tuple[NDArray, dict]:
    """Viterbi minimum finite energy; future data used, no posterior probabilities.

    velocity (N,K,3), validity/unary (N,K). Invalid hypothesis values are never read.
    Unary terms and engineering motion terms are not calibrated likelihoods.
    """
    t = np.asarray(time, float)
    v = np.asarray(velocity, float)
    ok = np.asarray(valid, bool)
    u = np.asarray(unary, float)
    a = np.asarray(integrated_acceleration, float)
    if (
        t.ndim != 1
        or len(t) < 2
        or v.ndim != 3
        or v.shape[0] != len(t)
        or v.shape[2] != 3
        or ok.shape != v.shape[:2]
        or u.shape != ok.shape
        or a.shape != (len(t), 3)
        or np.any(np.diff(t) <= 0)
        or not np.isfinite(np.r_[t, a.ravel()]).all()
        or not np.isfinite(v[ok]).all()
        or not np.isfinite(u[ok]).all()
        or np.any(~ok.any(axis=1))
    ):
        raise ValueError("Invalid finite-state streams")
    n, k = ok.shape
    previous = np.where(ok[0], u[0], np.inf)
    parent = np.zeros((n, k), int)
    for i in range(1, n):
        current = np.full(k, np.inf)
        scale = np.array(
            [config["transition_sigma_xy_m_s"]] * 2 + [config["transition_sigma_z_m_s"]]
        )
        scale = scale + config["acceleration_uncertainty_m_s2"] * (t[i] - t[i - 1])
        for candidate in np.flatnonzero(ok[i]):
            before = np.flatnonzero(ok[i - 1])
            delta = (v[i, candidate] - v[i - 1, before] - (a[i] - a[i - 1])) / scale
            magnitude = abs(delta)
            limit = config["transition_huber_delta"]
            rho = np.where(
                magnitude <= limit, 0.5 * magnitude**2, limit * (magnitude - 0.5 * limit)
            )
            cost = previous[before] + rho.sum(axis=1)
            best = int(np.argmin(cost))
            parent[i, candidate] = before[best]
            current[candidate] = cost[best] + u[i, candidate]
        previous = current
    chosen = np.zeros(n, int)
    chosen[-1] = np.argmin(previous)
    for i in range(n - 1, 0, -1):
        chosen[i - 1] = parent[i, chosen[i]]
    return chosen, {
        "energy": float(previous[chosen[-1]]),
        "switches": int(np.sum(np.diff(chosen) != 0)),
        "future_data_used": True,
    }
