"""Planar static-scene Doppler fits; bearings are assumed exact, not calibrated."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class PlanarFit:
    velocity: NDArray
    residuals: NDArray
    condition: float
    converged: bool
    iterations: int


def fit_planar_velocity(
    bearings: ArrayLike,
    doppler: ArrayLike,
    *,
    method: str = "ols",
    scale: float = 0.48,
    max_iterations: int = 100,
    tolerance: float = 1e-6,
    trials: int = 48,
    rng: np.random.Generator | None = None,
) -> PlanarFit:
    """Solve d=-[cos(theta),sin(theta)]v, theta in radians, d/v in m/s.

    Cauchy uses OLS initialization. RANSAC uses two-point hypotheses, threshold
    ``scale`` and one consensus refit. Robust weights are numerical weights,
    not inverse variances. Failure/rank loss raises; nonconvergence is explicit.
    """
    theta, d = np.asarray(bearings, float), np.asarray(doppler, float)
    if (
        theta.ndim != 1
        or d.shape != theta.shape
        or len(d) < 2
        or not np.isfinite(np.r_[theta, d]).all()
        or not np.isfinite([scale, tolerance]).all()
        or min(scale, tolerance) <= 0
        or min(max_iterations, trials) < 1
        or method not in {"ols", "cauchy", "ransac"}
    ):
        raise ValueError("Invalid planar observations or fit configuration")
    design = -np.column_stack([np.cos(theta), np.sin(theta)])

    def solve(a, b):
        v, _, rank, singular = np.linalg.lstsq(a, b, rcond=None)
        if rank < 2:
            raise ValueError("Rank-deficient planar geometry")
        return v, float(singular[0] / singular[-1])

    v, condition = solve(design, d)
    iterations, converged = 1, True
    if method == "cauchy":
        converged = False
        for iteration in range(1, max_iterations + 1):
            iterations = iteration
            weight = 1 / np.hypot(1, (d - design @ v) / scale)
            candidate, condition = solve(design * weight[:, None], d * weight)
            converged = np.linalg.norm(candidate - v) <= tolerance * (1 + np.linalg.norm(v))
            v = candidate
            if converged:
                break
    elif method == "ransac":
        if rng is None:
            raise ValueError("RANSAC requires an explicit random generator")
        best, score = None, (-1, -np.inf)
        for _ in range(trials):
            ids = rng.choice(len(d), 2, replace=False)
            try:
                candidate, _ = solve(design[ids], d[ids])
            except ValueError:
                continue
            residual = d - design @ candidate
            mask = abs(residual) <= scale
            candidate_score = (int(mask.sum()), -float(np.sum(residual[mask] ** 2)))
            if mask.sum() >= 2 and candidate_score > score:
                best, score = mask, candidate_score
        if best is None:
            raise ValueError("No planar RANSAC consensus")
        v, condition = solve(design[best], d[best])
        iterations = trials
    return PlanarFit(v, d - design @ v, condition, converged, iterations)


def integrate_planar_segments(
    time: ArrayLike, velocity: ArrayLike, yaw: ArrayLike, valid: ArrayLike, *, max_gap: float
) -> tuple[NDArray, NDArray]:
    """Trapezoidal world-velocity integration; restart at zero after unsupported gaps.

    Returns local segment positions and IDs (-1 at invalid samples). No gap is
    bridged or stationary velocity invented. Yaw is world-from-radar about +z.
    This reconstructs the RADAR origin; no radar-to-IMU lever arm is assumed.
    """
    t, v, psi, mask = (
        np.asarray(time, float),
        np.asarray(velocity, float),
        np.asarray(yaw, float),
        np.asarray(valid, bool),
    )
    if (
        t.ndim != 1
        or v.shape != (len(t), 2)
        or psi.shape != t.shape
        or mask.shape != t.shape
        or not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
        or not np.isfinite(max_gap)
        or max_gap <= 0
        or not np.isfinite(v[mask]).all()
        or not np.isfinite(psi[mask]).all()
    ):
        raise ValueError("Invalid planar integration inputs")
    c, s = np.cos(psi), np.sin(psi)
    world = np.column_stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1]])
    positions = np.full_like(v, np.nan)
    segments = np.full(len(t), -1, int)
    segment = -1
    for i in np.flatnonzero(mask):
        if i == 0 or not mask[i - 1] or t[i] - t[i - 1] > max_gap:
            segment += 1
            positions[i] = 0
        else:
            positions[i] = positions[i - 1] + (world[i] + world[i - 1]) / 2 * (t[i] - t[i - 1])
        segments[i] = segment
    return positions, segments
