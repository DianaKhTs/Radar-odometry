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
