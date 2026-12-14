"""Doppler numerical solvers. Return None for unobservable geometry or failed solves."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix, eye, hstack, vstack


def irls(design, doppler, seed, scale, iterations=1000, tolerance=1e-7):
    """Upstream Cauchy IRLS. Convergence is relative velocity change, not cost."""
    velocity = np.array(seed, dtype=float, copy=True)

    for _ in range(iterations):
        weight = 1 / np.hypot(1, (doppler - design @ velocity) / scale)
        candidate, _, rank, _ = np.linalg.lstsq(
            design * weight[:, None], doppler * weight, rcond=None
        )
        if rank < design.shape[1]:
            return velocity, False
        converged = np.linalg.norm(candidate - velocity) <= tolerance * (
            1 + np.linalg.norm(velocity)
        )
        velocity = candidate
        if converged:
            return velocity, True

    return velocity, False


def least_absolute(design, doppler, time_limit_s=5.0):
    """Sparse LAD epigraph LP. Admit only optimal, primal-feasible solutions."""
    n, dimensions = design.shape
    a, identity = csc_matrix(design), eye(n, format="csc")
    constraints = vstack([hstack([a, -identity]), hstack([-a, -identity])], format="csc")
    result = linprog(
        np.r_[np.zeros(dimensions), np.ones(n) / n],
        A_ub=constraints,
        b_ub=np.r_[doppler, -doppler],
        bounds=[(None, None)] * dimensions + [(0, None)] * n,
        method="highs",
        options={"time_limit": time_limit_s},
    )

    if not result.success:
        return None

    residual = doppler - design @ result.x[:dimensions]

    if np.max(abs(residual) - result.x[dimensions:]) > 1e-5:
        return None

    return result.x[:dimensions]


@dataclass(frozen=True)
class Consensus:
    velocity: np.ndarray
    condition: float


def ransac(design, doppler, *, seed=1729, trials=64, threshold=0.5):
    """Fixed trial count, largest consensus, squared residual tie break, one refit."""
    n, dimensions = design.shape

    if n < dimensions:
        return None

    rng = np.random.default_rng(seed)
    best, score = None, (-1, -np.inf)

    for _ in range(trials):
        ids = rng.choice(n, dimensions, replace=False)
        candidate, _, rank, _ = np.linalg.lstsq(design[ids], doppler[ids], rcond=None)
        if rank < dimensions:
            continue
        residual = doppler - design @ candidate
        mask = abs(residual) <= threshold
        candidate_score = (int(mask.sum()), -float(np.sum(residual[mask] ** 2)))
        if mask.sum() >= dimensions and candidate_score > score:
            best, score = mask, candidate_score

    if best is None:
        return None

    value, _, rank, singular = np.linalg.lstsq(design[best], doppler[best], rcond=None)

    return Consensus(value, float(singular[0] / singular[-1])) if rank == dimensions else None
