"""Static-scene Doppler velocity fitting at the radar origin, in radar axes."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class VelocityFit:
    velocity: NDArray
    residuals: NDArray
    singular_values: NDArray
    condition: float


def fit_velocity(xyz: ArrayLike, doppler: ArrayLike, sigma: ArrayLike | None = None) -> VelocityFit:
    """Solve d=-u·v by SVD for 2D or 3D rays; optional sigma is Doppler std in m/s.

    Weights describe Doppler noise only, with bearings treated as exact. No
    calibrated velocity covariance is claimed. Invalid inputs and rank loss
    raise ValueError rather than returning a fabricated velocity.
    """
    points = np.asarray(xyz, dtype=float)
    d = np.asarray(doppler, dtype=float)
    if points.ndim != 2 or points.shape[1] not in (2, 3) or d.shape != (len(points),):
        raise ValueError("Expected points (N,2) or (N,3), doppler (N,)")
    dimensions = points.shape[1]
    ranges = np.linalg.norm(points, axis=1)
    if len(points) < dimensions or not np.isfinite(points).all() or not np.isfinite(d).all():
        raise ValueError("At least one finite observation per dimension is required")
    if np.any(ranges <= 0):
        raise ValueError("Zero-range detections have undefined bearings")
    design = -points / ranges[:, None]
    scale = np.ones(len(d)) if sigma is None else np.asarray(sigma, dtype=float)
    if scale.shape != d.shape or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Doppler standard deviations must be finite and positive")
    velocity, _, rank, singular = np.linalg.lstsq(design / scale[:, None], d / scale, rcond=None)
    if rank < dimensions:
        raise ValueError("Rank-deficient Doppler geometry")
    return VelocityFit(velocity, d - design @ velocity, singular, float(singular[0] / singular[-1]))


def fit_robust_velocity(
    xyz: ArrayLike,
    doppler: ArrayLike,
    *,
    loss_scale: float,
    max_iterations: int = 50,
    tolerance: float = 1e-7,
    loss: str = "cauchy",
    initial_velocity: ArrayLike | None = None,
) -> tuple[VelocityFit, bool, int]:
    """Cauchy IRLS initialized by OLS; return fit, convergence, iterations.

    loss_scale is in m/s. IRLS influence weights are numerical weights, not
    measurement variances; no uncertainty calibration or global optimum is
    implied. An optional seed changes initialization only; None preserves OLS.
    Rank loss raises rather than hiding loss of directional support.
    """
    if not np.isfinite(loss_scale) or loss_scale <= 0 or max_iterations < 1:
        raise ValueError("Positive scale and iteration limit required")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Positive tolerance required")
    if loss not in ("cauchy", "welsch"):
        raise ValueError("Unsupported robust loss")
    fit = fit_velocity(xyz, doppler)
    if initial_velocity is not None:
        seed = np.asarray(initial_velocity, dtype=float)
        if seed.shape != fit.velocity.shape or not np.isfinite(seed).all():
            raise ValueError("Initial velocity must be finite and match point dimensions")
        points = np.asarray(xyz, dtype=float)
        design = -points / np.linalg.norm(points, axis=1)[:, None]
        fit = VelocityFit(
            seed.copy(),
            np.asarray(doppler, float) - design @ seed,
            fit.singular_values,
            fit.condition,
        )
    for iteration in range(1, max_iterations + 1):
        # sqrt(1/w) implements influence weighting in the shared SVD solve.
        scaled = fit.residuals / loss_scale
        if loss == "cauchy":
            numerical_scale = np.hypot(1, scaled)
        else:
            # Clip exponent to avoid overflow; essentially rejected rows remain tiny.
            numerical_scale = np.exp(np.minimum(0.5 * scaled**2, 350))
        candidate = fit_velocity(xyz, doppler, numerical_scale)
        converged = np.linalg.norm(candidate.velocity - fit.velocity) <= tolerance * (
            1 + np.linalg.norm(fit.velocity)
        )
        fit = candidate
        if converged:
            return fit, True, iteration
    return fit, False, max_iterations


def fit_ransac_velocity(
    xyz: ArrayLike,
    doppler: ArrayLike,
    *,
    rng: np.random.Generator,
    threshold: float = 0.25,
    trials: int = 100,
) -> VelocityFit:
    """Three-point RANSAC followed by one inlier refit; threshold in m/s.

    Exactly `trials` samples; largest consensus wins, squared inlier residuals
    break ties. No valid consensus raises explicitly. Reported residuals refer
    to all original observations; singular values describe the inlier refit.
    """
    if np.shape(xyz)[1:] != (3,):
        raise ValueError("Three-point RANSAC requires xyz (N,3)")
    fit_velocity(xyz, doppler)  # Shared interface and rank validation.
    if not np.isfinite(threshold) or threshold <= 0 or trials < 1:
        raise ValueError("Positive RANSAC threshold and trials required")
    points, d = np.asarray(xyz, float), np.asarray(doppler, float)
    design = -points / np.linalg.norm(points, axis=1)[:, None]
    best, score = None, (-1, -np.inf)
    for _ in range(trials):
        sample = rng.choice(len(d), size=3, replace=False)
        try:
            candidate = fit_velocity(points[sample], d[sample])
        except ValueError:
            continue
        residual = d - design @ candidate.velocity
        mask = abs(residual) <= threshold
        new_score = (int(mask.sum()), -float(np.sum(residual[mask] ** 2)))
        if mask.sum() >= 3 and new_score > score:
            best, score = mask, new_score
    if best is None:
        raise ValueError("No RANSAC consensus")
    fit = fit_velocity(points[best], d[best])
    return VelocityFit(fit.velocity, d - design @ fit.velocity, fit.singular_values, fit.condition)
