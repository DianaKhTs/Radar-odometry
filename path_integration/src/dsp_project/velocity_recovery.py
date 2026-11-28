"""Bounded numerical Doppler recovery and explicit measurement-age support.

L1: minimize sum(t_i), subject to -t <= d-A v <= t, A=-unit_ray.
These solvers establish numerical solutions, not static-background identity.
"""

import time
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import linprog
from scipy.sparse import csc_matrix, eye, hstack, vstack

from dsp_project.velocity import VelocityFit, fit_robust_velocity, fit_velocity


@dataclass(frozen=True)
class RecoveryCandidate:
    fit: VelocityFit | None
    accepted: bool
    evidence: dict


def fit_l1_velocity(
    xyz: ArrayLike, doppler: ArrayLike, *, time_limit_s: float = 5.0, solver: str = "highs"
) -> tuple[VelocityFit | None, dict]:
    """Full-detection sparse LAD LP; bounded CPU solver, explicit non-optimum status."""
    geometry = fit_velocity(xyz, doppler)
    if not np.isfinite(time_limit_s) or time_limit_s <= 0:
        raise ValueError("Positive finite L1 time limit required")
    if solver not in {"highs", "highs-ipm"}:
        raise ValueError("Unsupported L1 solver")
    points, d = np.asarray(xyz, float), np.asarray(doppler, float)
    dimensions = points.shape[1]
    design = -points / np.linalg.norm(points, axis=1)[:, None]
    n = len(d)
    a = csc_matrix(design)
    ident = eye(n, format="csc")
    matrix = vstack([hstack([a, -ident]), hstack([-a, -ident])], format="csc")
    bounds = [(None, None)] * dimensions + [(0, None)] * n
    tick = time.perf_counter()
    result = linprog(
        np.r_[np.zeros(dimensions), np.ones(n) / n],
        A_ub=matrix,
        b_ub=np.r_[d, -d],
        bounds=bounds,
        method=solver,
        options={"time_limit": time_limit_s},
    )
    evidence = {
        "solver": f"scipy.linprog/{solver}",
        "success": bool(result.success),
        "status": int(result.status),
        "message": str(result.message),
        "iterations": int(result.nit),
        "runtime_s": time.perf_counter() - tick,
    }
    if not result.success:
        return None, evidence
    residual = d - design @ result.x[:dimensions]
    violation = float(np.max(np.abs(residual) - result.x[dimensions:]))
    evidence.update(
        mean_absolute_residual_m_s=float(np.mean(abs(residual))), primal_max_violation_m_s=violation
    )
    if not np.isfinite(result.x).all() or violation > 1e-5:
        evidence.update(success=False, message="Invalid LP primal solution")
        return None, evidence
    return VelocityFit(
        result.x[:dimensions].copy(), residual, geometry.singular_values, geometry.condition
    ), evidence


def recovery_support(xyz: ArrayLike, fit: VelocityFit, config: dict) -> dict:
    """Conservative bearing-aware residual band and unweighted support rank/condition.

    Engineering guards only: accepted detections can still belong to moving objects.
    No influence weights are interpreted as measurement inverse variance.
    """
    points = np.asarray(xyz, float)
    dimensions = points.shape[1]
    rays = points / np.linalg.norm(points, axis=1)[:, None]
    band = config["sigma_multiplier"] * np.hypot(
        config["doppler_std_m_s"],
        np.sin(np.deg2rad(config["bearing_std_deg"])) * np.linalg.norm(fit.velocity),
    )
    mask = abs(fit.residuals) <= band
    singular = np.linalg.svd(rays[mask], compute_uv=False) if mask.any() else np.array([])
    rank = int(np.linalg.matrix_rank(rays[mask])) if mask.any() else 0
    condition = float(singular[0] / singular[-1]) if rank == dimensions else None
    accepted = bool(
        np.isfinite(fit.velocity).all()
        and mask.sum() >= config["minimum_points"]
        and mask.mean() >= config["minimum_fraction"]
        and rank == dimensions
        and condition <= config["maximum_condition"]
    )
    return {
        "accepted": accepted,
        "points": int(mask.sum()),
        "fraction": float(mask.mean()),
        "band_m_s": float(band),
        "rank": rank,
        "condition": condition,
    }


def recover_velocity(
    xyz: ArrayLike, doppler: ArrayLike, fit: VelocityFit, config: dict, *, mode: str = "all"
) -> dict[str, RecoveryCandidate]:
    """Compute controlled alternatives only after a rejected first Cauchy fit.

    Initial seed and extension share exactly the same Doppler objective/tolerance.
    Direct L1 has a different objective; its Cauchy cost is diagnostic, not its gate.
    """
    if mode not in {"all", "cascade"}:
        raise ValueError("Unknown recovery execution mode")
    scale = config["cauchy_scale_m_s"]
    results = {}

    def candidate(name, value, success, evidence):
        support = recovery_support(xyz, value, config["support"]) if value is not None else None
        accepted = bool(success and support is not None and support["accepted"])
        evidence.update(support=support, accepted=accepted)
        if value is not None:
            evidence.update(
                velocity_m_s=value.velocity.tolist(),
                cauchy_objective=float(np.log1p((value.residuals / scale) ** 2).sum()),
            )
        results[name] = RecoveryCandidate(value, accepted, evidence)

    tick = time.perf_counter()
    extra = config["maximum_cauchy_iterations"] - config["initial_iterations"]
    extended, ok, n = fit_robust_velocity(
        xyz,
        doppler,
        loss_scale=scale,
        max_iterations=extra,
        tolerance=config["cauchy_tolerance"],
        initial_velocity=fit.velocity,
    )
    candidate(
        "extend_cauchy",
        extended,
        ok,
        {
            "converged": ok,
            "total_iterations": n + config["initial_iterations"],
            "runtime_s": time.perf_counter() - tick,
            "velocity_change_from_200_m_s": float(np.linalg.norm(extended.velocity - fit.velocity)),
        },
    )
    results["extend_numeric"] = RecoveryCandidate(
        extended,
        ok,
        dict(
            results["extend_cauchy"].evidence,
            accepted=ok,
            admission="original numerical convergence only",
        ),
    )
    if mode == "cascade" and results["extend_cauchy"].accepted:
        return results
    l1, lp = fit_l1_velocity(
        xyz,
        doppler,
        time_limit_s=config["l1_time_limit_s"],
        solver=config.get("l1_solver", "highs"),
    )
    candidate("l1_fallback", l1, lp["success"], lp)
    if l1 is not None:
        tick = time.perf_counter()
        warm, ok, n = fit_robust_velocity(
            xyz,
            doppler,
            loss_scale=scale,
            max_iterations=config["maximum_cauchy_iterations"],
            tolerance=config["cauchy_tolerance"],
            initial_velocity=l1.velocity,
        )
        candidate(
            "l1_cauchy",
            warm,
            ok,
            {"converged": ok, "iterations": n, "runtime_s": time.perf_counter() - tick},
        )
    else:
        candidate("l1_cauchy", None, False, {"converged": False, "reason": "L1 seed unavailable"})
    return results


def continuous_support(
    time: NDArray, radar_time: NDArray, accepted: NDArray, maximum_age_s: float
) -> tuple[NDArray, int]:
    """Measurement ages and first unsupported index; future reacquisition never restarts."""
    if (
        time.ndim != 1
        or radar_time.ndim != 1
        or accepted.shape != radar_time.shape
        or accepted.dtype != np.bool_
        or np.any(np.diff(time) <= 0)
        or np.any(np.diff(radar_time) <= 0)
        or not np.isfinite(np.r_[time, radar_time]).all()
        or not np.isfinite(maximum_age_s)
        or maximum_age_s <= 0
    ):
        raise ValueError("Invalid support stream")
    valid = radar_time[accepted]
    index = np.searchsorted(valid, time, side="right") - 1
    age = np.full(len(time), np.inf)
    good = index >= 0
    age[good] = time[good] - valid[index[good]]
    failures = np.flatnonzero(age > maximum_age_s)
    return age, int(failures[0]) if len(failures) else len(time)


def choose_recovery(
    candidates: dict[str, RecoveryCandidate], *, compare_cost: bool = False
) -> str | None:
    """Choose a supported solution, optionally comparing the same Cauchy objective.

    L1 cost is never directly compared to Cauchy cost. Near-ties prefer cheaper
    extension. A lower Cauchy objective remains no proof of correct ego-motion.
    """
    ext = candidates["extend_cauchy"]
    warm = candidates.get("l1_cauchy")
    if ext.accepted:
        if compare_cost and warm is not None and warm.accepted:
            cost = ext.evidence["cauchy_objective"]
            if warm.evidence["cauchy_objective"] < cost - 1e-9 * (1 + abs(cost)):
                return "l1_cauchy"
        return "extend_cauchy"
    if warm is not None and warm.accepted:
        return "l1_cauchy"
    return "l1_fallback" if candidates["l1_fallback"].accepted else None
