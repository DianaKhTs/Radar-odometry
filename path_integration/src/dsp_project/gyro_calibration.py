"""Offline gyro/frame synchronization diagnostics from relative SO(3) motion.

    Log(R_L(t0).T R_L(t1)) = C_LI Log(Q_I(t0-tau).T Q_I(t1-tau)).
Positive tau assigns gyro sample t to reference time t+tau. Turn-on gyro bias
is fixed from a separately certified stationary window. No pose references enter
the trajectory estimator through this module; fitted parameters are offline.
"""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp


def integrate_gyro(time: np.ndarray, gyro: np.ndarray, bias: np.ndarray) -> Rotation:
    """Midpoint gyro-only prefixes; interval support must exclude any raw gaps.

    A prefix across a gap is arbitrary, but cancels in Q(a)^-1 Q(b) for a/b in
    the same supported segment. Never use a relative increment spanning a gap.
    """
    if (
        time.ndim != 1
        or len(time) < 2
        or not np.isfinite(time).all()
        or np.any(np.diff(time) <= 0)
        or gyro.shape != (len(time), 3)
        or np.asarray(bias).shape != (3,)
        or not np.isfinite(gyro).all()
        or not np.isfinite(bias).all()
    ):
        raise ValueError("Finite increasing gyro stream and bias required")
    increments = Rotation.from_rotvec(((gyro[:-1] + gyro[1:]) / 2 - bias) * np.diff(time)[:, None])
    quaternions = np.empty((len(time), 4))
    current = Rotation.identity()
    quaternions[0] = current.as_quat()
    for i, increment in enumerate(increments, start=1):
        current = current * increment
        quaternions[i] = current.as_quat()
    return Rotation.from_quat(quaternions)


def supported_intervals(
    time: np.ndarray, starts: np.ndarray, ends: np.ndarray, margin: float, max_gap: float
) -> np.ndarray:
    """Require complete support for every lag within +/- margin, including brackets."""
    if (
        time.ndim != 1
        or len(time) < 2
        or starts.shape != ends.shape
        or not np.isfinite(np.r_[time, starts, ends, margin, max_gap]).all()
        or np.any(np.diff(time) <= 0)
        or margin < 0
        or max_gap <= 0
    ):
        raise ValueError("Invalid timestamp support definition")
    left = np.clip(np.searchsorted(time, starts - margin, side="right") - 1, 0, len(time) - 1)
    right = np.clip(np.searchsorted(time, ends + margin), 0, len(time) - 1)
    bad_prefix = np.r_[0, np.cumsum(np.diff(time) > max_gap)]
    return (
        (starts - margin >= time[0])
        & (ends + margin <= time[-1])
        & (ends > starts)
        & (bad_prefix[right] == bad_prefix[left])
    )


def relative_vectors(
    time: np.ndarray, rotations: Rotation, starts: np.ndarray, ends: np.ndarray, lag: float = 0.0
) -> np.ndarray:
    """SO(3) increments without angular-rate differentiation; query t-lag."""
    interpolate = Slerp(time - time[0], rotations)
    a = interpolate(starts - lag - time[0])
    b = interpolate(ends - lag - time[0])
    return (a.inv() * b).as_rotvec()


def fit_frame_rotation(
    reference: np.ndarray,
    predicted: np.ndarray,
    *,
    information_ratio: float = 0.01,
    max_angle_deg: float = 5.0,
    robust_scale_deg: float = 0.1,
) -> tuple[Rotation, dict]:
    """Small correction D in lidar axes; freeze weak rotation components at zero.

    J=-[predicted]x, so J.T J=sum(|v|² I-vv.T). Eigenmodes below the relative
    information threshold are excluded, not filled by an arbitrary Wahba spin.
    Robust influence is a fitting choice, not a physical inverse variance.
    """
    if (
        reference.shape != predicted.shape
        or reference.ndim != 2
        or reference.shape[1] != 3
        or len(reference) < 3
        or not np.isfinite(reference).all()
        or not np.isfinite(predicted).all()
        or not 0 < information_ratio <= 1
        or min(max_angle_deg, robust_scale_deg) <= 0
    ):
        raise ValueError("Invalid paired rotation increments or fitting limits")
    information = np.eye(3) * np.sum(predicted**2) - predicted.T @ predicted
    values, vectors = np.linalg.eigh(information)
    if values[-1] <= 0:
        raise ValueError("No rotational excitation")
    active = values >= information_ratio * values[-1]
    basis = vectors[:, active]
    limit = np.deg2rad(max_angle_deg)

    def residual(parameters: np.ndarray) -> np.ndarray:
        correction = Rotation.from_rotvec(basis @ parameters)
        return (correction.apply(predicted) - reference).ravel()

    fit = least_squares(
        residual,
        np.zeros(basis.shape[1]),
        bounds=(-limit, limit),
        loss="soft_l1",
        f_scale=np.deg2rad(robust_scale_deg),
        ftol=1e-11,
        xtol=1e-11,
        gtol=1e-11,
    )
    correction = Rotation.from_rotvec(basis @ fit.x)
    return correction, {
        "success": bool(fit.success),
        "robust_cost": float(fit.cost),
        "observable_rotation_directions": int(active.sum()),
        "information_eigenvalues": values.tolist(),
        "active_basis_lidar": basis.tolist(),
        "frozen_weak_axes_lidar": vectors[:, ~active].tolist(),
        "correction_rotvec_deg": np.rad2deg(correction.as_rotvec()).tolist(),
        "correction_angle_deg": float(np.rad2deg(correction.magnitude())),
        "limit_reached": bool(np.any(abs(fit.x) > 0.99 * limit) or correction.magnitude() > limit),
    }


def increment_score(reference: np.ndarray, predicted: np.ndarray) -> dict:
    """Reference-assisted discrepancy; no fitted alignment in the scoring function."""
    if not len(reference):
        return {"count": 0}
    residual = predicted - reference
    return {
        "count": len(reference),
        "rotation_vector_rmse_deg": float(
            np.rad2deg(np.sqrt(np.mean(np.sum(residual**2, axis=1))))
        ),
        "component_mean_deg": np.rad2deg(residual.mean(axis=0)).tolist(),
        "rotation_magnitude_rmse_deg": float(
            np.rad2deg(
                np.sqrt(
                    np.mean(
                        (np.linalg.norm(predicted, axis=1) - np.linalg.norm(reference, axis=1)) ** 2
                    )
                )
            )
        ),
    }
