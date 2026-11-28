"""Radar-only Doppler translation and planar scan-matching yaw baseline."""

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from dsp_project.pcd import read_pcd


def planar_icp(
    current: np.ndarray,
    previous: np.ndarray,
    guess: np.ndarray,
    max_distance: float = 2.0,
    iterations: int = 30,
) -> tuple[np.ndarray, dict]:
    """Current-to-previous 2D rigid transform, nearest neighbors, 70% trimming.

    Requires at least ten supported matches. Maximum-iteration estimates are
    retained with explicit nonconvergence status; no reference-guided tuning.
    """
    if min(len(current), len(previous)) < 10:
        raise ValueError("Insufficient radar geometry for planar scan matching")
    tree = cKDTree(previous)
    transform = guess.copy()
    converged = False
    for _iteration in range(iterations):
        moved = current @ transform[:2, :2].T + transform[:2, 2]
        distance, index = tree.query(moved)
        valid = distance < max_distance
        if valid.sum() < 10:
            raise ValueError("Insufficient gated scan-matching correspondences")
        cutoff = np.quantile(distance[valid], 0.7)
        keep = valid & (distance <= cutoff)
        if keep.sum() < 10:
            raise ValueError("Insufficient trimmed scan-matching correspondences")
        a, b = current[keep], previous[index[keep]]
        u, _, vt = np.linalg.svd((a - a.mean(axis=0)).T @ (b - b.mean(axis=0)))
        rotation = vt.T @ np.diag([1.0, np.linalg.det(vt.T @ u.T)]) @ u.T
        new = np.eye(3)
        new[:2, :2] = rotation
        new[:2, 2] = b.mean(axis=0) - rotation @ a.mean(axis=0)
        delta = np.linalg.norm(new - transform)
        transform = new
        if delta < 1e-5:
            converged = True
            break
    return transform, {
        "converged": converged,
        "iterations": _iteration + 1,
        "matches": int(keep.sum()),
        "residual_rmse_m": float(np.sqrt(np.mean(distance[keep] ** 2))),
    }


def radar_only_trajectory(
    folder: Path,
    stamps: list[str],
    velocity: np.ndarray,
    body_from_radar: np.ndarray,
    body_from_imu: np.ndarray,
    output_times: np.ndarray,
    *,
    scan_times: np.ndarray | None = None,
) -> tuple[np.ndarray, Rotation, list[dict]]:
    """No raw IMU/reference inputs. Constant body roll/pitch (planar assumption).

    Doppler estimates translate; independent consecutive point sets estimate yaw.
    Calibration transports outputs to IMU origin for evaluation only.
    """
    t = np.array(list(map(float, stamps))) if scan_times is None else np.asarray(scan_times)
    if t.shape != (len(stamps),) or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Finite increasing scan times must match file stems")
    rbr = body_from_radar[:3, :3]
    ell = body_from_radar[:3, 3]

    def points(i: int) -> np.ndarray:
        c = read_pcd(folder / f"{stamps[i]}.pcd")
        xyz = np.column_stack([c[a] for a in "xyz"])
        ranges = np.linalg.norm(xyz, axis=1)
        valid = (
            np.isfinite(xyz).all(axis=1) & np.isfinite(c["doppler"]) & (ranges > 3) & (ranges < 60)
        )
        residual = np.full(len(c), np.inf)
        residual[valid] = c["doppler"][valid] + (xyz[valid] / ranges[valid, None]) @ velocity[i]
        valid &= abs(residual) < 0.5
        xy = (xyz[valid] @ rbr.T + ell)[:, :2]
        _, index = np.unique(np.floor(xy / 0.5), axis=0, return_index=True)
        return xy[index]

    yaw = np.zeros(len(t))
    p = np.zeros((len(t), 3))
    diagnostics = []
    previous = points(0)
    for i in range(1, len(t)):
        current = points(i)
        dt = t[i] - t[i - 1]
        guess = np.eye(3)
        guess[:2, 2] = (rbr @ (0.5 * (velocity[i] + velocity[i - 1])))[:2] * dt
        relative, info = planar_icp(current, previous, guess)
        angle = np.arctan2(relative[1, 0], relative[0, 0])
        yaw[i] = yaw[i - 1] + angle
        omega = np.array([0, 0, angle / dt])
        body_v = rbr @ velocity[i - 1] - np.cross(omega, ell)
        p[i] = (
            p[i - 1] + Rotation.from_rotvec([0, 0, 0.5 * (yaw[i] + yaw[i - 1])]).apply(body_v) * dt
        )
        diagnostics.append({"time": stamps[i], **info, "yaw_increment_rad": float(angle)})
        previous = current
    rb = Rotation.from_rotvec(np.column_stack([np.zeros(len(t)), np.zeros(len(t)), yaw]))
    position = p + rb.apply(body_from_imu[:3, 3])
    ri = rb * Rotation.from_matrix(body_from_imu[:3, :3])
    if output_times[0] < t[0] or output_times[-1] > t[-1]:
        raise ValueError("Radar-only output extrapolation is forbidden")
    result = np.column_stack([np.interp(output_times, t, c) for c in position.T])
    return result - result[0], Slerp(t - t[0], ri)(output_times - t[0]), diagnostics
