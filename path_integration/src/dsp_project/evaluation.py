"""Metric trajectory evaluation with explicit rigid, no-scale alignment."""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def evaluate_trajectory(
    t: np.ndarray, p: np.ndarray, r: Rotation, gt: np.ndarray, gr: Rotation
) -> tuple[dict, np.ndarray]:
    """Samplewise ATE, initial-pose drift and exact-time relative pose errors.

    SE3 fits one rigid transformation without scale. Initial-pose alignment
    uses the first pose only; reference poses are used solely in evaluation.
    RPE starts every second, with linear position and Slerp rotation queries.
    """
    align = gr[0] * r[0].inv()
    aligned = align.apply(p - p[0]) + gt[0]
    error = np.linalg.norm(aligned - gt, axis=1)
    x, y = p - p.mean(axis=0), gt - gt.mean(axis=0)
    u, _, vt = np.linalg.svd(x.T @ y)
    proper = np.diag([1, 1, np.linalg.det(vt.T @ u.T)])
    fitted = x @ (vt.T @ proper @ u.T).T + gt.mean(axis=0)
    rm, gm = (align * r).as_matrix(), gr.as_matrix()
    heading = np.arctan2(rm[:, 1, 0], rm[:, 0, 0]) - np.arctan2(gm[:, 1, 0], gm[:, 0, 0])
    heading = np.rad2deg(np.arctan2(np.sin(heading), np.cos(heading)))
    length = float(np.linalg.norm(np.diff(gt, axis=0), axis=1).sum())
    report = {
        "samples": len(t),
        "duration_s": float(t[-1] - t[0]),
        "reference_distance_m": length,
        "ate_se3_rmse_m": float(np.sqrt(np.mean(np.sum((fitted - gt) ** 2, axis=1)))),
        "initial_pose_position_rmse_m": float(np.sqrt(np.mean(error**2))),
        "final_position_error_m": float(error[-1]),
        "initial_pose_horizontal_rmse_m": float(
            np.sqrt(np.mean(np.sum((aligned[:, :2] - gt[:, :2]) ** 2, axis=1)))
        ),
        "final_horizontal_error_m": float(np.linalg.norm(aligned[-1, :2] - gt[-1, :2])),
        "final_vertical_error_m": float(aligned[-1, 2] - gt[-1, 2]),
        "final_drift_percent": float(error[-1] / length * 100) if length > 0 else None,
        "heading_rmse_deg": float(np.sqrt(np.mean(heading**2))),
        "final_heading_error_deg": float(heading[-1]),
        "rpe": {},
    }
    local = t - t[0]
    for delta in (1, 10):
        starts = np.arange(0, local[-1] - delta, 1.0)
        ends = starts + delta

        def relative(
            pos: np.ndarray, rot: Rotation, q0: np.ndarray, q1: np.ndarray
        ) -> tuple[np.ndarray, Rotation]:
            def interp(q: np.ndarray) -> np.ndarray:
                return np.column_stack([np.interp(q, local, c) for c in pos.T])

            r0, r1 = Slerp(local, rot)(q0), Slerp(local, rot)(q1)
            return r0.inv().apply(interp(q1) - interp(q0)), r0.inv() * r1

        if not len(starts):
            report["rpe"][str(delta)] = None
            continue
        dp, dr = relative(p, r, starts, ends)
        gp, gt_r = relative(gt, gr, starts, ends)
        report["rpe"][str(delta)] = {
            "segments": len(starts),
            "translation_rmse_m": float(np.sqrt(np.mean(np.sum((dp - gp) ** 2, axis=1)))),
            "rotation_rmse_deg": float(
                np.rad2deg(np.sqrt(np.mean((gt_r.inv() * dr).magnitude() ** 2)))
            ),
        }
    return report, aligned


def evaluate_positions(
    t,
    position,
    rotation,
    gt_time,
    gt_position,
    forward_imu,
    initial_alignment_s=2.0,
    course_min_speed=3.0,
    initial_yaw_rad: float | None = None,
):
    """RTK position proxies, never full pose RPE or independent attitude errors.

    Unknown antenna/sensor lever arm remains a reference limitation. Yaw-only
    fits preserve gravity/height; a separate SE3 fit exposes alignment sensitivity.
    All fits have unit scale. Initial-segment yaw uses reference only in scoring.
    An optional fixed scoring yaw permits identical gauges across offline methods;
    None preserves the historical per-method initial-segment alignment.
    """
    use = (t >= gt_time[0] + 0.5) & (t <= gt_time[-1] - 0.5)
    q = t[use]
    p = position[use]
    rot = rotation[use]
    if len(q) < 2 or q[-1] - q[0] < initial_alignment_s:
        raise ValueError("Insufficient position reference coverage")
    gt = np.column_stack([np.interp(q, gt_time, x) for x in gt_position.T])

    def yaw_fit(x, y, center):
        if center:
            x = x - x.mean(axis=0)
            y = y - y.mean(axis=0)
        dot = np.sum(x[:, :2] * y[:, :2])
        cross = np.sum(x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0])
        return Rotation.from_rotvec([0, 0, np.arctan2(cross, dot)])

    yaw = yaw_fit(p, gt, True)
    aligned = yaw.apply(p - p.mean(axis=0)) + gt.mean(axis=0)
    prefix = q <= q[0] + initial_alignment_s
    if initial_yaw_rad is not None and not np.isfinite(initial_yaw_rad):
        raise ValueError("Finite scoring yaw required")
    initial_yaw = (
        yaw_fit((p - p[0])[prefix], (gt - gt[0])[prefix], False)
        if initial_yaw_rad is None
        else Rotation.from_rotvec([0, 0, initial_yaw_rad])
    )
    initial = initial_yaw.apply(p - p[0]) + gt[0]
    x = p - p.mean(axis=0)
    y = gt - gt.mean(axis=0)
    u, _, vt = np.linalg.svd(x.T @ y)
    rigid = vt.T @ np.diag([1, 1, np.linalg.det(vt.T @ u.T)]) @ u.T
    fitted = x @ rigid.T + gt.mean(axis=0)
    distance = float(np.linalg.norm(np.diff(gt, axis=0), axis=1).sum())
    err = initial - gt
    metrics = {
        "samples": len(q),
        "duration_s": float(q[-1] - q[0]),
        "reference_distance_m": distance,
        "ate_yaw_translation_rmse_m": float(np.sqrt(np.mean(np.sum((aligned - gt) ** 2, axis=1)))),
        "ate_se3_rmse_m": float(np.sqrt(np.mean(np.sum((fitted - gt) ** 2, axis=1)))),
        "initial_segment_position_rmse_m": float(np.sqrt(np.mean(np.sum(err**2, axis=1)))),
        "endpoint_error_m": float(np.linalg.norm(err[-1])),
        "endpoint_horizontal_error_m": float(np.linalg.norm(err[-1, :2])),
        "endpoint_vertical_error_m": float(err[-1, 2]),
        "endpoint_drift_percent": float(np.linalg.norm(err[-1]) / distance * 100),
        "position_increment_rmse_m": {},
        "rotation_rpe": None,
    }
    for delta in [1, 10]:
        starts = np.arange(q[0], q[-1] - delta, 1.0)
        if not len(starts):
            metrics["position_increment_rmse_m"][str(delta)] = None
            continue

        def diff(points, starts=starts, delta=delta):
            return np.column_stack(
                [np.interp(starts + delta, q, c) - np.interp(starts, q, c) for c in points.T]
            )

        de = diff(initial) - diff(gt)
        metrics["position_increment_rmse_m"][str(delta)] = float(
            np.sqrt(np.mean(np.sum(de**2, axis=1)))
        )
    course_delta = np.column_stack(
        [np.interp(q + 0.5, gt_time, c) - np.interp(q - 0.5, gt_time, c) for c in gt_position.T]
    )
    moving = np.linalg.norm(course_delta[:, :2], axis=1) > course_min_speed
    direction = (initial_yaw * rot).apply(forward_imu)
    course = np.arctan2(course_delta[:, 1], course_delta[:, 0])
    heading = np.arctan2(direction[:, 1], direction[:, 0])
    error = np.rad2deg(np.arctan2(np.sin(heading - course), np.cos(heading - course)))
    metrics["travel_course_proxy_rmse_deg"] = (
        float(np.sqrt(np.mean(error[moving] ** 2))) if moving.any() else None
    )
    metrics["course_proxy_samples"] = int(moving.sum())
    return metrics, {
        "time": q,
        "reference": gt,
        "initial_aligned": initial,
        "yaw_aligned": aligned,
        "course_error_deg": error,
        "course_valid": moving,
    }


def horizontal_metrics(aligned: dict) -> dict:
    """XY diagnostics under the existing scoring gauges, without scale or height.

    Initial-gauge RMS/increments require a moving initial segment; the returned
    reference displacement exposes stationary, unobservable yaw gauges.
    """
    t = aligned["time"]
    p, ref = aligned["initial_aligned"][:, :2], aligned["reference"][:, :2]
    error = p - ref
    yaw_error = aligned["yaw_aligned"][:, :2] - ref
    prefix = t <= t[0] + 2.0
    out = {
        "horizontal_rmse_m": float(np.sqrt(np.mean(np.sum(error**2, axis=1)))),
        "horizontal_yaw_ate_m": float(np.sqrt(np.mean(np.sum(yaw_error**2, axis=1)))),
        "horizontal_endpoint_m": float(np.linalg.norm(error[-1])),
        "initial_2s_reference_displacement_m": float(np.linalg.norm(ref[prefix][-1] - ref[0])),
        "horizontal_increment_rmse_m": {},
    }
    for delta in [1, 10]:
        starts = np.arange(t[0], t[-1] - delta, 1.0)
        if not len(starts):
            out["horizontal_increment_rmse_m"][str(delta)] = None
            continue
        de = np.column_stack(
            [np.interp(starts + delta, t, col) - np.interp(starts, t, col) for col in error.T]
        )
        out["horizontal_increment_rmse_m"][str(delta)] = float(
            np.sqrt(np.mean(np.sum(de**2, axis=1)))
        )
    return out
