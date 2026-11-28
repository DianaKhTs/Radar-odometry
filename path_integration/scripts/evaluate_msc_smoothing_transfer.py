"""Matched raw, moderate, and adaptive smoothing on frozen MSC phase outputs."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from dsp_project.audit import sha256
from dsp_project.evaluation import evaluate_positions, horizontal_metrics
from dsp_project.gyro_calibration import integrate_gyro
from dsp_project.mscrad4r import geodetic_enu, load_export, load_raw_imu
from dsp_project.offline_velocity import integrate_linear, smooth_velocity, timestamp_weights


def load(path):
    return json.loads(path.read_text())


def interp(t, x, query):
    return np.column_stack([np.interp(query, t, component) for component in x.T])


def angle(v):
    return np.arctan2(v[:, 1], v[:, 0])


def wrap(a):
    return np.rad2deg(np.arctan2(np.sin(a), np.cos(a)))


def right_turn_metrics(time, ref, estimate, cfg):
    q = np.arange(time[0] + 1, time[-1] - 1, 1.0)
    center = interp(time, ref, q)
    before = center - interp(time, ref, q - 1)
    after = interp(time, ref, q + 1) - center
    turn = wrap(angle(after) - angle(before))
    right = (turn <= -cfg["right_turn_min_deg_per_s"]) & (
        np.minimum(np.linalg.norm(before, axis=1), np.linalg.norm(after, axis=1))
        > cfg["moving_speed_min_m_s"]
    )
    if not right.any():
        return {"samples": 0}
    q = q[right]
    ref_d = interp(time, ref, q + 0.5) - interp(time, ref, q - 0.5)
    est_d = interp(time, estimate, q + 0.5) - interp(time, estimate, q - 0.5)
    return {
        "samples": len(q),
        "xy_displacement_rms_m": float(np.sqrt(np.mean(np.sum((est_d - ref_d) ** 2, axis=1)))),
        "course_rms_deg": float(np.sqrt(np.mean(wrap(angle(est_d) - angle(ref_d)) ** 2))),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sequence", type=Path)
    ap.add_argument(
        "--stages",
        type=Path,
        required=True,
        help="Contains recovery/offline/bridge/hypotheses/stops",
    )
    ap.add_argument("--config", type=Path, default=Path("configs/msc_loop_b0_validation.json"))
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    cfg = load(args.config)
    if args.sequence.name != cfg["sequence"]:
        raise ValueError("Sequence differs from frozen protocol")
    args.output.mkdir(parents=True, exist_ok=False)
    data = args.stages
    inputs = {Path(__file__), args.config}

    def file(name):
        p = data / name
        inputs.add(p)
        return p

    staged = load(file("stops/report.json"))
    ir = np.asarray(staged["calibration"]["T_imu_radar"])
    with np.load(file("stops/control.npz")) as z:
        clock, knots, base_q, raw, smooth = (
            z[k] for k in ("time", "radar_time", "quaternion_xyzw", "radar_world_raw", "velocity")
        )
    with np.load(file("stops/full_bias_tilt.npz")) as z:
        np.testing.assert_array_equal(clock, z["time"])
        stop_q, stop_raw = z["quaternion_xyzw"], z["radar_world_raw"]
    variant = {"zero_offset": (base_q, raw), "first_stop": (stop_q, stop_raw)}
    prior_path = Path(cfg["precalibration_source"])
    inputs.add(prior_path)
    prior = load(prior_path)
    estimate = prior["estimate"]
    eligibility = bool(
        estimate["end"] < clock[0]
        and np.allclose(ir, prior["calibration"]["T_imu_radar"], atol=1e-8, rtol=0)
    )
    if eligibility:
        with np.load(file("hypotheses/candidates.npz")) as z:
            np.testing.assert_array_equal(knots, z["time"])
            native = z["native"]
        with np.load(file("hypotheses/spatial_support.npz")) as z:
            native = native[np.arange(len(knots)), z["choice"]]
        imu_path = args.sequence / "4_NAVIGATION/IMU.txt"
        inputs.add(imu_path)
        ti, _, gyro = load_raw_imu(imu_path)
        idx = np.searchsorted(ti, clock)
        np.testing.assert_array_equal(ti[idx], clock)
        bias = np.asarray(estimate["full_bias_rad_s"])
        initial = Rotation.from_quat(base_q[0])
        base = integrate_gyro(ti, gyro, np.zeros(3))
        base = (initial * base[idx[0]].inv()) * base
        corrected = initial * integrate_gyro(ti[idx[0] :], gyro[idx[0] :], bias)
        q = Rotation.concatenate([base[: idx[0]], corrected])
        projected = Slerp(ti - ti[0], q)(knots - ti[0])
        omega = interp(ti, gyro, knots) - (knots >= clock[0])[:, None] * bias
        velocity = projected.apply(native @ ir[:3, :3].T - np.cross(omega, ir[:3, 3]))
        variant["precalibrated"] = (q[idx].as_quat(), velocity)
    with np.load(file("bridge/observations.npz")) as z:
        np.testing.assert_array_equal(knots, z["time"])
        confidence = z["confidence"]
    with np.load(file("recovery/scan_velocities.npz")) as z:
        rt = z["radar_time"]
    weights = timestamp_weights(rt)[np.searchsorted(rt, knots)] * confidence
    tau = cfg["fixed_tau_s"]
    profile = tau + cfg["adaptive_extra_tau_s"] * (1 - (confidence[:-1] + confidence[1:]) / 2)
    options = load(file("bridge/report.json"))["protocol"]["smoothing"]
    trajectories = {}
    for label, (q, velocity) in variant.items():
        for name in cfg["smoothing_cases"]:
            v = velocity
            if name != "raw":
                scale = (profile / tau) ** 2 if name == "adaptive" else None
                v, _ = smooth_velocity(
                    knots,
                    v,
                    weights,
                    tau_s=tau,
                    order=1,
                    loss="huber",
                    derivative_scale=scale,
                    **options,
                )
            if label == "zero_offset" and name == "adaptive":
                np.testing.assert_allclose(v, smooth, atol=1e-11, rtol=0)
            p = integrate_linear(knots, v, clock)
            trajectories[f"{label}_{name}"] = (p, q)
            np.savez_compressed(
                args.output / f"{label}_{name}.npz",
                time=clock,
                position=p,
                quaternion_xyzw=q,
                radar_time=knots,
                velocity=v,
            )
    if staged["estimate"] is None:
        for method in cfg["smoothing_cases"]:
            np.testing.assert_array_equal(
                trajectories[f"zero_offset_{method}"][0], trajectories[f"first_stop_{method}"][0]
            )
    ref_path = args.sequence / "4_NAVIGATION/RTK_GPS.txt"
    inputs.add(ref_path)
    gt, fix = load_export(ref_path, 6)
    ref = geodetic_enu(fix)
    yaw = load(file("offline/report.json"))["fixed_scoring_yaw_rad"]
    cases = {}
    for label, (p, q) in trajectories.items():
        base_metrics, aligned = evaluate_positions(
            clock,
            p,
            Rotation.from_quat(q),
            gt,
            ref,
            ir[:3, 2],
            initial_yaw_rad=yaw,
        )
        met = horizontal_metrics(aligned)
        xy = aligned["reference"][:, :2]
        est = aligned["initial_aligned"][:, :2]
        distance = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
        error = aligned["initial_aligned"] - aligned["reference"]
        cases[label] = met | {
            "reference_xy_distance_m": float(distance),
            "duration_s": base_metrics["duration_s"],
            "xy_rms_over_distance_pct": float(100 * met["horizontal_rmse_m"] / distance),
            "xy_endpoint_over_distance_pct": float(100 * met["horizontal_endpoint_m"] / distance),
            "right_turn": right_turn_metrics(aligned["time"], xy, est, cfg),
            "height_rms_m": float(np.sqrt(np.mean(error[:, 2] ** 2))),
        }
    report = {
        "protocol": cfg,
        "first_stop_estimate": staged["estimate"],
        "precalibration_guard_pass": eligibility,
        "scoring_yaw_rad": yaw,
        "scored_imu_samples_before_rtk_margin": len(clock),
        "radar_knots": len(knots),
        "downweighted_knots": int(np.count_nonzero(confidence < 1)),
        "cases": cases,
        "sha256": {str(p): sha256(p) for p in sorted(inputs)},
        "revision": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        or None,
        "working_tree_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"])),
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
