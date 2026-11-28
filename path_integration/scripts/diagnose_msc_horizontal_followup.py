"""Straight/turn attribution on Urban and corrected-attitude Doppler replay on Loop."""

import argparse
import json
import subprocess
import time
from pathlib import Path

import matplotlib
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from dsp_project.audit import sha256
from dsp_project.cli import environment_report
from dsp_project.doppler_hypotheses import select_temporal_hypotheses
from dsp_project.evaluation import evaluate_positions, horizontal_metrics
from dsp_project.gyro_calibration import integrate_gyro
from dsp_project.inertial_velocity import acceleration_integrals
from dsp_project.mscrad4r import geodetic_enu, load_export, load_raw_imu
from dsp_project.offline_velocity import integrate_linear, smooth_velocity, timestamp_weights
from dsp_project.stop_validation import correct_after_stop

ROOT = Path("results")
RAW = Path("data/raw/mscrad4r")
FAILURE = (258, 268)
CLEAN = [(132, 142), (300, 310)]


def result(tag, kind, number="01"):
    return ROOT / f"20261117-msc-{kind}-{tag}-{number}"


def read(path):
    return json.loads(path.read_text())


def interp(t, values, query):
    return np.column_stack([np.interp(query, t, v) for v in values.T])


def course(v):
    return np.arctan2(v[:, 1], v[:, 0])


def difference(a, b):
    delta = a - b
    return np.rad2deg(np.arctan2(np.sin(delta), np.cos(delta)))


def reference(tag):
    path = RAW / f"{tag.upper()}_A0/4_NAVIGATION/RTK_GPS.txt"
    time, fix = load_export(path, 6)
    return time, geodetic_enu(fix), path


def scoring_yaw(tag):
    return read(result(tag, "offline") / "report.json")["fixed_scoring_yaw_rad"]


def urban():
    path = result("urban", "bias-transfer") / "loop_full.npz"
    calibration = result("urban", "stop", "03") / "report.json"
    ir = np.asarray(read(calibration)["calibration"]["T_imu_radar"])
    gt, ref, ref_path = reference("urban")
    with np.load(path) as z:
        t = z["time"]
        attitude = Rotation.from_quat(z["quaternion_xyzw"])
        yaw = Rotation.from_rotvec([0, 0, scoring_yaw("urban")])
        p = yaw.apply(z["position"])
    centers = np.arange(1, t[-1] - t[0] - 1, 1.0)
    q = t[0] + centers
    ref_before = interp(gt, ref, q) - interp(gt, ref, q - 1)
    ref_after = interp(gt, ref, q + 1) - interp(gt, ref, q)
    turn_rate = difference(course(ref_after), course(ref_before))
    ref_d = interp(gt, ref, q + 0.5) - interp(gt, ref, q - 0.5)
    est_d = interp(t, p, q + 0.5) - interp(t, p, q - 0.5)
    forward = (yaw * Slerp(t - t[0], attitude)(centers)).apply(ir[:3, 2])
    estimated_course_error = difference(course(est_d), course(ref_d))
    forward_course_error = difference(course(forward), course(ref_d))
    radar_direction_relative_to_forward = difference(course(est_d), course(forward))
    moving = np.linalg.norm(ref_d[:, :2], axis=1) > 3
    straight = np.abs(turn_rate) <= 2
    groups = {
        "early_straight": moving & straight & (centers < (t[-1] - t[0]) / 2),
        "late_straight": moving & straight & (centers >= (t[-1] - t[0]) / 2),
        "left_turn": moving & (turn_rate >= 5),
        "right_turn": moving & (turn_rate <= -5),
    }
    out = {}
    for key, mask in groups.items():
        summary = {"count": int(mask.sum())}
        if mask.any():
            summary["mean_time_s"] = float(centers[mask].mean())
            summary["median_reference_speed_m_s"] = float(
                np.median(np.linalg.norm(ref_d[mask, :2], axis=1))
            )
            summary["median_reference_turn_rate_deg_s"] = float(np.median(turn_rate[mask]))
            for name, values in {
                "velocity_course_minus_rtk": estimated_course_error,
                "radar_forward_axis_minus_rtk": forward_course_error,
                "velocity_course_minus_forward_axis": radar_direction_relative_to_forward,
            }.items():
                summary[f"{name}_median_deg"] = float(np.median(values[mask]))
                summary[f"{name}_rms_deg"] = float(np.sqrt(np.mean(values[mask] ** 2)))
        out[key] = summary
    bridge = result("urban", "bridge") / "observations.npz"
    with np.load(bridge) as z:
        unit_confidence = bool(np.all(z["confidence"] == 1))
    # Include timestamp and alignment provenance, but use no reference-derived correction.
    return {
        "groups": out,
        "unit_confidence": unit_confidence,
        "axis": "Supplied radar forward projected through radar-to-IMU and saved attitude",
        "input_sha256": {
            str(p): sha256(p)
            for p in (
                path,
                calibration,
                ref_path,
                bridge,
                result("urban", "offline") / "report.json",
            )
        },
    }


def loop(smoke, output):
    paths = set()

    def source(folder, name):
        path = folder / name
        paths.add(path)
        return path

    hypotheses = result("loop", "hypothesis")
    stops = result("loop", "stop", "03")
    bridge = result("loop", "bridge")
    meta = read(source(stops, "report.json"))
    cfg = read(source(hypotheses, "report.json"))["protocol"]
    with np.load(source(hypotheses, "candidates.npz")) as z:
        knots, native, valid, target = (z[k] for k in ("time", "native", "valid", "target"))
        balanced, cost, condition = (z[k] for k in ("balanced", "cost", "condition"))
    with np.load(source(hypotheses, "spatial_support.npz")) as z:
        spatial = z["choice"]
    with np.load(source(bridge, "observations.npz")) as z:
        confidence = z["confidence"]
        np.testing.assert_array_equal(knots, z["time"])
    with np.load(source(result("loop", "recovery"), "scan_velocities.npz")) as z:
        rt = z["radar_time"]
    with np.load(source(stops, "control.npz")) as z:
        t, q0 = z["time"], Rotation.from_quat(z["quaternion_xyzw"][0])
    with np.load(source(stops, "full_bias_tilt.npz")) as z:
        expected, expected_p = z["radar_world_raw"], z["position"]
    ti, accel, gyro = load_raw_imu(source(RAW / "LOOP_A0/4_NAVIGATION", "IMU.txt"))
    if np.diff(ti).max() > meta["protocol"]["detection"]["maximum_imu_gap_s"]:
        raise ValueError("IMU gap exceeds calibrated replay support")
    start = np.searchsorted(ti, t[0])
    base = integrate_gyro(ti, gyro, np.zeros(3))
    base = (q0 * base[start].inv()) * base
    q, _, evidence = correct_after_stop(
        ti, gyro, base, meta["estimate"], "full_bias_tilt", meta["protocol"]
    )
    qr = Slerp(ti - ti[0], q)(knots - ti[0]).as_quat()
    early = knots < evidence["activation_time"]
    qr[early] = Slerp(ti - ti[0], base)(knots[early] - ti[0]).as_quat()
    qr = Rotation.from_quat(qr)
    ir = np.asarray(meta["calibration"]["T_imu_radar"])
    omega = interp(ti, gyro, knots) - (~early)[:, None] * evidence["bias_rad_s"]
    lever = np.cross(omega, ir[:3, 3])
    velocity = np.full_like(native, np.nan)
    for i in range(valid.shape[1]):
        ok = valid[:, i]
        velocity[ok, i] = qr[ok].apply(native[ok, i] @ ir[:3, :3].T - lever[ok])
    idx = np.arange(len(knots))
    np.testing.assert_allclose(velocity[idx, spatial], expected, atol=1e-11, rtol=0)
    smoothing = read(source(bridge, "report.json"))["protocol"]["smoothing"]
    nominal_weights = timestamp_weights(rt)[np.searchsorted(rt, knots)]
    profile = 0.3 + 0.7 * (1 - (confidence[:-1] + confidence[1:]) / 2)
    unary = (
        -2 * np.log(np.maximum(balanced, 0.01))
        + cfg["cost_weight"] * cost
        + cfg["geometry_weight"] * np.log(np.maximum(condition, 1))
    )
    unary[~target, 0] = 0
    a = q.apply(accel) - [0, 0, meta["protocol"]["gravity_m_s2"]]
    dv, _ = acceleration_integrals(ti, a, knots)
    # Same previously defined transition, now using corrected attitude and lever arm.
    temporal, _ = select_temporal_hypotheses(knots, velocity, valid, unary, dv, cfg)
    choices = {
        "spatial_control": spatial,
        "minimum_cost": np.argmin(np.where(valid, cost, np.inf), axis=1),
        "corrected_imu_transition": temporal,
    }
    paths.add(result("loop", "offline") / "report.json")
    yaw = scoring_yaw("loop")
    yaw_rotation = Rotation.from_rotvec([0, 0, yaw])

    def smooth(choice, fidelity=confidence, tau_profile=profile):
        v, _ = smooth_velocity(
            knots,
            velocity[idx, choice],
            nominal_weights * fidelity,
            tau_s=0.3,
            order=1,
            loss="huber",
            derivative_scale=(tau_profile / 0.3) ** 2,
            **smoothing,
        )
        return v

    streams = {name: smooth(choice) for name, choice in choices.items()}
    replay = integrate_linear(knots, streams["spatial_control"], t)
    np.testing.assert_allclose(replay, expected_p, atol=1e-10, rtol=0)
    moderate = np.full(len(knots) - 1, 0.3)
    relaxed = np.maximum(confidence, 0.25)
    for name, fidelity, strength in [
        ("fixed_moderate", confidence, moderate),
        ("confidence_floor_only", relaxed, profile),
        ("fixed_moderate_with_floor", relaxed, moderate),
    ]:
        choices[name] = spatial
        streams[name] = smooth(spatial, fidelity, strength)
    choices["raw_spatial_diagnostic"] = spatial
    streams["raw_spatial_diagnostic"] = expected
    if smoke:
        return {"spatial_control_reproduced": True, "candidate_count": int(valid.sum())}
    gt, ref, ref_path = reference("loop")
    paths.add(ref_path)
    world_enu_xy = yaw_rotation.apply(velocity.reshape(-1, 3)).reshape(velocity.shape)[:, :, :2]
    proxy = np.full((len(knots), 2), np.nan)
    ref_supported = (knots - 0.5 >= gt[0]) & (knots + 0.5 <= gt[-1])
    k = knots[ref_supported]
    proxy[ref_supported] = (interp(gt, ref, k + 0.5) - interp(gt, ref, k - 0.5))[:, :2]
    errors = np.linalg.norm(world_enu_xy - proxy[:, None, :], axis=2)
    # RTK candidate availability is an oracle diagnostic and cannot select a deployed method.
    oracle = spatial.copy()
    relative = knots - t[0]
    region = (relative >= FAILURE[0]) & (relative < FAILURE[1])
    oracle[region] = np.argmin(np.where(valid[region], errors[region], np.inf), axis=1)
    streams["rtk_oracle_failure_only"] = smooth(oracle)
    choices["rtk_oracle_failure_only"] = oracle

    def window(bounds):
        begin, end = bounds
        mask = (relative >= begin) & (relative < end) & ref_supported
        available = np.where(valid[mask], errors[mask], np.inf).min(axis=1)
        est = velocity[idx, spatial]
        # Check 0.5 s velocity changes at the spatial control, with an IMU-origin
        # world projection. A change measurement cannot see constant offsets.
        qk = knots[mask]
        prior = qk - 0.5
        difference_radar = interp(knots, est, qk) - interp(knots, est, prior)
        difference_imu = interp(knots, dv, qk) - interp(knots, dv, prior)
        return {
            "window_s": list(bounds),
            "frames": int(mask.sum()),
            "multiple_modes": int((valid[mask].sum(axis=1) > 1).sum()),
            "confidence_p10_p50_p90": np.percentile(confidence[mask], [10, 50, 90]).tolist(),
            "fraction_at_confidence_floor": float(np.mean(confidence[mask] <= 0.05 + 1e-12)),
            "median_selected_xy_velocity_error_m_s": float(
                np.median(errors[idx[mask], spatial[mask]])
            ),
            "median_best_available_xy_velocity_error_m_s": float(np.median(available)),
            "best_available_within_1m_s_fraction": float(np.mean(available <= 1.0)),
            "median_0p5s_delta_v_disagreement_m_s": float(
                np.median(np.linalg.norm((difference_radar - difference_imu)[:, :2], axis=1))
            ),
        }

    cases = {}
    for name, stream in streams.items():
        position = integrate_linear(knots, stream, t)
        _, aligned = evaluate_positions(
            t, position, q[np.searchsorted(ti, t)], gt, ref, ir[:3, 2], initial_yaw_rad=yaw
        )
        error = aligned["initial_aligned"] - aligned["reference"]
        endpoints = interp(aligned["time"] - t[0], error, FAILURE)
        cases[name] = horizontal_metrics(aligned) | {
            "height_rms_m": float(np.sqrt(np.mean(error[:, 2] ** 2))),
            "failure_10s_displacement_error_m": float(
                np.linalg.norm((endpoints[1] - endpoints[0])[:2])
            ),
            "changed_frames": int(np.count_nonzero(choices[name] != spatial)),
            "changed_failure_frames": int(np.count_nonzero((choices[name] != spatial) & region)),
        }
    moderate_p = integrate_linear(knots, streams["fixed_moderate"], t)
    np.savez_compressed(
        output / "loop_fixed_moderate.npz",
        time=t,
        position=moderate_p,
        quaternion_xyzw=q[np.searchsorted(ti, t)].as_quat(),
        radar_time=knots,
        velocity=streams["fixed_moderate"],
        choice=spatial,
    )
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    display = ref_supported & (relative >= 250) & (relative <= 276)
    ax.plot(relative[display], np.linalg.norm(proxy[display], axis=1), label="RTK 1 s chord")
    for name, label in [
        ("spatial_control", "Adaptive smoothing"),
        ("fixed_moderate", "Fixed moderate smoothing"),
        ("raw_spatial_diagnostic", "Selected raw Doppler"),
    ]:
        ax.plot(relative[display], np.linalg.norm(streams[name][display, :2], axis=1), label=label)
    ax.axvspan(*FAILURE, alpha=0.1, color="gray")
    ax.set(xlabel="Time since startup (s)", ylabel="Horizontal speed (m/s)")
    ax.legend()
    fig.savefig(output / "loop_speed.png", dpi=150)
    plt.close(fig)
    return {
        "confidence_floor_probe": 0.25,
        "fixed_moderate_tau_s": 0.3,
        "cases": cases,
        "windows": [window(b) for b in [FAILURE, *CLEAN]],
        "input_sha256": {str(p): sha256(p) for p in sorted(paths)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="Replay without Loop scoring")
    args = parser.parse_args()
    tick = time.perf_counter()
    environment = environment_report(RAW / "LOOP_A0")
    if environment["storage"]["free_bytes"] < environment["storage"]["minimum_free_bytes"]:
        raise ValueError("Disk reserve")
    args.output.mkdir(parents=True, exist_ok=False)
    data = {
        "environment": environment,
        "urban": urban(),
        "loop": loop(args.smoke, args.output),
        "smoke": args.smoke,
        "revision": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        or None,
        "working_tree_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"])),
        "source_sha256": sha256(Path(__file__)),
        "runtime_s": time.perf_counter() - tick,
    }
    (args.output / "report.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    (args.output / Path(__file__).name).write_text(Path(__file__).read_text())


if __name__ == "__main__":
    main()
