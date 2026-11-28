"""Matched MSC fixed-lag replay of accelerometer dependencies and quadratic reseeding."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from evaluate_msc_fixed_lag import B0, ROOT, load_scene, read, run_policy
from scipy.spatial.transform import Rotation

from dsp_project.audit import sha256
from dsp_project.cli import environment_report
from dsp_project.evaluation import evaluate_positions, horizontal_metrics
from dsp_project.mscrad4r import geodetic_enu, load_export, load_raw_imu
from dsp_project.offline_velocity import integrate_linear
from dsp_project.stop_validation import first_stop_estimate, stop_windows

BOUNDARY = Path("configs/msc_fixed_lag_boundary.json")
ARCHIVE = ROOT / "20261118-msc-fixed-lag-selected-01"
SEQUENCES = {"urban": "URBAN_A0", "loop": "LOOP_A0", "b0": "LOOP_B0"}


def evaluate_stop(tag, start):
    recovery = B0 / "recovery" if tag == "b0" else ROOT / f"20261117-msc-recovery-{tag}-01"
    original = (
        B0 / "stops/report.json"
        if tag == "b0"
        else ROOT / f"20261117-msc-stop-{tag}-03/report.json"
    )
    stop = read(original)
    ir = np.asarray(stop["calibration"]["T_imu_radar"])
    imu = Path("data/raw/mscrad4r") / SEQUENCES[tag] / "4_NAVIGATION/IMU.txt"
    ti, accel, gyro = load_raw_imu(imu)
    with np.load(recovery / "scan_velocities.npz") as scans:
        rt = scans["radar_time"]
        use = scans["cascade_accepted"] & (rt >= ti[0]) & (rt <= ti[-1])
        rt, velocity = rt[use], scans["cascade_velocity"][use]
    omega = np.column_stack([np.interp(rt, ti, component) for component in gyro.T])
    body = velocity @ ir[:3, :3].T - np.cross(omega, ir[:3, 3])
    cfg = stop["protocol"]
    control = stop_windows(ti, accel, gyro, rt, body, start, cfg["detection"])
    assert control == stop["detector_windows"], "Archived detector did not reproduce"
    assert first_stop_estimate(ti, accel, gyro, control, cfg) == stop["estimate"]
    candidate = stop_windows(ti, None, gyro, rt, body, start, cfg["detection"])
    estimate = first_stop_estimate(ti, None, gyro, candidate, cfg)
    return {
        "estimate": estimate,
        "control_estimate": stop["estimate"],
        "total_windows": len(control),
        "passing_windows": sum(x["candidate"] for x in control),
        "changed_windows_s_after_start": [
            x["end"] - start
            for x, y in zip(control, candidate, strict=True)
            if x["candidate"] != y["candidate"]
        ],
    }


def forward_yaw(attitude, forward):
    ray = attitude.apply(forward)
    return float(np.arctan2(ray[1], ray[0]))


def replay(data, policy, cadence, until):
    emitted, trace = [], []
    info = run_policy(data, policy, cadence, emitted.append, until=until, timing_trace=trace)
    indices, release, velocity, positions = (np.asarray(x) for x in zip(*emitted, strict=True))
    np.testing.assert_array_equal(indices, np.arange(len(velocity)))
    time = data["time"][indices]
    elapsed = data["query"] - data["query"][0]
    count = int(np.searchsorted(elapsed, time[-1], side="right"))
    q = data["query"][:count]
    path = integrate_linear(time, velocity, elapsed[:count])
    np.testing.assert_allclose(integrate_linear(time, velocity, time), positions, atol=1e-9, rtol=0)
    normal = np.array([t[1:] for t in trace if not t[0]])
    tick_cost, fits, seed_cost = normal.T
    info["normal_ticks"] = len(normal)
    info["maximum_normal_tick_fits"] = int(max(fits))
    for label, values in [
        ("tick_ms", tick_cost),
        ("tick_with_reseed_ms", tick_cost[fits > 0]),
        ("reseed_smoothing_ms", seed_cost[fits > 0]),
    ]:
        info[label] = (
            dict(
                zip(
                    ("p50", "p95", "p99", "max"),
                    1000 * np.percentile(values, [50, 95, 99, 100]),
                    strict=True,
                )
            )
            if len(values)
            else None
        )
    return info, {
        "time": q,
        "position": path,
        "quaternion_xyzw": data["attitude"][:count].as_quat(),
        "radar_time": time + q[0],
        "release_time": release + q[0],
        "velocity": velocity,
    }


def score(path, data, gt, reference):
    q = Rotation.from_quat(path["quaternion_xyzw"])
    summary, aligned = evaluate_positions(
        path["time"],
        path["position"],
        q,
        gt,
        reference,
        data["ir"][:, 2],
        initial_yaw_rad=data["scoring_yaw"],
    )
    height = aligned["initial_aligned"][:, 2] - aligned["reference"][:, 2]
    return {
        **horizontal_metrics(aligned),
        "vertical_rmse_m": float(np.sqrt(np.mean(height**2))),
        "vertical_endpoint_m": float(height[-1]),
        "rtk_course_proxy_rmse_deg": summary["travel_course_proxy_rmse_deg"],
        "scored_samples": summary["samples"],
        "scored_duration_s": summary["duration_s"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenes", nargs="+", choices=SEQUENCES, default=list(SEQUENCES))
    parser.add_argument("--smoke", action="store_true", help="Evaluate 45 s of arrival data")
    args = parser.parse_args()
    cfg = read(BOUNDARY)
    policy = next(p for p in cfg["policies"] if p["name"] == "seed8-lag3-final1")
    env = environment_report(Path("data/raw/mscrad4r"))
    if env["storage"]["free_bytes"] < env["storage"]["minimum_free_bytes"]:
        raise ValueError("Disk reserve")
    # Loop A0 supplies the same retrospective bias prior used by the archived replay.
    loop = load_scene("loop")
    loop_stop = evaluate_stop("loop", loop["query"][0])
    prior = loop_stop["estimate"]["full_bias_rad_s"]
    args.output.mkdir(parents=True, exist_ok=False)
    sources = [
        Path(__file__),
        BOUNDARY,
        Path("scripts/evaluate_msc_fixed_lag.py"),
        *(
            Path("src/dsp_project") / f"{m}.py"
            for m in (
                "doppler_hypotheses",
                "evaluation",
                "fixed_lag",
                "gyro_calibration",
                "mscrad4r",
                "offline_velocity",
                "stationarity",
                "stop_validation",
                "velocity",
                "velocity_bridge",
            )
        ),
    ]
    report = {
        "environment": env,
        "revision": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        or None,
        "working_tree_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"])),
        "source_sha256": {str(path): sha256(path) for path in sources},
        "policy": policy,
        "smoke": args.smoke,
        "scenes": {},
    }
    for tag in args.scenes:
        baseline = loop if tag == "loop" else load_scene(tag)
        stop = loop_stop if tag == "loop" else evaluate_stop(tag, baseline["query"][0])
        inputs = {"stop_estimate": stop["estimate"], "prior_bias": prior}
        gyro_stop = load_scene(tag, gyro_inputs=inputs)
        identical_projection = all(
            np.array_equal(gyro_stop[key], baseline[key])
            for key in ("seed_world", "seed_r", "final_r", "final_arm")
        )
        ir = baseline["ir"]
        nominal_up = -ir[:, 1]
        nominal = Rotation.align_vectors([[0.0, 0.0, 1.0]], [nominal_up])[0]
        no_accel = load_scene(tag, gyro_inputs=inputs | {"initial": nominal})
        # Keep the control's initial radar-forward azimuth in scoring without refitting RTK.
        no_accel["scoring_yaw"] += forward_yaw(baseline["initial"], ir[:, 2]) - forward_yaw(
            nominal, ir[:, 2]
        )
        cases = {
            "control": (baseline, policy),
            "radar_level_start": (no_accel, policy),
            "quadratic_seed": (baseline, policy | {"seed_loss": "quadratic"}),
        }
        if not identical_projection:
            cases["gyro_only_stop"] = (gyro_stop, policy)
        rotation_offset = (baseline["initial"].inv() * nominal).magnitude()
        group = {
            "stop": stop,
            "gyro_only_stop_projection_bitwise_equal": identical_projection,
            "startup_tilt_difference_deg": float(
                np.rad2deg(np.arccos(np.clip(baseline["initial"].apply(nominal_up)[2], -1, 1)))
            ),
            "startup_rotation_difference_deg": float(np.rad2deg(rotation_offset)),
            "cases": {},
        }
        paths = {}
        saved = ARCHIVE / f"{tag}_{policy['name']}.npz"
        for name, (inputs, settings) in cases.items():
            info, path = replay(
                inputs, settings, cfg["update_period_s"], 45.0 if args.smoke else None
            )
            group["cases"][name] = info
            paths[name] = path
            np.savez_compressed(args.output / f"{tag}_{name}.npz", **path)
            print(
                f"{tag}: {name}, {info['fits']} reseeds, {info['replacements']} replacements",
                flush=True,
            )
        with np.load(saved) as archive:
            for key in ("time", "position", "velocity", "radar_time", "release_time"):
                actual = paths["control"][key]
                np.testing.assert_array_equal(actual, archive[key][: len(actual)])
        ref_file = baseline["reference_file"]
        gt, fixes = load_export(ref_file, 6)
        reference = geodetic_enu(fixes)
        group["input_sha256"] = {
            str(path): sha256(path) for path in {*baseline["source_paths"], saved, ref_file}
        }
        for name, (inputs, _) in cases.items():
            group["cases"][name]["metrics"] = score(paths[name], inputs, gt, reference)
        control = group["cases"]["control"]["metrics"]
        for info in group["cases"].values():
            metrics = info["metrics"]
            assert metrics["scored_samples"] == control["scored_samples"]
            endpoint = metrics["horizontal_endpoint_m"] / control["horizontal_endpoint_m"] - 1
            rms = metrics["horizontal_rmse_m"] / control["horizontal_rmse_m"] - 1
            info.update(
                endpoint_increase_fraction=endpoint,
                rms_increase_fraction=rms,
                passes=bool(
                    endpoint <= cfg["maximum_endpoint_increase_fraction"]
                    and rms <= cfg["maximum_rms_increase_fraction"]
                ),
            )
        report["scenes"][tag] = group
        report_file = args.output / "report.json"
        report_file.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
