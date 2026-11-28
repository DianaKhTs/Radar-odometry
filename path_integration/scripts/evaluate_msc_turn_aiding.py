"""Clock-shift sensitivity and bounded velocity corrections on saved MSC inputs."""

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from dsp_project.audit import sha256
from dsp_project.evaluation import evaluate_positions, horizontal_metrics
from dsp_project.gyro_calibration import integrate_gyro, supported_intervals
from dsp_project.inertial_velocity import acceleration_integrals
from dsp_project.mscrad4r import geodetic_enu, load_export, load_raw_imu
from dsp_project.offline_velocity import integrate_linear, smooth_velocity, timestamp_weights
from dsp_project.stop_validation import correct_after_stop

ROOT = Path("results")
B0 = ROOT / "20261118-msc-loop-b0-validation-01"
LOOP_STOP = ROOT / "20261117-msc-stop-loop-03/report.json"


def interp(t, values, query):
    return np.column_stack([np.interp(query, t, x) for x in values.T])


def limit_xy(update, maximum):
    norm = np.linalg.norm(update[:, :2], axis=1)
    return update * np.minimum(1, maximum / np.maximum(norm, 1e-12))[:, None]


def read(path):
    return json.loads(path.read_text())


def score_regimes(time, reference, estimate, cfg):
    starts = np.arange(time[0] + 0.5, time[-1] - 1, 1.0)
    valid = (starts - 1 >= time[0]) & (starts + 1 <= time[-1])
    starts = starts[valid]
    a = interp(time, reference, starts - 1)
    b = interp(time, reference, starts)
    c = interp(time, reference, starts + 1)
    prev, after = b - a, c - b
    turn = np.rad2deg(
        np.arctan2(
            prev[:, 0] * after[:, 1] - prev[:, 1] * after[:, 0], np.sum(prev * after, axis=1)
        )
    )
    moving = (
        np.minimum(np.linalg.norm(prev, axis=1), np.linalg.norm(after, axis=1))
        > cfg["minimum_speed_m_s"]
    )
    corners = turn >= cfg["turn_gate_deg_s"][0]
    rights = turn <= -cfg["turn_gate_deg_s"][0]
    p = interp(time, estimate, starts + 0.5) - interp(time, estimate, starts - 0.5)
    r = interp(time, reference, starts + 0.5) - interp(time, reference, starts - 0.5)
    delta = p - r
    tangent = r / np.maximum(np.linalg.norm(r, axis=1), 1e-12)[:, None]
    cross = tangent[:, 0] * delta[:, 1] - tangent[:, 1] * delta[:, 0]
    return {
        key: {
            "count": int(mask.sum()),
            "xy_rms_m": float(np.sqrt(np.mean(np.sum(delta[mask] ** 2, axis=1))))
            if mask.any()
            else None,
            "cross_rms_m": float(np.sqrt(np.mean(cross[mask] ** 2))) if mask.any() else None,
        }
        for key, mask in {
            "straight": moving & (abs(turn) <= 2),
            "left": moving & corners,
            "right": moving & rights,
            "all_turns": moving & (corners | rights),
        }.items()
    }


def evaluate(tag, cfg, output, smoke):
    paths = set()

    def source(p):
        paths.add(p)
        return p

    is_b0 = tag == "b0"

    def stage(name, filename):
        folders = {
            "hypothesis": "hypotheses",
            "bridge": "bridge",
            "recovery": "recovery",
            "offline": "offline",
        }
        p = B0 / folders[name] if is_b0 else ROOT / f"20261117-msc-{name}-{tag}-01"
        return source(p / filename)

    sequence = {"urban": "URBAN_A0", "loop": "LOOP_A0", "b0": "LOOP_B0"}[tag]
    nav = Path("data/raw/mscrad4r") / sequence / "4_NAVIGATION"
    stop_report = source(
        B0 / "stops/report.json" if is_b0 else ROOT / f"20261117-msc-stop-{tag}-03/report.json"
    )
    stop = read(stop_report)
    ir = np.array(stop["calibration"]["T_imu_radar"])
    with np.load(stage("recovery", "cascade.npz")) as z:
        tq, initial = z["time"], Rotation.from_quat(z["quaternion_xyzw"][0])
    with np.load(stage("recovery", "scan_velocities.npz")) as z:
        rt = z["radar_time"]
    with np.load(stage("hypothesis", "candidates.npz")) as z:
        knots, native = z["time"], z["native"]
    with np.load(stage("hypothesis", "spatial_support.npz")) as z:
        native = native[np.arange(len(knots)), z["choice"]]
    with np.load(stage("bridge", "observations.npz")) as z:
        np.testing.assert_array_equal(z["time"], knots)
        weights = timestamp_weights(rt)[np.searchsorted(rt, knots)] * z["confidence"]
    options = read(stage("bridge", "report.json"))["protocol"]["smoothing"]
    control_path = source(
        {
            "urban": ROOT / "20261117-msc-bias-transfer-urban-01/loop_full.npz",
            "loop": ROOT / "20261117-msc-horizontal-followup-03/loop_fixed_moderate.npz",
            "b0": B0 / "comparison/precalibrated_fixed_moderate.npz",
        }[tag]
    )
    with np.load(control_path) as z:
        tq, expected_p, expected_q = z["time"], z["position"], z["quaternion_xyzw"]
    ti, accel, gyro = load_raw_imu(source(nav / "IMU.txt"))
    if np.diff(ti).max() > cfg["maximum_imu_gap_s"]:
        raise ValueError("IMU gap exceeds the frozen support")
    i0 = np.searchsorted(ti, tq[0])
    base = integrate_gyro(ti, gyro, np.zeros(3))
    base = (initial * base[i0].inv()) * base
    if tag == "loop":
        q, _, evidence = correct_after_stop(
            ti, gyro, base, stop["estimate"], "full_bias_tilt", stop["protocol"]
        )
        activation = evidence["activation_time"]
        bias = np.asarray(evidence["bias_rad_s"])
        jump = True
    else:
        activation = tq[0]
        bias = np.array(read(source(LOOP_STOP))["estimate"]["full_bias_rad_s"])
        q = Rotation.concatenate([base[:i0], initial * integrate_gyro(ti[i0:], gyro[i0:], bias)])
        jump = False
    corrected = Slerp(ti - ti[0], q)
    uncorrected = Slerp(ti - ti[0], base)

    def attitude(t):
        quaternion = corrected(t - ti[0]).as_quat()
        early = t < activation
        quaternion[early] = uncorrected(t[early] - ti[0]).as_quat()
        return Rotation.from_quat(quaternion)

    def omega(t):
        return interp(ti, gyro, t) - (t >= activation)[:, None] * bias

    def project(t, observations):
        return attitude(t).apply(observations @ ir[:3, :3].T - np.cross(omega(t), ir[:3, 3]))

    def smooth(t, velocity, fidelity):
        return smooth_velocity(t, velocity, fidelity, tau_s=0.3, order=1, loss="huber", **options)[
            0
        ]

    raw = project(knots, native)
    baseline = smooth(knots, raw, weights)
    np.testing.assert_allclose(
        integrate_linear(knots, baseline, tq), expected_p, atol=1e-10, rtol=0
    )
    np.testing.assert_allclose(
        (attitude(tq).inv() * Rotation.from_quat(expected_q)).magnitude(), 0, atol=5e-11
    )
    offsets = cfg["clock_offsets_s"]
    margin = max(abs(lag) for lag in offsets)
    clock = tq[(tq >= knots[0] + 2 * margin) & (tq <= knots[-1] - 2 * margin)]
    # End samples may lack IMU support when shifted. Retain their original
    # attitude in the zero case only; for all nonzero cases use a common subset.
    valid = (knots >= ti[0] + margin) & (knots <= ti[-1] - margin)
    if not valid.any():
        raise ValueError("No common shift support")
    clock = clock[(clock >= knots[valid][0] + margin) & (clock <= knots[valid][-1] - margin)]
    if smoke:
        clock = clock[clock <= clock[0] + 60]
    if len(clock) < 2:
        raise ValueError("No shared scoring interval")
    variants = {"control": (knots, baseline)}
    timing_streams = {}
    for lag in offsets:
        shifted = knots[valid] + lag
        stream = project(shifted, native[valid])
        name = f"timing_{lag:+.2f}s"
        timing_streams[name] = (shifted, stream)
        variants[name] = (shifted, smooth(shifted, stream, weights[valid]))

    aw = q.apply(accel) - [0, 0, cfg["gravity_m_s2"]]
    half = cfg["acceleration_window_s"] / 2
    good = supported_intervals(knots, knots - half, knots + half, 0, cfg["maximum_radar_gap_s"])
    good &= (knots - half >= ti[0]) & (knots + half <= ti[-1])
    if jump:
        good &= abs(knots - activation) > half
    k = knots[good]
    r = attitude(k)
    angular = omega(k)
    yaw_rate = r.apply(angular)[:, 2]
    low, high = np.deg2rad(cfg["turn_gate_deg_s"])
    speed = np.linalg.norm(baseline[good, :2], axis=1)
    gate = np.clip((abs(yaw_rate) - low) / (high - low), 0, 1)
    gate[speed <= cfg["minimum_speed_m_s"]] = 0
    d0, _ = acceleration_integrals(ti, aw, k - half)
    d1, _ = acceleration_integrals(ti, aw, k + half)
    dk, _ = acceleration_integrals(ti, aw, k)
    before = interp(knots, baseline, k - half)
    after = interp(knots, baseline, k + half)
    target = 0.5 * (before + dk - d0 + after + dk - d1)
    accel_only = (d1 - d0) / (2 * half)
    odot = (omega(k + half) - omega(k - half)) / (2 * half)

    timing_good = (
        supported_intervals(knots[valid], k - half, k + half, margin, cfg["maximum_radar_gap_s"])
        & (gate > 0)
        & (k >= clock[0])
        & (k <= clock[-1])
    )
    timing_innovation = {}
    for name, (stamps, values) in timing_streams.items():
        if not timing_good.any():
            timing_innovation[name] = None
            continue
        tt = k[timing_good]
        radar_delta = interp(stamps, values, tt + half) - interp(stamps, values, tt - half)
        discrepancy = radar_delta - (d1 - d0)[timing_good]
        timing_innovation[name] = float(np.sqrt(np.mean(np.sum(discrepancy[:, :2] ** 2, axis=1))))

    def update(name, correction, gain):
        correction[:, 2] = 0
        x = baseline.copy()
        x[good] += gate[:, None] * limit_xy(gain * correction, cfg["maximum_xy_correction_m_s"])
        np.testing.assert_array_equal(x[~good], baseline[~good])
        variants[name] = (knots, x)

    # A matched radar-only interpolation control separates inertia from extra averaging.
    update("radar_neighbor_control", 0.5 * (before + after) - baseline[good], cfg["delta_v_gain"])
    update("imu_delta_v", target - baseline[good], cfg["delta_v_gain"])

    def cornering(mount_deg, fore_aft_m):
        r_vehicle = Rotation.from_rotvec([0, 0, np.deg2rad(mount_deg)]).apply(ir[:3, 2])
        forward = r.apply(r_vehicle)
        forward[:, 2] = 0
        forward /= np.linalg.norm(forward, axis=1)[:, None]
        left = np.column_stack([-forward[:, 1], forward[:, 0], np.zeros(len(forward))])
        arm = fore_aft_m * r_vehicle
        point_velocity = baseline[good] + r.apply(np.cross(angular, arm))
        point_accel = accel_only + r.apply(
            np.cross(odot, arm) + np.cross(angular, np.cross(angular, arm))
        )
        ux = np.sum(forward * point_velocity, axis=1)
        uy = np.sum(left * point_velocity, axis=1)
        ay = np.sum(left * point_accel, axis=1)
        du = np.divide(
            ay - yaw_rate * ux, yaw_rate, out=np.zeros(len(k)), where=abs(yaw_rate) >= low
        )
        return du[:, None] * forward, -uy[:, None] * left

    for fore_aft in cfg["fore_aft_proxy_offsets_m"]:
        ux, uy = cornering(0, fore_aft)
        update(f"corner_proxy_arm_{fore_aft:+g}m", ux + uy, cfg["cornering_gain"])
        name = "corner_proxy_lateral_only" if not fore_aft else f"lateral_proxy_arm_{fore_aft:+g}m"
        update(name, uy.copy(), cfg["cornering_gain"])
    for yaw in cfg["mounting_yaw_probes_deg"]:
        ux, uy = cornering(yaw, 0)
        update(f"corner_proxy_yaw_{yaw:+g}deg", ux + uy, cfg["cornering_gain"])
        update(f"lateral_proxy_yaw_{yaw:+g}deg", uy, cfg["cornering_gain"])

    paths_pending = {}
    for name, (stamps, velocity) in variants.items():
        paths_pending[name] = integrate_linear(stamps, velocity, clock)
    np.savez_compressed(output / f"{tag}_positions.npz", time=clock, **paths_pending)
    # Inference is complete before RTK is opened.
    gt, fix = load_export(source(nav / "RTK_GPS.txt"), 6)
    ref = geodetic_enu(fix)
    yaw = read(stage("offline", "report.json"))["fixed_scoring_yaw_rad"]
    cases = {}
    for name, p in paths_pending.items():
        _, aligned = evaluate_positions(
            clock, p, attitude(clock), gt, ref, ir[:3, 2], initial_yaw_rad=yaw
        )
        cases[name] = horizontal_metrics(aligned) | {
            "regimes": score_regimes(
                aligned["time"], aligned["reference"][:, :2], aligned["initial_aligned"][:, :2], cfg
            )
        }
    ctrl = cases["control"]
    for m in cases.values():
        r = cfg["regression_guard_ratio"]
        m["guard_pass"] = (
            all(m[k] <= r * ctrl[k] for k in ["horizontal_rmse_m", "horizontal_endpoint_m"])
            and m["regimes"]["straight"]["xy_rms_m"] <= r * ctrl["regimes"]["straight"]["xy_rms_m"]
        )
    return {
        "duration_s": float(aligned["time"][-1] - aligned["time"][0]),
        "scoring_yaw_rad": yaw,
        "active_turn_knots": int(np.count_nonzero(gate)),
        "max_turn_weight": float(gate.max(initial=0)),
        "timing_probe_knots": int(timing_good.sum()),
        "radar_imu_timing_delta_v_rms_m_s": timing_innovation,
        "cases": cases,
        "source_sha256": {str(p): sha256(p) for p in sorted(paths)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--scenes", nargs="+", choices=["urban", "loop", "b0"], default=["urban", "loop", "b0"]
    )
    parser.add_argument("--smoke", action="store_true", help="Score a prefix up to 60 s")
    args = parser.parse_args()
    started = time.perf_counter()
    protocol = Path("configs/msc_turn_aiding.json")
    cfg = read(protocol)
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "protocol": cfg,
        "smoke": args.smoke,
        "cases": {tag: evaluate(tag, cfg, args.output, args.smoke) for tag in args.scenes},
        "source_sha256": {str(p): sha256(p) for p in [Path(__file__), protocol]},
        "revision": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        or None,
        "working_tree_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"])),
        "runtime_s": time.perf_counter() - started,
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (args.output / Path(__file__).name).write_text(Path(__file__).read_text())


if __name__ == "__main__":
    main()
