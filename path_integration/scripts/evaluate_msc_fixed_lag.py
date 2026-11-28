"""Evaluate a streaming replay of the lean MSC pipeline with bounded buffers."""

import argparse
import csv
import json
import subprocess
import time
from collections import deque
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from dsp_project.audit import sha256
from dsp_project.cli import environment_report
from dsp_project.doppler_hypotheses import hypothesis_evidence
from dsp_project.evaluation import evaluate_positions, horizontal_metrics
from dsp_project.fixed_lag import advance_boundary
from dsp_project.gyro_calibration import integrate_gyro
from dsp_project.mscrad4r import geodetic_enu, load_export, load_raw_imu
from dsp_project.offline_velocity import integrate_linear, smooth_velocity, timestamp_weights
from dsp_project.pcd import read_pcd
from dsp_project.stop_validation import correct_after_stop
from dsp_project.velocity import fit_robust_velocity
from dsp_project.velocity_bridge import radar_confidence

ROOT = Path("results")
B0 = ROOT / "20261118-msc-loop-b0-validation-01"
MODEL = ROOT / "20261118-msc-endpoint-model-01"
LEAN = ROOT / "20261118-msc-endpoint-inputs-01"
STOP = ROOT / "20261117-msc-stop-loop-03/report.json"


def read(path):
    return json.loads(path.read_text())


def load_scene(tag, *, gyro_inputs=None):
    sequence = {"urban": "URBAN_A0", "loop": "LOOP_A0", "b0": "LOOP_B0"}[tag]
    raw = Path("data/raw/mscrad4r") / sequence
    recovery = B0 / "recovery" if tag == "b0" else ROOT / f"20261117-msc-recovery-{tag}-01"
    stop_path = (
        B0 / "stops/report.json"
        if tag == "b0"
        else ROOT / f"20261117-msc-stop-{tag}-03/report.json"
    )
    bridge = LEAN / tag / "bridge"
    hypothesis = LEAN / tag / "hypotheses"
    imu = raw / "4_NAVIGATION/IMU.txt"
    source_paths = [
        recovery / "cascade.npz",
        recovery / "scan_velocities.npz",
        recovery / "scan_status.csv",
        recovery / "report.json",
        stop_path,
        STOP,
        bridge / "report.json",
        bridge / "quality_features.npz",
        bridge / "observations.npz",
        hypothesis / "report.json",
        imu,
        MODEL / f"{tag}_endpoint_model.npz",
    ]
    stop = read(stop_path)
    cal = np.asarray(stop["calibration"]["T_imu_radar"])
    ir, arm = cal[:3, :3], cal[:3, 3]
    with np.load(recovery / "cascade.npz") as z:
        initial = Rotation.from_quat(z["quaternion_xyzw"][0])
    if gyro_inputs is not None:
        initial = gyro_inputs.get("initial", initial)
    with np.load(recovery / "scan_velocities.npz") as z:
        radar_clock, radar_native = z["radar_time"], z["cascade_velocity"]
    with np.load(bridge / "observations.npz") as z:
        knots, original_confidence = z["time"], z["confidence"]
        seed_reference = z["velocity"]
    ids = np.searchsorted(radar_clock, knots)
    np.testing.assert_array_equal(radar_clock[ids], knots)
    with np.load(bridge / "quality_features.npz") as z:
        features = z["features"][ids]
    with (recovery / "scan_status.csv").open() as f:
        status = list(csv.DictReader(f))
    np.testing.assert_array_equal(radar_clock, [float(x["time"]) for x in status])
    recovered = np.array([status[j]["original_converged"] != "True" for j in ids])
    ti, _, gyro = load_raw_imu(imu)
    if np.diff(ti).max() > 0.03 or np.diff(knots).max() > 0.8:
        raise ValueError("Previously frozen gap guard")
    with np.load(MODEL / f"{tag}_endpoint_model.npz") as z:
        query, reference_p, reference_q = z["time"], z["position"], z["quaternion_xyzw"]
    i0 = np.searchsorted(ti, query[0])
    base = integrate_gyro(ti, gyro, np.zeros(3))
    base = (initial * base[i0].inv()) * base
    if tag == "loop":
        stop_estimate = stop["estimate"] if gyro_inputs is None else gyro_inputs["stop_estimate"]
        corrected, _, evidence = correct_after_stop(
            ti, gyro, base, stop_estimate, "full_bias", stop["protocol"]
        )
        bias = np.asarray(evidence.get("bias_rad_s", [0.0, 0.0, 0.0]))
        activate = evidence.get("activation_time", query[0])
    else:
        bias = np.asarray(
            read(STOP)["estimate"]["full_bias_rad_s"]
            if gyro_inputs is None
            else gyro_inputs["prior_bias"]
        )
        corrected = Rotation.concatenate(
            [base[:i0], initial * integrate_gyro(ti[i0:], gyro[i0:], bias)]
        )
        activate = query[0]
    i = np.searchsorted(ti, query)
    np.testing.assert_array_equal(ti[i], query)
    if gyro_inputs is None:
        np.testing.assert_allclose(
            (corrected[i].inv() * Rotation.from_quat(reference_q)).magnitude(), 0, atol=5e-11
        )
    z0 = Slerp(ti - ti[0], base)(knots - ti[0])
    zb = Slerp(ti - ti[0], corrected)(knots - ti[0]).as_quat()
    early = knots < activate
    zb[early] = z0[early].as_quat()
    zb = Rotation.from_quat(zb)
    measured = np.column_stack([np.interp(knots, ti, c) for c in gyro.T])
    arm_seed = np.cross(measured, arm)
    arm_corrected = np.cross(measured - (~early)[:, None] * bias, arm)
    seed_velocity = z0.apply(radar_native[ids] @ ir.T - arm_seed)
    if gyro_inputs is None:
        np.testing.assert_allclose(seed_velocity, seed_reference, atol=1e-11, rtol=0)
    # Both right-hand interpolation support for gyro and the next timestamp
    # needed by nominal trapezoidal weights must have arrived.
    available = np.maximum(
        radar_clock[np.minimum(ids + 1, len(radar_clock) - 1)], ti[np.searchsorted(ti, knots)]
    )
    nominal = timestamp_weights(radar_clock)[ids]
    t0 = query[0]
    bridge_cfg = read(bridge / "report.json")["protocol"]
    conf, _ = radar_confidence(
        knots, features[:, 0], features[:, 1], recovered, bridge_cfg["quality"], t0
    )
    np.testing.assert_array_equal(conf, original_confidence)
    paths = [raw / "3_RADAR/PCD" / f"{j:06d}.pcd" for j in ids]
    return {
        "time": knots - t0,
        "available": available - t0,
        "query": query,
        "reference_p": reference_p,
        "reference_q": Rotation.from_quat(reference_q),
        "attitude": corrected[i],
        "initial": initial,
        "ir": ir,
        "nominal": nominal,
        "native": radar_native[ids],
        "seed_world": seed_velocity,
        "seed_r": z0.as_matrix(),
        "final_r": zb.as_matrix(),
        "seed_arm": arm_seed,
        "final_arm": arm_corrected,
        "features": features,
        "recovered": recovered,
        "clouds": paths,
        "sizes": np.array([p.stat().st_size for p in paths]),
        "config": bridge_cfg,
        "doppler": read(hypothesis / "report.json")["protocol"],
        "reference_file": raw / "4_NAVIGATION/RTK_GPS.txt",
        "scoring_yaw": read(MODEL / "report.json")["scenes"][tag]["scoring_yaw_rad"],
        "source_paths": source_paths,
        "eos_only_weight_index": len(knots) - 1 if ids[-1] == len(radar_clock) - 1 else None,
    }


def reselect(data, i, seed):
    """At most one extra cloud fit per scan and policy."""
    cloud = read_pcd(data["clouds"][i])
    xyz = np.column_stack([cloud[k] for k in "xyz"])
    doppler = cloud["doppler"].astype(float)
    cfg = data["doppler"]
    original = data["native"][i]
    start = (data["seed_r"][i].T @ seed + data["seed_arm"][i]) @ data["ir"]
    try:
        fit, ok, _ = fit_robust_velocity(
            xyz,
            doppler,
            loss_scale=cfg["cauchy_scale_m_s"],
            max_iterations=cfg["maximum_iterations"],
            tolerance=cfg["tolerance"],
            initial_velocity=start,
        )
        if (
            not ok
            or np.linalg.norm(fit.velocity - original) < cfg["minimum_candidate_separation_m_s"]
        ):
            return original, False
        other = hypothesis_evidence(xyz, doppler, fit.velocity, cfg)
        if (
            other["admissible"]
            and other["balanced_fraction"]
            > hypothesis_evidence(xyz, doppler, original, cfg)["balanced_fraction"]
        ):
            return fit.velocity, True
    except ValueError:
        # Same fallback as the archived spatial selector.
        return original, False
    return original, False


def reseed_smoothing(stamps, world, nominal, confidence, options, *, loss="huber"):
    profile = 0.3 + 0.7 * (1 - (confidence[:-1] + confidence[1:]) / 2)
    settings = dict(tau_s=0.3, order=1, derivative_scale=(profile / 0.3) ** 2, **options)
    weight = nominal * confidence
    try:
        seed, _ = smooth_velocity(stamps, world, weight, loss=loss, **settings)
        return seed, 0
    except ValueError as exc:
        if not str(exc).startswith("Smoother did not converge"):
            raise
        seed, _ = smooth_velocity(stamps, world, weight, loss="quadratic", **settings)
        return seed, 1


def run_policy(data, policy, cadence, emit, *, until=None, timing_trace=None):
    """Run two bounded queues; the emitted archive is external to the estimator."""
    t = data["time"]
    available = data["available"]
    n = len(t)
    pos = np.zeros(3)
    last = None
    pending = deque()
    final = deque()
    accepted = 0
    seed_cursor = 0
    final_cursor = 0
    evidence = dict(
        raw_peak=0,
        final_peak=0,
        pending_pcd_peak_bytes=0,
        raw_span_s=0.0,
        final_span_s=0.0,
        fits=0,
        replacements=0,
        flush_knots=0,
    )
    warm = data["config"]["quality"]
    opts = data["config"]["smoothing"]
    seed_lag = policy["seed_lag_s"]
    lag = seed_lag + policy["final_lag_s"]
    final_history = policy.get("final_history_s", policy["history_s"])
    condensed = policy.get("condense_final_history", False)
    prior_weight, prior_rhs = 0.0, np.zeros(3)
    evidence.update(seed_solver_fallbacks=0, max_tick_compute_s=0.0, ticks_over_period=0)
    history = policy["history_s"]
    tick_count = int(np.ceil((available[-1] if until is None else until) / cadence))
    wall_end = tick_count * cadence
    if until is not None:
        tick_count = int(np.floor(until / cadence))
    for tick in range(1, tick_count + 1):
        tick_start = time.perf_counter()
        fits_before = evidence["fits"]
        seed_time = 0.0
        now = tick * cadence
        flush = until is None and now >= wall_end
        end = int(np.searchsorted(available, now, side="right"))
        eos_i = data["eos_only_weight_index"]
        if not flush and eos_i is not None:
            end = min(end, eos_i)
        while accepted < end:
            pending.append(accepted)
            accepted += 1
        seed_end = end if flush else min(end, int(np.searchsorted(t, now - seed_lag, side="right")))
        final_end = (
            seed_end if flush else min(seed_end, int(np.searchsorted(t, now - lag, side="right")))
        )
        min_seed = t[seed_cursor - 1] - history if seed_cursor else -np.inf
        while pending and t[pending[0]] < min_seed:
            pending.popleft()
        evidence["raw_peak"] = max(evidence["raw_peak"], len(pending))
        if pending:
            i = np.fromiter(pending, dtype=int)
            evidence["raw_span_s"] = max(evidence["raw_span_s"], float(t[i[-1]] - t[i[0]]))
            evidence["pending_pcd_peak_bytes"] = max(
                evidence["pending_pcd_peak_bytes"], int(data["sizes"][i[i >= seed_cursor]].sum())
            )
        if seed_end > seed_cursor:
            idx = np.fromiter(pending, dtype=int)
            stamps = t[idx]
            fraction, condition = data["features"][idx, :2].T
            conf, _ = radar_confidence(
                stamps, fraction, condition, data["recovered"][idx], warm, 0.0
            )
            candidates = (idx >= seed_cursor) & (idx < seed_end)
            weak_times = stamps[conf < 1]
            pad = data["doppler"]["neighborhood_pad_s"]
            targets = candidates & np.array([np.any(abs(x - weak_times) <= pad) for x in stamps])
            if data.get("offline_choices_frozen"):
                targets[:] = False
            if targets.any():
                seed_start = time.perf_counter()
                seed, fallback = reseed_smoothing(
                    stamps,
                    data["seed_world"][idx],
                    data["nominal"][idx],
                    conf,
                    opts,
                    loss=policy.get("seed_loss", "huber"),
                )
                seed_time = time.perf_counter() - seed_start
                evidence["seed_solver_fallbacks"] += fallback
            for j in np.flatnonzero(candidates):
                i = idx[j]
                native = data["native"][i]
                if targets[j]:
                    native, changed = reselect(data, i, seed[j])
                    evidence["fits"] += 1
                    evidence["replacements"] += int(changed)
                value = data["final_r"][i] @ (data["ir"] @ native - data["final_arm"][i])
                final.append((i, value, conf[j] * data["nominal"][i]))
            seed_cursor = seed_end
        evidence["final_peak"] = max(evidence["final_peak"], len(final))
        if final:
            evidence["final_span_s"] = max(
                evidence["final_span_s"], float(t[final[-1][0]] - t[final[0][0]])
            )
        if final_end > final_cursor:
            ids, obs, confidence = zip(*final, strict=True)
            idx = np.asarray(ids)
            v, w = np.asarray(obs), np.asarray(confidence)
            if condensed and prior_weight:
                v[0] = (w[0] * v[0] + prior_rhs) / (w[0] + prior_weight)
                w[0] += prior_weight
            solved, _ = smooth_velocity(
                t[idx],
                v,
                w,
                tau_s=0.3,
                order=1,
                loss="quadratic",
                **opts,
            )
            for j in np.flatnonzero((idx >= final_cursor) & (idx < final_end)):
                i = idx[j]
                v = solved[j]
                if last is not None:
                    previous_i, previous_v = last
                    pos = pos + 0.5 * (previous_v + v) * (t[i] - t[previous_i])
                last = (i, v)
                emit((i, now, v.copy(), pos.copy()))
                evidence["flush_knots"] += int(flush)
            final_cursor = final_end
            cutoff = t[final_cursor - 1] - final_history
            while len(final) > 1 and t[final[0][0]] < cutoff:
                old_i, value, weight = final.popleft()
                if condensed:
                    coupling = 0.3**2 / (t[final[0][0]] - t[old_i])
                    prior_weight, prior_rhs = advance_boundary(
                        weight, value, prior_weight, prior_rhs, coupling
                    )
        tick_cost = time.perf_counter() - tick_start
        if timing_trace is not None:
            timing_trace.append((flush, tick_cost, evidence["fits"] - fits_before, seed_time))
        evidence["max_tick_compute_s"] = max(evidence["max_tick_compute_s"], tick_cost)
        evidence["ticks_over_period"] += int(tick_cost > cadence and not flush)
    if until is None and final_cursor != n:
        raise ValueError("Missing commit")
    return evidence


def score(data, position, gt, ref):
    _, aligned = evaluate_positions(
        data["query"],
        position,
        data["reference_q"],
        gt,
        ref,
        data["ir"][:, 2],
        initial_yaw_rad=data["scoring_yaw"],
    )
    return horizontal_metrics(aligned)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument(
        "--scenes", nargs="+", choices=["urban", "loop", "b0"], default=["urban", "loop", "b0"]
    )
    ap.add_argument("--policy", nargs="+", help="Select named policies")
    ap.add_argument("--prefix-check", action="store_true")
    ap.add_argument("--config", type=Path, default=Path("configs/msc_fixed_lag.json"))
    ap.add_argument(
        "--freeze-offline-modes",
        action="store_true",
        help="Diagnostic only: use offline-selected Doppler modes to isolate downstream smoothing",
    )
    args = ap.parse_args()
    cfg_path = args.config
    cfg = read(cfg_path)
    policies = [p for p in cfg["policies"] if args.policy is None or p["name"] in args.policy]
    if not policies:
        ap.error("No matching policy")
    env = environment_report(Path("data/raw/mscrad4r"))
    if env["storage"]["free_bytes"] < env["storage"]["minimum_free_bytes"]:
        raise ValueError("Disk reserve")
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "environment": env,
        "revision": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        or None,
        "working_tree_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"])),
        "protocol": cfg,
        "offline_modes_diagnostic": args.freeze_offline_modes,
        "source_sha256": {
            str(p): sha256(p)
            for p in [cfg_path, Path(__file__), Path("src/dsp_project/fixed_lag.py")]
        },
        "scenes": {},
    }
    for tag in args.scenes:
        data = load_scene(tag)
        if args.freeze_offline_modes:
            hypo = LEAN / tag / "hypotheses"
            with (
                np.load(hypo / "candidates.npz") as z,
                np.load(hypo / "spatial_support.npz") as chosen,
            ):
                data["native"] = z["native"][np.arange(len(data["time"])), chosen["choice"]]
            data["offline_choices_frozen"] = True
            data["source_paths"] += [hypo / "candidates.npz", hypo / "spatial_support.npz"]
        group = {"cases": {}, "input_sha256": {str(p): sha256(p) for p in data["source_paths"]}}
        snapshots = {}
        for policy in policies:
            tick = time.perf_counter()
            stream = []
            evidence = run_policy(data, policy, cfg["update_period_s"], stream.append)
            indices, release, velocity, positions = map(np.asarray, zip(*stream, strict=True))
            name = policy["name"]
            elapsed = data["query"] - data["query"][0]
            path = integrate_linear(data["time"], velocity, elapsed)
            np.testing.assert_allclose(
                integrate_linear(data["time"], velocity, data["time"]), positions, atol=1e-9, rtol=0
            )
            np.testing.assert_array_equal(indices, np.arange(len(data["time"])))
            if args.prefix_check:
                truncated = []
                until = (
                    np.floor(0.80 * release[-1] / cfg["update_period_s"]) * cfg["update_period_s"]
                )
                end = np.searchsorted(data["available"], until, side="right")
                keys = [
                    "time",
                    "available",
                    "native",
                    "nominal",
                    "seed_world",
                    "seed_r",
                    "seed_arm",
                    "final_r",
                    "final_arm",
                    "features",
                    "recovered",
                    "clouds",
                    "sizes",
                ]
                observed = data | {key: data[key][:end] for key in keys}
                run_policy(
                    observed,
                    policy,
                    cfg["update_period_s"],
                    truncated.append,
                    until=until,
                )
                for actual, expected in zip(truncated, stream[: len(truncated)], strict=True):
                    np.testing.assert_array_equal(actual[:2], expected[:2])
                    np.testing.assert_array_equal(actual[2], expected[2])
                    np.testing.assert_array_equal(actual[3], expected[3])
                evidence["prefix_replay_count"] = len(truncated)
            evidence["max_commit_delay_s"] = float(np.max(release - data["time"]))
            evidence["p95_commit_delay_s"] = float(np.percentile(release - data["time"], 95))
            evidence["runtime_s"] = time.perf_counter() - tick
            group["cases"][name] = evidence
            snapshots[name] = path
            np.savez_compressed(
                args.output / f"{tag}_{name}.npz",
                time=data["query"],
                position=path,
                radar_time=data["time"] + data["query"][0],
                velocity=velocity,
                release_time=release + data["query"][0],
            )
            print(
                tag,
                name,
                evidence["raw_peak"],
                evidence["final_peak"],
                evidence["fits"],
                flush=True,
            )
        # RTK enters only after every rolling estimate is saved.
        ref_path = data["reference_file"]
        group["input_sha256"][str(ref_path)] = sha256(ref_path)
        gt, fix = load_export(ref_path, 6)
        ref = geodetic_enu(fix)
        control = score(data, data["reference_p"], gt, ref)
        group["control"] = control
        for name, path in snapshots.items():
            m = score(data, path, gt, ref)
            endpoint = m["horizontal_endpoint_m"] / control["horizontal_endpoint_m"] - 1
            rms = m["horizontal_rmse_m"] / control["horizontal_rmse_m"] - 1
            group["cases"][name].update(
                metrics=m,
                endpoint_increase_fraction=endpoint,
                rms_increase_fraction=rms,
                passes=bool(
                    endpoint <= cfg["maximum_endpoint_increase_fraction"]
                    and rms <= cfg["maximum_rms_increase_fraction"]
                ),
            )
        report["scenes"][tag] = group
        (args.output / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
    (args.output / Path(__file__).name).write_text(Path(__file__).read_text())


if __name__ == "__main__":
    main()
