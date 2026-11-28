"""Refit MSC Doppler velocity inside the documented radar field of view."""

import argparse
import json
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np
from evaluate_msc_component_audit import B0, LOOP_STOP, interp, read
from scipy.spatial.transform import Rotation, Slerp

from dsp_project.audit import sha256
from dsp_project.doppler_hypotheses import hypothesis_evidence
from dsp_project.evaluation import evaluate_positions, horizontal_metrics
from dsp_project.gyro_calibration import integrate_gyro
from dsp_project.mscrad4r import geodetic_enu, load_export, load_raw_imu
from dsp_project.offline_velocity import integrate_linear, smooth_velocity, timestamp_weights
from dsp_project.pcd import read_pcd
from dsp_project.stop_validation import correct_after_stop
from dsp_project.velocity import fit_robust_velocity
from dsp_project.velocity_bridge import radar_confidence
from dsp_project.velocity_recovery import choose_recovery, recover_velocity, recovery_support

SEQUENCES = {"urban": "URBAN_A0", "loop": "LOOP_A0", "b0": "LOOP_B0"}
LIMITS = {
    "full": (180.0, 90.0),
    "azimuth_56_5": (56.5, 90.0),
    "nominal": (56.5, 22.5),
    "central_45": (45.0, 22.5),
}


def load_cloud(folder, index):
    c = read_pcd(folder / f"{index:06d}.pcd")
    return np.column_stack([c[k] for k in "xyz"]), c["doppler"]


def bearings(xyz):
    x, y, z = xyz.T.astype(float)
    return np.abs(np.rad2deg(np.arctan2(x, z))), np.abs(np.rad2deg(np.arctan2(y, np.hypot(x, z))))


def doppler_fit(xyz, d, cfg):
    if len(d) < 3:
        return None, "degenerate"
    try:
        fit, converged, _ = fit_robust_velocity(
            xyz,
            d,
            loss_scale=cfg["cauchy_scale_m_s"],
            max_iterations=cfg["initial_iterations"],
            tolerance=cfg["cauchy_tolerance"],
        )
    except ValueError as error:
        if str(error) != "Rank-deficient Doppler geometry":
            raise
        return None, "degenerate"
    if converged:
        return fit, "original"
    candidates = recover_velocity(xyz, d, fit, cfg, mode="cascade")
    label = choose_recovery(candidates)
    return (candidates[label].fit, label) if label else (None, "rejected")


def fit_streams(folder, ids, archived_velocity, archived_labels, config):
    n = len(ids)
    native = {name: np.full((n, 3), np.nan) for name in LIMITS}
    labels = {name: np.full(n, "", dtype="U24") for name in LIMITS}
    points = {name: np.zeros(n, int) for name in LIMITS}
    confidence_inputs = {name: np.full((n, 2), np.nan) for name in LIMITS}
    digests = {}
    for row, index in enumerate(ids):
        xyz, d = load_cloud(folder, index)
        digests[str(index)] = sha256(folder / f"{index:06d}.pcd")
        az, el = bearings(xyz)
        for name, (a, e) in LIMITS.items():
            mask = (az <= a) & (el <= e)
            points[name][row] = mask.sum()
            if name == "full" or mask.all():
                velocity, label = archived_velocity[index], archived_labels[index]
                if np.isfinite(velocity).all():
                    ray = xyz / np.linalg.norm(xyz, axis=1)[:, None]
                    from dsp_project.velocity import VelocityFit

                    fit = VelocityFit(velocity, d + ray @ velocity, np.empty(0), np.nan)
                else:
                    fit = None
            else:
                fit, label = doppler_fit(xyz[mask], d[mask], config)
            labels[name][row] = label
            if fit is not None:
                native[name][row] = fit.velocity
                quality = recovery_support(xyz[mask], fit, config["support"])
                confidence_inputs[name][row] = [quality["fraction"], quality["condition"] or 1e12]
    return native, labels, points, confidence_inputs, digests


def replay(folder, ids, rt, query, stream, labels, features, orientations, ir, configs, limits):
    bridge, hyp, component = configs
    indices = np.flatnonzero(np.isfinite(stream).all(axis=1))
    start = np.searchsorted(rt[ids[indices]], query[0], side="right") - 1
    if start < 0:
        return None, {"reason": "no starting radar bracket"}
    indices = indices[start:]
    gap = np.flatnonzero(np.diff(rt[ids[indices]]) > component["maximum_radar_bracket_s"])
    if len(gap):
        indices = indices[: gap[0] + 1]
    knots = rt[ids[indices]]
    query = query[query <= knots[-1]]
    if len(query) < 2:
        return None, {"reason": "no continuous prefix"}
    values = stream[indices].copy()
    weight = timestamp_weights(rt)[ids[indices]]
    fraction, condition = features[indices].T
    confidence, _ = radar_confidence(
        knots, fraction, condition, labels[indices] != "original", bridge["quality"], query[0]
    )
    pre, pre_w, final, final_w = [value[indices] for value in orientations]
    rotation, translation = ir[:3, :3], ir[:3, 3]
    pre_lever = np.cross(pre_w, translation)
    world = pre.apply(values @ rotation.T - pre_lever)
    tau = component["tau_s"]
    prior, _ = smooth_velocity(
        knots,
        world,
        weight * confidence,
        tau_s=tau,
        order=1,
        loss="huber",
        derivative_scale=((tau + 0.7 * (1 - (confidence[:-1] + confidence[1:]) / 2)) / tau) ** 2,
        **bridge["smoothing"],
    )
    seeds = (pre.inv().apply(prior) + pre_lever) @ rotation
    target = np.zeros(len(knots), bool)
    for stamp in knots[confidence < 1]:
        target |= abs(knots - stamp) <= hyp["neighborhood_pad_s"]
    changes = 0
    for k in np.flatnonzero(target):
        xyz, d = load_cloud(folder, ids[indices[k]])
        az, el = bearings(xyz)
        mask = (az <= limits[0]) & (el <= limits[1])
        xyz, d = xyz[mask], d[mask]
        candidate, ok, _ = fit_robust_velocity(
            xyz,
            d,
            loss_scale=hyp["cauchy_scale_m_s"],
            max_iterations=hyp["maximum_iterations"],
            tolerance=hyp["tolerance"],
            initial_velocity=seeds[k],
        )
        if (
            not ok
            or np.linalg.norm(candidate.velocity - values[k])
            < hyp["minimum_candidate_separation_m_s"]
        ):
            continue
        better = hypothesis_evidence(xyz, d, candidate.velocity, hyp)
        original = hypothesis_evidence(xyz, d, values[k], hyp)
        if better["admissible"] and better["balanced_fraction"] > original["balanced_fraction"]:
            changes += 1
            values[k] = candidate.velocity
    world = final.apply(values @ rotation.T - np.cross(final_w, translation))
    velocity, _ = smooth_velocity(
        knots,
        world,
        weight * confidence,
        tau_s=tau,
        order=1,
        loss="quadratic",
        **bridge["smoothing"],
    )
    position = integrate_linear(knots, velocity, query)
    return (query, position), {
        "knots": len(knots),
        "reseed_targets": int(target.sum()),
        "reseed_changes": changes,
        "median_inlier_condition": float(np.median(condition)),
        "median_support_fraction": float(np.median(fraction)),
        "maximum_bracket_s": float(np.diff(knots).max()),
    }


def evaluate(tag, root, output, smoke):
    import csv

    p = Path("data/raw/mscrad4r") / SEQUENCES[tag]
    folder = p / "3_RADAR/PCD"
    recovery = B0 / "recovery" if tag == "b0" else Path(f"results/20261117-msc-recovery-{tag}-01")
    offline = B0 / "offline" if tag == "b0" else Path(f"results/20261117-msc-offline-{tag}-01")
    stop_path = (
        B0 / "stops/report.json"
        if tag == "b0"
        else Path(f"results/20261117-msc-stop-{tag}-03/report.json")
    )
    archived = root / f"{tag}_endpoint_model.npz"
    lean = Path("results/20261118-msc-endpoint-inputs-01") / tag
    paths = [
        p / "4_NAVIGATION/IMU.txt",
        p / "4_NAVIGATION/RTK_GPS.txt",
        recovery / "report.json",
        recovery / "cascade.npz",
        recovery / "scan_velocities.npz",
        recovery / "scan_status.csv",
        offline / "report.json",
        stop_path,
        LOOP_STOP,
        archived,
        lean / "bridge/observations.npz",
        lean / "bridge/report.json",
        lean / "hypotheses/report.json",
        lean / "hypotheses/candidates.npz",
        Path("configs/msc_component_audit.json"),
    ]
    ti, _, gyro = load_raw_imu(paths[0])
    cfg = read(paths[2])["protocol"]
    stop = read(stop_path)
    ir = np.asarray(stop["calibration"]["T_imu_radar"])
    with np.load(paths[3]) as z:
        start, initial = z["time"][0], Rotation.from_quat(z["quaternion_xyzw"][0])
    with np.load(paths[4]) as z:
        rt, native = z["radar_time"], z["cascade_velocity"]
        accepted = z["cascade_accepted"]
    native[~accepted] = np.nan
    with paths[5].open() as f:
        rows = list(csv.DictReader(f))
    np.testing.assert_array_equal(rt, [float(row["time"]) for row in rows])
    labels = np.array([row["cascade"] for row in rows])
    with np.load(paths[9]) as z:
        query, baseline, control_quat = z["time"], z["position"], z["quaternion_xyzw"]
    with np.load(paths[10]) as z:
        first, last = z["time"][[0, -1]]
    ids = np.flatnonzero((rt >= first) & (rt <= last))
    if smoke:
        query = query[query <= start + 25]
        baseline = baseline[: len(query)]
        ids = ids[rt[ids] <= query[-1] + 0.1]
    stamps = rt[ids]
    initial_index = np.searchsorted(ti, start)
    pre = integrate_gyro(ti, gyro, np.zeros(3))
    pre = (initial * pre[initial_index].inv()) * pre
    bias = np.asarray(read(LOOP_STOP)["estimate"]["full_bias_rad_s"])
    if tag == "loop":
        final, _, evidence = correct_after_stop(
            ti, gyro, pre, stop["estimate"], "full_bias", stop["protocol"]
        )
        activation = evidence["activation_time"]
    else:
        activation = start
        final = Rotation.concatenate(
            [
                pre[:initial_index],
                initial * integrate_gyro(ti[initial_index:], gyro[initial_index:], bias),
            ]
        )
    np.testing.assert_allclose(
        (
            final[np.searchsorted(ti, query)].inv() * Rotation.from_quat(control_quat[: len(query)])
        ).magnitude(),
        0,
        atol=5e-11,
    )
    pre_r = Slerp(ti - ti[0], pre)(stamps - ti[0])
    final_r = Slerp(ti - ti[0], final)(stamps - ti[0]).as_quat()
    early = stamps < activation
    final_r[early] = pre_r[early].as_quat()
    omega = interp(ti, gyro, stamps)
    orientations = pre_r, omega, Rotation.from_quat(final_r), omega - (~early)[:, None] * bias
    bridge, hyp, component = (
        read(paths[11])["protocol"],
        read(paths[12])["protocol"],
        read(paths[-1]),
    )
    fits, statuses, counts, quality, digests = fit_streams(folder, ids, native, labels, cfg)
    print(tag, "Doppler refits complete", flush=True)
    cases, tracks = {}, {}
    for name, limits in LIMITS.items():
        fit, evidence = replay(
            folder,
            ids,
            rt,
            query,
            fits[name],
            statuses[name],
            quality[name],
            orientations,
            ir,
            (bridge, hyp, component),
            limits,
        )
        cases[name] = evidence | {
            "retained_fraction": float(counts[name].sum() / counts["full"].sum()),
            "fit_status": dict(Counter(statuses[name].tolist())),
        }
        if fit is not None:
            tracks[name] = fit
            cases[name]["coverage"] = len(fit[0]) / len(query)
    if not smoke:
        np.testing.assert_array_equal(tracks["full"][0], query)
        np.testing.assert_allclose(tracks["full"][1], baseline, atol=1e-8, rtol=0)
    n = min(len(t) for t, _ in tracks.values())
    common = query[:n]
    tg, fix = load_export(paths[1], 6)
    ref = geodetic_enu(fix)
    yaw = read(paths[6])["fixed_scoring_yaw_rad"]
    q = final[np.searchsorted(ti, common)]
    for name, (clock, position) in tracks.items():
        np.testing.assert_array_equal(clock[:n], common)
        _, aligned = evaluate_positions(
            common, position[:n], q, tg, ref, ir[:3, 2], initial_yaw_rad=yaw
        )
        cases[name]["metrics"] = horizontal_metrics(aligned)
        cases[name]["reference_xy_m"] = float(
            np.linalg.norm(np.diff(aligned["reference"][:, :2], axis=0), axis=1).sum()
        )
    np.savez_compressed(
        output / f"{tag}.npz",
        time=common,
        radar_indices=ids,
        **{f"{k}_position": v[1][:n] for k, v in tracks.items()},
        **{f"{k}_retained_points": v for k, v in counts.items()},
        **{f"{k}_cascade_velocity": v for k, v in fits.items()},
    )
    return {
        "duration_s": float(np.ptp(common)),
        "cases": cases,
        "matched_control_max_abs_m": float(
            np.max(np.abs(tracks["full"][1] - baseline[: len(tracks["full"][0])]))
        ),
        "source_sha256": {str(f): sha256(f) for f in dict.fromkeys(paths)},
        "pcd_sha256": digests,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--scenes", nargs="+", choices=SEQUENCES, default=list(SEQUENCES))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    tick = time.perf_counter()
    report = {
        "cutoffs_half_width_deg": LIMITS,
        "smoke": args.smoke,
        "revision": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        or None,
        "working_tree_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"])),
        "runner_sha256": sha256(Path(__file__)),
        "sequences": {},
    }
    for scene in args.scenes:
        report["sequences"][scene] = evaluate(
            scene, Path("results/20261118-msc-endpoint-model-01"), args.output, args.smoke
        )
        report["runtime_s"] = time.perf_counter() - tick
        (args.output / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
