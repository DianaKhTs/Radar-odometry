"""Frozen radar-quality weighting and bounded two-sided bridges on MSC recordings."""

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from dsp_project.audit import sha256
from dsp_project.cli import environment_report
from dsp_project.evaluation import evaluate_positions, horizontal_metrics
from dsp_project.gyro_calibration import integrate_gyro
from dsp_project.inertial_velocity import acceleration_integrals
from dsp_project.mscrad4r import geodetic_enu, load_export, load_raw_imu
from dsp_project.offline_velocity import integrate_linear, smooth_velocity, timestamp_weights
from dsp_project.pcd import read_pcd
from dsp_project.velocity_bridge import (
    bridge_velocity,
    lateral_regularization,
    radar_confidence,
    temporal_confidence,
)

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def quality_features(sequence, rv, accepted, config):
    features = np.zeros((len(rv), 3))
    features[:, 1] = 1e12
    for i in np.flatnonzero(accepted):
        cloud = read_pcd(sequence / "3_RADAR/PCD" / f"{i:06d}.pcd")
        xyz = np.column_stack([cloud[k] for k in "xyz"])
        rays = xyz / np.linalg.norm(xyz, axis=1)[:, None]
        residual = cloud["doppler"] + rays @ rv[i]
        band = config["sigma_multiplier"] * np.hypot(
            config["doppler_std_m_s"],
            np.sin(np.deg2rad(config["bearing_std_deg"])) * np.linalg.norm(rv[i]),
        )
        mask = abs(residual) <= band
        sv = np.linalg.svd(rays[mask], compute_uv=False)
        condition = sv[0] / sv[-1] if len(sv) == 3 and sv[-1] > 1e-12 else 1e12
        features[i] = [mask.mean(), condition, np.median(abs(residual))]
        if i % 500 == 0:
            print("radar quality", i, "/", len(rv), flush=True)
    return features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=Path)
    parser.add_argument("--cascade", type=Path, required=True)
    parser.add_argument("--offline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/msc_velocity_bridge.json"))
    parser.add_argument("--quality-cache", type=Path)
    parser.add_argument(
        "--radar-seed-only",
        action="store_true",
        help="Build only the radar confidence and Cauchy reseed stream",
    )
    parser.add_argument("--max-seconds", type=float)
    args = parser.parse_args()
    tick = time.perf_counter()
    cfg = json.loads(args.config.read_text())
    env = environment_report(args.sequence)
    if env["storage"]["free_bytes"] < env["storage"]["minimum_free_bytes"]:
        raise ValueError("Disk reserve")
    args.output.mkdir(parents=True, exist_ok=False)
    old = json.loads((args.cascade / "report.json").read_text())
    prev = json.loads((args.offline / "report.json").read_text())
    for path, digest in old["input_sha256"].items():
        if sha256(Path(path)) != digest:
            raise ValueError(f"Changed source {path}")
    with np.load(args.offline / "observations.npz") as z:
        rt, y, accepted = z["radar_time"], z["world_velocity"], z["accepted"]
    with np.load(args.cascade / "scan_velocities.npz") as z:
        rv = z["cascade_velocity"]
    with np.load(args.cascade / "cascade.npz") as z:
        tq, baseq = z["time"], z["quaternion_xyzw"]
    with (args.cascade / "scan_status.csv").open() as stream:
        status = list(csv.DictReader(stream))
    recovered = np.array([row["original_converged"] != "True" for row in status])
    np.testing.assert_array_equal(rt, np.array([float(row["time"]) for row in status]))
    source_velocity_digest = sha256(args.cascade / "scan_velocities.npz")
    if args.quality_cache:
        with np.load(args.quality_cache, allow_pickle=False) as z:
            if z["source_velocity_sha256"].item() != source_velocity_digest:
                raise ValueError("Changed feature source")
            features = z["features"]
    else:
        features = quality_features(args.sequence, rv, accepted, old["protocol"]["support"])
    np.savez_compressed(
        args.output / "quality_features.npz",
        features=features,
        source_velocity_sha256=source_velocity_digest,
    )
    if args.max_seconds:
        sel = tq <= tq[0] + args.max_seconds
        tq, baseq = tq[sel], baseq[sel]
    usable = accepted & (rt <= tq[-1] + 0.1)
    ids = np.flatnonzero(usable)
    start = np.searchsorted(rt[ids], tq[0], side="right") - 1
    ids = ids[start:]
    breaks = np.flatnonzero(np.diff(rt[ids]) > cfg["maximum_bracket_s"])
    if len(breaks):
        ids = ids[: breaks[0] + 1]
    knots = rt[ids]
    query = tq[tq <= knots[-1]]
    values = y[ids]
    ti, a, g = load_raw_imu(args.sequence / "4_NAVIGATION/IMU.txt")
    extras = {}
    if args.radar_seed_only:
        confidence, evidence = radar_confidence(
            knots, features[ids, 0], features[ids, 1], recovered[ids], cfg["quality"], tq[0]
        )
    else:
        q = integrate_gyro(ti, g, np.zeros(3))
        first = np.searchsorted(ti, tq[0])
        q = (Rotation.from_quat(baseq[0]) * q[first].inv()) * q
        np.testing.assert_allclose(
            (q[np.searchsorted(ti, tq)].inv() * Rotation.from_quat(baseq)).magnitude(),
            0,
            atol=5e-11,
        )
        qr = Slerp(ti - ti[0], q)(knots - ti[0])
        omega = np.column_stack([np.interp(knots, ti, c) for c in g.T])
        aw = q.apply(a) + [0, 0, -9.80665]
        dv, _ = acceleration_integrals(ti, aw, knots)
        confidence, evidence = temporal_confidence(
            knots,
            values,
            dv,
            features[ids, 0],
            features[ids, 1],
            recovered[ids],
            cfg["quality"],
            tq[0],
        )
        extras["integrated_acceleration"] = dv
    np.savez_compressed(
        args.output / "observations.npz",
        time=knots,
        velocity=values,
        confidence=confidence,
        **extras,
        **evidence,
    )
    report = {
        "protocol": cfg,
        "environment": env,
        "partial": bool(args.max_seconds),
        "radar_seed_only": args.radar_seed_only,
        "cases": {},
        "source_input_sha256": old["input_sha256"],
        "source_velocity_sha256": source_velocity_digest,
        "source_offline_sha256": sha256(args.offline / "report.json"),
        "calibration": old["calibration"],
        "revision": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        or None,
        "working_tree_dirty": bool(
            subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout
        ),
        "quality_counts": {k: int(v.sum()) for k, v in evidence.items() if v.dtype == bool},
        "downweighted_fraction": float(np.mean(confidence < 1)),
        "imu_gap_max_s": float(np.diff(ti).max()),
    }
    if np.diff(ti).max() > cfg["maximum_imu_gap_s"]:
        raise ValueError("Raw IMU gaps need segment support")
    sources = [
        Path(__file__),
        args.config,
        Path("src/dsp_project/velocity_bridge.py"),
        Path("src/dsp_project/offline_velocity.py"),
        Path("src/dsp_project/inertial_velocity.py"),
    ]
    with ZipFile(args.output / "source_snapshot.zip", "x", compression=ZIP_DEFLATED) as z:
        for p in sources:
            z.write(p, str(p))
    report["source_sha256"] = {str(p): sha256(p) for p in sources}
    qweight = timestamp_weights(rt)[ids]
    trajectories = {}
    bridge_base = None
    for method in ["quality_adaptive"] if args.radar_seed_only else cfg["methods"]:
        bridge_events = []
        if method in [
            "moderate",
            "strong",
            "quality_moderate",
            "quality_strong",
            "quality_adaptive",
        ]:
            tau = 0.3 if "moderate" in method or method == "quality_adaptive" else 1.0
            w = qweight * confidence if "quality" in method else qweight
            scale = None
            if method == "quality_adaptive":
                tau_profile = 0.3 + 0.7 * (1 - (confidence[:-1] + confidence[1:]) / 2)
                scale = (tau_profile / tau) ** 2
            velocity, solver = smooth_velocity(
                knots,
                values,
                w,
                tau_s=tau,
                order=1,
                loss="huber",
                derivative_scale=scale,
                **cfg["smoothing"],
            )
            if method == "quality_adaptive":
                bridge_base = velocity.copy()
        else:
            if bridge_base is None:
                raise ValueError("Quality adaptive must precede bridge")
            velocity, bridge_events = bridge_velocity(
                knots,
                bridge_base,
                dv,
                confidence,
                cfg["bridge"],
                inertial=method != "linear_bridge",
            )
            if method == "inertial_lateral":
                velocity = lateral_regularization(velocity, qr, omega, confidence, cfg["lateral"])
            solver = {"kind": "finite_two_sided_bridge"}
        position = integrate_linear(knots, velocity, query)
        trajectories[method] = (query.copy(), position)
        np.savez_compressed(
            args.output / f"{method}.npz", time=query, position=position, velocity=velocity
        )
        report["cases"][method] = {
            "solver": solver,
            "intervals": bridge_events,
            "availability": len(query) / len(tq),
        }
        if method in ["moderate", "strong"] and not args.max_seconds:
            name = "accel_huber_0p3" if method == "moderate" else "accel_huber_1"
            with np.load(args.offline / f"nominal__{name}.npz") as z:
                np.testing.assert_array_equal(query, z["time"])
                np.testing.assert_allclose(position, z["position"], rtol=0, atol=1e-11)
    (args.output / "inference.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    if args.radar_seed_only:
        report["runtime_s"] = time.perf_counter() - tick
        (args.output / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        return
    # Reference and all scoring operations follow complete inference.
    tg, fix = load_export(args.sequence / "4_NAVIGATION/RTK_GPS.txt", 6)
    ref = geodetic_enu(fix)
    ir = np.array(old["calibration"]["T_imu_radar"])
    yaw = prev["fixed_scoring_yaw_rad"]
    local = {}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    events = report["cases"]["inertial_bridge"]["intervals"]
    for method, (t, p) in trajectories.items():
        metrics, aligned = evaluate_positions(
            t,
            p,
            Rotation.from_quat(baseq[: len(t)]),
            tg,
            ref,
            ir[:3, :3] @ [0, 0, 1],
            initial_yaw_rad=yaw,
        )
        metrics.update(horizontal_metrics(aligned))
        report["cases"][method]["metrics"] = metrics
        local[method] = []
        for event in events:
            if event["status"] != "bridged":
                continue
            left, right = event["start"], event["end"]
            finish = min(right + 5, t[-1], tg[-1] - 0.5)
            if left < t[0] or left < tg[0] + 0.5 or finish <= right:
                continue
            err = {}
            for label, end in [("bridge", right), ("recovery", finish)]:
                clock = [left, end]
                ep = np.column_stack([np.interp(clock, t, c) for c in p.T])
                rp = np.column_stack([np.interp(clock, tg, c) for c in ref.T])
                delta = Rotation.from_rotvec([0, 0, yaw]).apply(ep[1] - ep[0]) - (rp[1] - rp[0])
                err[label + "_xy_m"] = float(np.linalg.norm(delta[:2]))
            local[method].append(dict(start=left - t[0], end=right - t[0], **err))
        error = aligned["initial_aligned"] - aligned["reference"]
        axes[0].plot(
            aligned["time"] - t[0], np.linalg.norm(error[:, :2], axis=1), label=method, lw=0.8
        )
        axes[1].plot(
            t - t[0],
            np.linalg.norm(np.diff(p, axis=0), axis=1).tolist() + [0],
            label=method,
            lw=0.8,
        )
    report["local_interval_metrics"] = local
    axes[0].set(title="XY position error (fixed initial scoring yaw)", xlabel="Seconds", ylabel="m")
    axes[1].set(title="Position step magnitude", xlabel="Seconds", ylabel="m")
    for ax in axes:
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(args.output / "comparison.png", dpi=150)
    plt.close(fig)
    report["runtime_s"] = time.perf_counter() - tick
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Completed", args.output, report["runtime_s"], flush=True)


if __name__ == "__main__":
    main()
