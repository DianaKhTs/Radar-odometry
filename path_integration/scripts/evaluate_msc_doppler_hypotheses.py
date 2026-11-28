"""Bounded multistart Doppler hypotheses and matched offline reconstruction on MSC."""

import argparse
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
from dsp_project.doppler_hypotheses import hypothesis_evidence, select_temporal_hypotheses
from dsp_project.evaluation import evaluate_positions, horizontal_metrics
from dsp_project.gyro_calibration import integrate_gyro
from dsp_project.mscrad4r import geodetic_enu, load_export, load_raw_imu
from dsp_project.offline_velocity import integrate_linear, smooth_velocity, timestamp_weights
from dsp_project.pcd import read_pcd
from dsp_project.velocity import fit_ransac_velocity, fit_robust_velocity

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sequence", type=Path)
    ap.add_argument("--cascade", type=Path, required=True)
    ap.add_argument("--bridge", type=Path, required=True)
    ap.add_argument("--offline", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=Path("configs/msc_doppler_hypotheses.json"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--pilot", type=int)
    ap.add_argument(
        "--spatial-only",
        action="store_true",
        help="Use only the original and smoothed-prior Cauchy starts",
    )
    ap.add_argument("--candidates", type=Path, help="Replay a matching completed candidate archive")
    args = ap.parse_args()
    tick = time.perf_counter()
    cfg = json.loads(args.config.read_text())
    env = environment_report(args.sequence)
    if env["storage"]["free_bytes"] < env["storage"]["minimum_free_bytes"]:
        raise ValueError("Disk reserve")
    args.output.mkdir(parents=True, exist_ok=False)
    old = json.loads((args.cascade / "report.json").read_text())
    previous = json.loads((args.bridge / "report.json").read_text())
    for p, digest in old["input_sha256"].items():
        if sha256(Path(p)) != digest:
            raise ValueError(f"Changed source {p}")
    with np.load(args.bridge / "observations.npz") as z:
        t, y, c = z["time"], z["velocity"], z["confidence"]
        if not args.spatial_only:
            a = z["integrated_acceleration"]
    with np.load(args.bridge / "quality_adaptive.npz") as z:
        prior = z["velocity"]
        tq = z["time"]
    with np.load(args.cascade / "scan_velocities.npz") as z:
        rt, rv = z["radar_time"], z["cascade_velocity"]
    with np.load(args.cascade / "cascade.npz") as z:
        bt, bq = z["time"], z["quaternion_xyzw"]
    ids = np.searchsorted(rt, t)
    np.testing.assert_array_equal(rt[ids], t)
    ti, _, g = load_raw_imu(args.sequence / "4_NAVIGATION/IMU.txt")
    q = integrate_gyro(ti, g, np.zeros(3))
    first = np.searchsorted(ti, bt[0])
    q = (Rotation.from_quat(bq[0]) * q[first].inv()) * q
    qr = Slerp(ti - ti[0], q)(t - ti[0])
    omega = np.column_stack([np.interp(t, ti, x) for x in g.T])
    ir = np.array(old["calibration"]["T_imu_radar"])
    seeds = (qr.inv().apply(prior) + np.cross(omega, ir[:3, 3])) @ ir[:3, :3]
    target = np.zeros(len(t), bool)
    for stamp in t[c < 1]:
        target |= abs(t - stamp) <= cfg["neighborhood_pad_s"]
    if target.sum() > 800:
        raise ValueError("Target exceeds predeclared800-frame resource cap")
    processed = np.zeros(len(t), bool)
    candidate_count = 2 if args.spatial_only else 4
    velocities = np.full((len(t), candidate_count, 3), np.nan)
    native = np.full_like(velocities, np.nan)
    valid = np.zeros((len(t), candidate_count), bool)
    valid[:, 0] = True
    velocities[:, 0] = y
    native[:, 0] = rv[ids]
    fraction = np.zeros_like(valid, float)
    balanced = fraction.copy()
    cost = fraction.copy()
    condition = np.ones_like(fraction)
    evidence = {}
    reasons = {}
    converged = np.zeros_like(valid)
    converged[:, 0] = True
    binding = {
        "config_sha256": sha256(args.config),
        **({"spatial_only": True} if args.spatial_only else {}),
        "source_bridge_sha256": sha256(args.bridge / "observations.npz"),
        "source_velocity_sha256": sha256(args.cascade / "scan_velocities.npz"),
    }
    report = {
        "protocol": cfg,
        "environment": env,
        "binding": binding,
        "source_input_sha256": old["input_sha256"],
        "target_frames": int(target.sum()),
        "pilot": args.pilot,
        "candidate_labels": ["original", "temporal_seed", "ransac_seed", "far_seed"][
            :candidate_count
        ],
        "revision": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        or None,
        "working_tree_dirty": bool(
            subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout
        ),
    }
    sources = [
        Path(__file__),
        args.config,
        Path("src/dsp_project/doppler_hypotheses.py"),
        Path("src/dsp_project/velocity.py"),
        Path("src/dsp_project/offline_velocity.py"),
    ]
    with ZipFile(args.output / "source_snapshot.zip", "x", compression=ZIP_DEFLATED) as z:
        for p in sources:
            z.write(p, str(p))
    report["source_sha256"] = {str(p): sha256(p) for p in sources}

    def checkpoint():
        np.savez_compressed(
            args.output / "candidates.npz",
            time=t,
            native=native,
            world=velocities,
            valid=valid,
            fraction=fraction,
            balanced=balanced,
            cost=cost,
            condition=condition,
            converged=converged,
            processed=processed,
            target=target,
            binding_json=json.dumps(binding, sort_keys=True),
        )
        (args.output / "candidate_evidence.json").write_text(
            json.dumps({"frames": evidence, "failures": reasons}, indent=2) + "\n"
        )

    if args.candidates:
        with np.load(args.candidates, allow_pickle=False) as z:
            if json.loads(z["binding_json"].item()) != binding:
                raise ValueError("Candidate source/config mismatch")
            np.testing.assert_array_equal(z["time"], t)
            native, velocities, valid, fraction, balanced, cost, condition, converged, processed = (
                z[k].copy()
                for k in [
                    "native",
                    "world",
                    "valid",
                    "fraction",
                    "balanced",
                    "cost",
                    "condition",
                    "converged",
                    "processed",
                ]
            )
        if not processed[target].all():
            raise ValueError("Incomplete candidate cache")
        checkpoint()
    else:
        selected = np.flatnonzero(target)
        if args.pilot:
            selected = selected[: args.pilot]
        for number, i in enumerate(selected):
            cloud = read_pcd(args.sequence / "3_RADAR/PCD" / f"{ids[i]:06d}.pcd")
            xyz = np.column_stack([cloud[k] for k in "xyz"])
            d = cloud["doppler"].astype(float)
            base = hypothesis_evidence(xyz, d, native[i, 0], cfg)
            frame = {"original": base}
            for key, arr in [
                ("fraction", fraction),
                ("balanced_fraction", balanced),
                ("cauchy_mean_cost", cost),
                ("condition", condition),
            ]:
                arr[i, 0] = base[key]
            for k in range(1, candidate_count):
                label = report["candidate_labels"][k]
                try:
                    seed = seeds[i].copy()
                    if k == 2:
                        seed = fit_ransac_velocity(
                            xyz,
                            d,
                            rng=np.random.default_rng(cfg["seed"] + int(ids[i])),
                            threshold=cfg["ransac_threshold_m_s"],
                            trials=cfg["ransac_trials"],
                        ).velocity
                    elif k == 3:
                        far = np.linalg.norm(xyz, axis=1) >= cfg["far_range_m"]
                        if far.sum() < cfg["minimum_far_points"]:
                            raise ValueError("Insufficient far seed points")
                        seed, _, _ = fit_robust_velocity(
                            xyz[far],
                            d[far],
                            loss_scale=cfg["cauchy_scale_m_s"],
                            max_iterations=cfg["seed_iterations"],
                            tolerance=cfg["tolerance"],
                        )
                        seed = seed.velocity
                    fit, success, iterations = fit_robust_velocity(
                        xyz,
                        d,
                        loss_scale=cfg["cauchy_scale_m_s"],
                        max_iterations=cfg["maximum_iterations"],
                        tolerance=cfg["tolerance"],
                        initial_velocity=seed,
                    )
                    native[i, k] = fit.velocity
                    velocities[i, k] = qr[i].apply(
                        ir[:3, :3] @ fit.velocity - np.cross(omega[i], ir[:3, 3])
                    )
                    item = hypothesis_evidence(xyz, d, fit.velocity, cfg)
                    separation = min(
                        np.linalg.norm(fit.velocity - native[i, j])
                        for j in np.flatnonzero(valid[i])
                    )
                    valid[i, k] = (
                        success
                        and item["admissible"]
                        and separation >= cfg["minimum_candidate_separation_m_s"]
                    )
                    converged[i, k] = success
                    frame[label] = dict(
                        item,
                        converged=success,
                        iterations=iterations,
                        separation_m_s=float(separation),
                        retained=bool(valid[i, k]),
                        velocity=fit.velocity.tolist(),
                    )
                    for key, arr in [
                        ("fraction", fraction),
                        ("balanced_fraction", balanced),
                        ("cauchy_mean_cost", cost),
                        ("condition", condition),
                    ]:
                        arr[i, k] = item[key]
                except ValueError as err:
                    reasons[str(err)] = reasons.get(str(err), 0) + 1
                    frame[label] = {"failure": str(err)}
            evidence[str(int(ids[i]))] = frame
            processed[i] = True
            if number % 25 == 0:
                checkpoint()
                print("hypotheses", number, "/", len(selected), flush=True)
        checkpoint()
    if args.pilot:
        report["runtime_s"] = time.perf_counter() - tick
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print("Pilot complete", flush=True)
        return
    if not processed[target].all():
        raise ValueError("Unprocessed target observations")
    if args.spatial_only:
        choice = np.argmax(np.where(valid, balanced, -np.inf), axis=1)
        np.savez_compressed(
            args.output / "spatial_support.npz",
            time=tq,
            choice=choice,
            selected_world_velocity=velocities[np.arange(len(t)), choice],
        )
        report["cases"] = {"spatial_support": {"changed_frames": int(np.count_nonzero(choice))}}
        report["runtime_s"] = time.perf_counter() - tick
        (args.output / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        return
    # Outside weak contexts baseline is the only available hypothesis.
    unary = (
        -2 * np.log(np.maximum(balanced, 0.01))
        + cfg["cost_weight"] * cost
        + cfg["geometry_weight"] * np.log(np.maximum(condition, 1))
    )
    unary[~target, 0] = 0
    choices = {
        "control": np.zeros(len(t), int),
        "minimum_cost": np.argmin(np.where(valid, cost, np.inf), axis=1),
        "spatial_support": np.argmax(np.where(valid, balanced, -np.inf), axis=1),
    }
    choices["temporal_spatial"], dp = select_temporal_hypotheses(
        t, velocities, valid, unary, a, cfg
    )
    report["selection_energy"] = dp
    report["cases"] = {}
    sigma = previous["protocol"]["smoothing"]
    w = timestamp_weights(rt)[ids] * c
    profile = 0.3 + 0.7 * (1 - (c[:-1] + c[1:]) / 2)
    for label, choice in choices.items():
        selected = velocities[np.arange(len(t)), choice]
        smoothed, solver = smooth_velocity(
            t,
            selected,
            w,
            tau_s=0.3,
            order=1,
            loss="huber",
            derivative_scale=(profile / 0.3) ** 2,
            **sigma,
        )
        position = integrate_linear(t, smoothed, tq)
        np.savez_compressed(
            args.output / f"{label}.npz",
            time=tq,
            position=position,
            velocity=smoothed,
            choice=choice,
            selected_world_velocity=selected,
        )
        report["cases"][label] = {"changed_frames": int(np.sum(choice != 0)), "solver": solver}
        if label == "control":
            with np.load(args.bridge / "quality_adaptive.npz") as z:
                np.testing.assert_array_equal(position, z["position"])
    (args.output / "inference.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    tg, fix = load_export(args.sequence / "4_NAVIGATION/RTK_GPS.txt", 6)
    ref = geodetic_enu(fix)
    yaw = json.loads((args.offline / "report.json").read_text())["fixed_scoring_yaw_rad"]
    rz = Rotation.from_rotvec([0, 0, yaw])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for label in choices:
        with np.load(args.output / f"{label}.npz") as z:
            p = z["position"]
        metrics, aligned = evaluate_positions(
            tq,
            p,
            Rotation.from_quat(bq[: len(tq)]),
            tg,
            ref,
            ir[:3, :3] @ [0, 0, 1],
            initial_yaw_rad=yaw,
        )
        metrics.update(horizontal_metrics(aligned))
        report["cases"][label]["metrics"] = metrics
        block = []
        for interval in previous["cases"]["inertial_bridge"]["intervals"]:
            left, right = interval["start"], interval["end"]
            end = min(right + 5, tq[-1], tg[-1] - 0.5)
            if left < tq[0] or left < tg[0] + 0.5 or end <= right:
                continue
            row = {"start_s": left - tq[0], "end_s": right - tq[0]}
            for name, finish in [("block", right), ("recovery", end)]:
                clock = np.array([left, finish])
                pp = np.column_stack([np.interp(clock, tq, x) for x in p.T])
                gg = np.column_stack([np.interp(clock, tg, x) for x in ref.T])
                row[name + "_xy_error_m"] = float(
                    np.linalg.norm((rz.apply(pp[1] - pp[0]) - (gg[1] - gg[0]))[:2])
                )
            block.append(row)
        report["cases"][label]["blocks"] = block
        error = aligned["initial_aligned"] - aligned["reference"]
        axes[0].plot(aligned["time"] - tq[0], np.linalg.norm(error[:, :2], axis=1), label=label)
        axes[1].plot(
            t - tq[0],
            np.linalg.norm(velocities[np.arange(len(t)), choices[label], :2], axis=1),
            label=label,
            lw=0.7,
        )
    for ax, title, ylabel in zip(
        axes, ["Matched XY error", "Selected XY velocity"], ["m", "m/s"], strict=True
    ):
        ax.set(title=title, xlabel="Seconds after initialization", ylabel=ylabel)
        ax.legend()
    fig.tight_layout()
    fig.savefig(args.output / "comparison.png", dpi=150)
    plt.close(fig)
    report["runtime_s"] = time.perf_counter() - tick
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Completed", args.output, report["runtime_s"], flush=True)


if __name__ == "__main__":
    main()
