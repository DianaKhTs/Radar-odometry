"""Matched MSC moving-start development comparisons, with position-only RTK scoring."""

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
import numpy as np
from scipy.spatial.transform import Rotation

from dsp_project.audit import sha256
from dsp_project.cli import environment_report
from dsp_project.evaluation import evaluate_positions
from dsp_project.fusion_experiment import filter_stream
from dsp_project.mscrad4r import (
    geodetic_enu,
    load_calibration,
    load_export,
    load_raw_imu,
    moving_initialization,
    velocity_covariance,
)
from dsp_project.pcd import read_pcd
from dsp_project.radar_odometry import radar_only_trajectory
from dsp_project.tilt_aiding import gravity_observations
from dsp_project.trajectory import reconstruct
from dsp_project.velocity import fit_ransac_velocity, fit_robust_velocity, fit_velocity

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def velocity_streams(root, rt, config, output):
    names = ["ols", "wls_snr_assumed", "cauchy", "welsch"] + [
        f"ransac_{seed}" for seed in config["ransac_seeds"]
    ]
    streams = {name: [] for name in names}
    valid = {name: [] for name in names}
    rngs = {seed: np.random.default_rng(seed) for seed in config["ransac_seeds"]}
    covariance = []
    rows = []
    sources = {}
    began = time.perf_counter()
    for i, stamp in enumerate(rt):
        path = root / "3_RADAR/PCD" / f"{i:06d}.pcd"
        sources[str(path)] = sha256(path)
        c = read_pcd(path)
        xyz = np.column_stack([c[x] for x in "xyz"])
        doppler = c["doppler"]
        if not np.isfinite(xyz).all() or not np.isfinite(doppler).all():
            raise ValueError(f"Nonfinite raw radar scan: {path}")
        snr = config["wls_snr"]
        sigma = config["covariance"]["doppler_std_m_s"] * np.clip(
            10 ** ((snr["reference_db"] - c["power"]) / 20), *snr["sigma_multiplier_clip"]
        )
        for name in names:
            tick = time.perf_counter()
            ok = True
            iterations = 1
            if name in ["ols", "wls_snr_assumed"]:
                fit = fit_velocity(xyz, doppler, sigma if name == "wls_snr_assumed" else None)
            elif name in ["cauchy", "welsch"]:
                fit, ok, iterations = fit_robust_velocity(
                    xyz,
                    doppler,
                    loss_scale=config["cauchy_scale_m_s"],
                    loss=name,
                    max_iterations=config["max_irls_iterations"],
                )
            else:
                seed = int(name.split("_")[-1])
                fit = fit_ransac_velocity(
                    xyz,
                    doppler,
                    rng=rngs[seed],
                    threshold=config["ransac_threshold_m_s"],
                    trials=config["ransac_trials"],
                )
                iterations = config["ransac_trials"]
            streams[name].append(fit.velocity)
            valid[name].append(ok)
            rows.append(
                {
                    "index": i,
                    "time": float(stamp),
                    "method": name,
                    "status": "ok" if ok else "nonconverged",
                    **dict(zip(["vx", "vy", "vz"], fit.velocity.tolist(), strict=True)),
                    "condition": fit.condition,
                    "iterations": iterations,
                    "runtime_s": time.perf_counter() - tick,
                }
            )
            if name == "cauchy":
                if not ok:
                    raise ValueError("Common bootstrap requires converged Cauchy scans")
                covariance.append(velocity_covariance(xyz, fit.velocity, fit.residuals, config))
        if i % 250 == 0:
            print(f"Velocity extraction {i + 1}/{len(rt)}", flush=True)
    with (output / "velocity.csv").open("x") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    covariance = np.array(covariance)
    np.savez_compressed(output / "velocity_covariance.npz", time=rt, covariance=covariance)
    return (
        {k: np.array(v) for k, v in streams.items()},
        {k: np.array(v) for k, v in valid.items()},
        covariance,
        sources,
        time.perf_counter() - began,
    )


def eskf_variants(cfg):
    base = np.repeat(
        [
            cfg["snail_noise"][k]
            for k in ["accel_density", "gyro_density", "gyro_bias_rw", "accel_bias_rw"]
        ],
        3,
    )
    variants = {}
    sweep = cfg["noise_sweeps"]
    for factor in sweep["all_multipliers"]:
        variants[f"eskf_snail_all{factor}"] = {"noise": base * factor}
    for group, i in [("accel", 0), ("gyro", 1)]:
        for factor in sweep["individual_white_multipliers"]:
            noise = base.copy()
            noise[3 * i : 3 * i + 3] *= factor
            variants[f"eskf_snail_{group}{factor}"] = {"noise": noise}
    for factor in sweep["all10_bias_multipliers"]:
        noise = base * 10
        noise[6:] = base[6:] * factor
        variants[f"eskf_white10_bias{factor}"] = {"noise": noise}
    for spacing in sweep["update_spacing_s"]:
        variants[f"eskf_snail_all10_spacing{spacing}"] = {"noise": base * 10, "spacing": spacing}
    for factor in [1, 3, 10]:
        variants[f"eskf_kalibr_all{factor}"] = {"noise": np.repeat(cfg["kalibr_noise"], 3) * factor}
    return variants


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sequence", type=Path)
    ap.add_argument("--config", type=Path, default=Path("configs/msc_evaluation.json"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--max-scans", type=int)
    ap.add_argument("--outages", action="store_true")
    args = ap.parse_args()
    began = time.perf_counter()
    root = args.sequence
    cfg = json.loads(args.config.read_text())
    env = environment_report(root)
    if env["storage"]["free_bytes"] < env["storage"]["minimum_free_bytes"]:
        raise ValueError("Storage reserve")
    rt, _ = load_export(root / "3_RADAR/timestamp_radar.txt", 3)
    if args.max_scans:
        rt = rt[: args.max_scans]
    ti, accel, gyro = load_raw_imu(root / "4_NAVIGATION/IMU.txt")
    ir, calibration = load_calibration(root / "5_CALIBRATION_URBAN")
    args.output.mkdir(parents=True, exist_ok=False)
    sources = [
        Path(__file__),
        *Path("src/dsp_project").glob("*.py"),
        args.config,
        Path("uv.lock"),
        Path("pyproject.toml"),
    ]
    with ZipFile(args.output / "source_snapshot.zip", "x", compression=ZIP_DEFLATED) as z:
        for path in sources:
            z.write(path, str(path.resolve().relative_to(Path.cwd())))
    meta = [
        root / "4_NAVIGATION/IMU.txt",
        root / "3_RADAR/timestamp_radar.txt",
        *sorted((root / "5_CALIBRATION_URBAN").glob("*.txt")),
    ]
    report = {
        "protocol": cfg,
        "protocol_sha256": sha256(args.config),
        "environment": env,
        "calibration": calibration,
        "revision": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        or None,
        "working_tree_dirty": bool(
            subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout
        ),
        "source_sha256": {str(p): sha256(p) for p in sources},
        "input_sha256": {str(p): sha256(p) for p in meta},
        "partial": bool(args.max_scans),
        "cases": {},
        "excluded": cfg["excluded"],
    }
    (args.output / "frozen_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    streams, valid, cov, hashes, elapsed = velocity_streams(root, rt, cfg, args.output)
    report["input_sha256"].update(hashes)
    report["velocity_runtime_s"] = elapsed
    k, initial, iv, prior, gcov, init = moving_initialization(
        ti, accel, gyro, rt, streams["cauchy"], cov, ir, cfg
    )
    report["initialization"] = init
    use = (ti >= ti[k]) & (ti <= rt[-1])
    t = ti[use]
    a = accel[use]
    g = gyro[use]
    zero = np.zeros(3)
    variants = eskf_variants(cfg)
    report["eskf_variants"] = {
        name: {**v, "noise": v["noise"].tolist()} for name, v in variants.items()
    }

    def execute(name, method, mask=None, stress=False, outage=None):
        tick = time.perf_counter()
        keep = np.ones(len(rt), bool) if mask is None else mask.copy()
        arrays = {}
        diagnostics = {}
        kwargs = {}
        method_velocity = streams.get(method, streams["cauchy"])
        try:
            if method in variants:
                v = variants[method]
                p, r, diagnostics = filter_stream(
                    t,
                    a,
                    g,
                    rt[keep],
                    streams["cauchy"][keep],
                    cov[keep],
                    initial,
                    zero,
                    zero,
                    ir,
                    v["noise"],
                    gcov,
                    cfg["snail_noise"]["nis_gate"],
                    min_update_interval=v.get("spacing", 0.0),
                    initial_covariance=prior,
                    initial_velocity=iv,
                )
                updates = diagnostics.pop("updates")
                arrays["bias_history"] = diagnostics.pop("bias_history")
                arrays["update_nis"] = np.array([u["nis"] for u in updates])
                arrays["update_accepted"] = np.array([u["accepted"] for u in updates])
                diagnostics["update_count"] = len(updates)
                diagnostics["accepted_count"] = sum(u["accepted"] for u in updates)
                diagnostics["nis_p50_p95"] = np.percentile(arrays["update_nis"], [50, 95]).tolist()
                support = np.ones(len(t), bool)
            elif method == "radar_icp":
                bi = np.eye(4)
                bi[:3, :3] = initial.as_matrix()
                br = bi @ ir
                selected = np.flatnonzero(
                    (rt >= rt[np.searchsorted(rt, ti[k], side="right") - 1]) & (rt <= rt[-1])
                )
                p, r, events = radar_only_trajectory(
                    root / "3_RADAR/PCD",
                    [f"{i:06d}" for i in selected],
                    streams["cauchy"][selected],
                    br,
                    bi,
                    t,
                    scan_times=rt[selected],
                )
                diagnostics = {
                    "icp_scans": len(events),
                    "converged_scans": sum(e["converged"] for e in events),
                    "events": events,
                    "label": "radar-only ongoing motion; shares radar/IMU bootstrap",
                }
                support = np.ones(len(t), bool)
            else:
                obs = None
                if method.startswith("compensated"):
                    obs, events = gravity_observations(
                        ti,
                        accel,
                        gyro,
                        zero,
                        zero,
                        rt[keep],
                        streams["cauchy"][keep],
                        cov[keep],
                        ir,
                        cfg["tilt"],
                        minimum_window_start=t[0],
                    )
                    if outage:
                        for e in events:
                            if e["accepted"]:
                                assert (
                                    e["window_end"] < outage["start"]
                                    or e["window_start"] >= outage["end"]
                                )
                    obs = obs[use]
                    diagnostics = {
                        "tilt_decisions": events,
                        "tilt_updates": int(np.isfinite(obs[:, 0]).sum()),
                    }
                if method == "imu_propagation":
                    kwargs["initial_velocity"] = iv
                else:
                    if method in valid:
                        keep &= valid[method]
                    kwargs.update(
                        radar_time=rt[keep],
                        radar_velocity=method_velocity[keep],
                        imu_from_radar=ir,
                        max_radar_age=cfg["stress_age_s"] if stress else cfg["max_radar_age_s"],
                    )
                    if method == "compensated_coast":
                        kwargs["inertial_coast_after_s"] = cfg["max_radar_age_s"]
                p, r, age = reconstruct(
                    t,
                    a,
                    g,
                    initial,
                    zero,
                    zero,
                    tilt_measurements=obs,
                    tilt_gain=cfg["tilt"]["tilt_gain"],
                    max_tilt_correction_deg=cfg["tilt"]["max_correction_deg"],
                    **kwargs,
                )
                arrays["radar_age"] = age
                support = (
                    (age <= cfg["max_radar_age_s"])
                    if method not in ["imu_propagation", "compensated_coast"]
                    else np.ones(len(t), bool)
                )
                diagnostics["stress_extended_hold"] = bool(
                    stress and method not in ["imu_propagation", "compensated_coast"]
                )
            if not np.isfinite(p).all():
                raise ValueError("Nonfinite trajectory")
            arrays["operational_support"] = support
            np.savez_compressed(
                args.output / f"{name}.npz",
                time=t,
                position=p,
                quaternion_xyzw=r.as_quat(),
                **arrays,
            )
            record = {
                "method": method,
                "status": "ok",
                "diagnostics": diagnostics,
                "runtime_s": time.perf_counter() - tick,
                "age_supported_fraction": float(support.mean()),
            }
        except ValueError as error:
            record = {
                "method": method,
                "status": "failed",
                "reason": str(error),
                "runtime_s": time.perf_counter() - tick,
            }
        if outage:
            record["outage"] = outage
        report["cases"][name] = record
        (args.output / "inference_checkpoint.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        print(name, record["status"], round(record["runtime_s"], 2), "s", flush=True)

    for name in [
        *streams,
        "imu_propagation",
        "compensated",
        "compensated_coast",
        "radar_icp",
        *variants,
    ]:
        execute(name, name)
    if args.outages:
        moving = np.flatnonzero(
            (np.linalg.norm(streams["cauchy"], axis=1) > 1) & (rt > t[0] + 2) & (rt < t[-1] - 10)
        )
        for i, q in enumerate(cfg["outages"]["moving_quantiles"]):
            start = float(rt[moving[int(q * (len(moving) - 1))]])
            for duration in cfg["outages"]["durations_s"]:
                end = start + duration
                mask = ~((rt >= start) & (rt < end))
                outage = {"start": start, "end": end}
                for method in ["cauchy", "compensated", "compensated_coast", "eskf_snail_all10"]:
                    execute(f"drop{i}_{duration:g}s_{method}", method, mask, True, outage)
    # References are loaded only after all non-oracle outputs/checkpoints are saved.
    reference_path = root / "4_NAVIGATION/RTK_GPS.txt"
    gt_time, fix = load_export(reference_path, 6)
    report["input_sha256"][str(reference_path)] = sha256(reference_path)
    # WGS84 geodetic to local ENU, using the first fix solely as evaluation origin.
    ref = geodetic_enu(fix)
    forward = ir[:3, :3] @ np.array([0.0, 0, 1])
    for name, record in report["cases"].items():
        if record["status"] != "ok":
            continue
        with np.load(args.output / f"{name}.npz") as z:
            p = z["position"]
            r = Rotation.from_quat(z["quaternion_xyzw"])
        metrics, aligned = evaluate_positions(
            t,
            p,
            r,
            gt_time,
            ref,
            forward,
            cfg["evaluation"]["initial_alignment_s"],
            cfg["evaluation"]["course_proxy_min_speed_m_s"],
        )
        record["metrics"] = metrics
        if "outage" in record:
            with np.load(args.output / f"{record['method']}.npz") as z:
                full = z["position"]
            start, end = record["outage"].values()
            window = (t >= start) & (t <= end + 5)
            record["outage_metrics"] = {
                "final_deviation_from_unmasked_m": float(np.linalg.norm(p[-1] - full[-1])),
                "max_deviation_outage_recovery_m": float(
                    np.linalg.norm(p[window] - full[window], axis=1).max()
                ),
            }
        if name in [
            "cauchy",
            "compensated",
            "eskf_snail_all10",
            "eskf_kalibr_all1",
            "radar_icp",
            "imu_propagation",
        ]:
            np.savez_compressed(args.output / f"{name}_evaluation.npz", **aligned)
    report["runtime_s"] = time.perf_counter() - began
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    summarize(args.output, report)


def summarize(output, report):
    rows = [
        "# MSC Urban A0 moving-start development comparison",
        "",
        "Position metrics use RTK antenna positions with unknown antenna–IMU lever arm "
        "and unknown fix quality. "
        "All methods share a five-second radar/raw-IMU bootstrap; biases start at zero. "
        "No GNSS or AHRS is used in inference. Course error is a moving travel-direction "
        "proxy, not attitude GT. "
        "SE3 and yaw-only fits use no scale correction. Local increments use one "
        "initial-2-s yaw gauge, "
        "not independently aligned segments. This is not frozen SNAIL transfer.",
        "",
        "| Method | Status | Yaw ATE m | SE3 ATE m | Increment 1/10 s m | "
        "Endpoint m | Final z m | Course proxy deg |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, c in report["cases"].items():
        if "outage" in c:
            continue
        if c["status"] != "ok":
            rows.append(f"| {name} | failed: {c['reason']} | — | — | — | — | — | — |")
            continue
        m = c["metrics"]
        inc = m["position_increment_rmse_m"]
        rows.append(
            f"| {name} | ok | {m['ate_yaw_translation_rmse_m']:.3f} | {m['ate_se3_rmse_m']:.3f} | "
            f"{inc['1']:.3f}/{inc['10']:.3f} | {m['endpoint_error_m']:.3f} | "
            f"{m['endpoint_vertical_error_m']:+.3f} | {m['travel_course_proxy_rmse_deg']:.3f} |"
        )
    (output / "summary.md").write_text("\n".join(rows) + "\n")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
    for name in ["cauchy", "compensated", "eskf_snail_all10", "eskf_kalibr_all1", "radar_icp"]:
        path = output / f"{name}_evaluation.npz"
        if not path.exists():
            continue
        with np.load(path) as z:
            p = z["initial_aligned"]
            gt = z["reference"]
            clock = z["time"] - z["time"][0]
            axes[0].plot(p[:, 0] - gt[0, 0], p[:, 1] - gt[0, 1], label=name)
            axes[1].plot(clock, p[:, 2] - gt[:, 2], label=name)
            axes[2].plot(clock, np.linalg.norm(p[:, :2] - gt[:, :2], axis=1), label=name)
    axes[0].plot(gt[:, 0] - gt[0, 0], gt[:, 1] - gt[0, 1], "k--", label="RTK position proxy")
    axes[0].set(xlabel="East displacement (m)", ylabel="North displacement (m)")
    axes[0].axis("equal")
    axes[0].legend(fontsize=7)
    axes[1].set(xlabel="Elapsed time (s)", ylabel="Height difference from RTK (m)")
    axes[2].set(xlabel="Elapsed time (s)", ylabel="Horizontal position difference (m)")
    fig.savefig(output / "comparison.png", dpi=150)


if __name__ == "__main__":
    main()
