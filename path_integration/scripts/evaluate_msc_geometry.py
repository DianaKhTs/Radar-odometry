"""Geometry-aware causal velocity priors and conditional finite vehicle constraints.

All variants share the frozen baseline initialization and raw-gyro orientation.
Vehicle frame/point are declared hypotheses; no global vertical-velocity clamp.
"""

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
from dsp_project.evaluation import evaluate_positions
from dsp_project.geometry_velocity import (
    correlated_doppler_covariance,
    fuse_velocity,
    temporal_velocity_prior,
    transverse_prior,
)
from dsp_project.gyro_calibration import integrate_gyro
from dsp_project.mscrad4r import (
    geodetic_enu,
    load_calibration,
    load_export,
    load_raw_imu,
    moving_initialization,
    velocity_covariance,
)
from dsp_project.pcd import read_pcd
from dsp_project.trajectory import reconstruct

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sequence", type=Path)
    ap.add_argument("--config", type=Path, default=Path("configs/msc_geometry_study.json"))
    ap.add_argument("--baseline", type=Path, default=Path("configs/msc_radar_imu_candidate.json"))
    ap.add_argument("--models", type=Path, default=Path("results/20261116-msc-models-01"))
    ap.add_argument("--max-scans", type=int)
    ap.add_argument("--outages", action="store_true")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    began = time.perf_counter()
    cfg = json.loads(args.config.read_text())
    base = json.loads(args.baseline.read_text())["base"]
    env = environment_report(args.sequence)
    if env["storage"]["free_bytes"] < env["storage"]["minimum_free_bytes"]:
        raise ValueError("Storage reserve")
    old = json.loads((args.models / "report.json").read_text())
    for key in ["covariance", "cauchy_scale_m_s", "max_irls_iterations"]:
        if base[key] != old["protocol"][key]:
            raise ValueError("Incompatible baseline velocity model")
    with (args.models / "velocity.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["method"] == "cauchy"]
    if any(r["status"] != "ok" for r in rows):
        raise ValueError("Converged radar stream required")
    rt = np.array([float(r["time"]) for r in rows])
    rv = np.array([[float(r[k]) for k in ["vx", "vy", "vz"]] for r in rows])
    with np.load(args.models / "velocity_covariance.npz") as z:
        np.testing.assert_array_equal(rt, z["time"])
        cov = z["covariance"].copy()
    if args.max_scans is not None:
        if args.max_scans < 200:
            raise ValueError("At least 200 scans for smoke")
        rt, rv, cov = rt[: args.max_scans], rv[: args.max_scans], cov[: args.max_scans]
    ti, a, g = load_raw_imu(args.sequence / "4_NAVIGATION/IMU.txt")
    ir, cal = load_calibration(args.sequence / "5_CALIBRATION_URBAN")
    zero = np.zeros(3)
    k, initial, _, _, _, init = moving_initialization(ti, a, g, rt, rv, cov, ir, base)
    use = (ti >= ti[k]) & (ti <= rt[-1])
    t = ti[use]
    rot = Slerp(ti - ti[0], integrate_gyro(ti, g, zero))(rt - ti[0])
    omega = np.column_stack([np.interp(rt, ti, c) for c in g.T])
    gyro_density = base["kalibr_noise"][1]
    gyro_cov = np.eye(3) * gyro_density**2 / np.median(np.diff(ti[: k + 1]))
    args.output.mkdir(parents=True, exist_ok=False)
    sources = [
        Path(__file__),
        *Path("src/dsp_project").glob("*.py"),
        args.config,
        args.baseline,
        Path("uv.lock"),
    ]
    with ZipFile(args.output / "source_snapshot.zip", "x", compression=ZIP_DEFLATED) as z:
        for p in sources:
            z.write(p, str(p))
    report = {
        "protocol": cfg,
        "baseline": base,
        "initialization": init,
        "calibration": cal,
        "environment": env,
        "protocol_sha256": sha256(args.config),
        "baseline_sha256": sha256(args.baseline),
        "source_sha256": {str(p): sha256(p) for p in sources},
        "input_sha256": {},
        "cache_sha256": {
            str(args.models / p): sha256(args.models / p)
            for p in ["report.json", "velocity.csv", "velocity_covariance.npz"]
        },
        "revision": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        or None,
        "working_tree_dirty": bool(
            subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout
        ),
        "partial": args.max_scans is not None,
        "cases": {},
    }
    for p in [
        args.sequence / "4_NAVIGATION/IMU.txt",
        args.sequence / "3_RADAR/timestamp_radar.txt",
        *sorted((args.sequence / "5_CALIBRATION_URBAN").glob("*.txt")),
    ]:
        report["input_sha256"][str(p)] = sha256(p)
        if report["input_sha256"][str(p)] != old["input_sha256"][str(p)]:
            raise ValueError("Changed input")
    (args.output / "frozen_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    shared = []
    geometry = []
    cov_regressions = []
    for j in range(len(rt)):
        path = args.sequence / "3_RADAR/PCD" / f"{j:06d}.pcd"
        digest = sha256(path)
        if digest != old["input_sha256"][str(path)]:
            raise ValueError("Changed radar scan")
        report["input_sha256"][str(path)] = digest
        c = read_pcd(path)
        xyz_native = np.column_stack([c[s] for s in "xyz"])
        xyz = xyz_native.astype(float)
        ray = xyz / np.linalg.norm(xyz, axis=1)[:, None]
        residual = c["doppler"] + ray @ rv[j]
        weights = 1 / (1 + (residual / base["cauchy_scale_m_s"]) ** 2)
        flu = ray @ np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0.0]])
        az = np.arctan2(flu[:, 1], flu[:, 0])
        el = np.rad2deg(np.arcsin(np.clip(flu[:, 2], -1, 1)))
        azbin = np.minimum(
            (cfg["angular_tiles"]["azimuth_count"] * (az + np.pi) / (2 * np.pi)).astype(int),
            cfg["angular_tiles"]["azimuth_count"] - 1,
        )
        elbin = np.digitize(el, cfg["angular_tiles"]["elevation_boundaries_deg"][1:-1])
        groups = 4 * azbin + elbin
        shared.append(correlated_doppler_covariance(xyz, weights, groups, 1.0))
        _, s, vt = np.linalg.svd(ray * np.sqrt(weights[:, None]), full_matrices=False)
        geometry.append(
            {
                "time": float(rt[j]),
                "condition": float(s[0] / s[-1]),
                "weak_native_axis": vt[-1].tolist(),
                "normalized_singular_values": (s / np.sqrt(weights.sum())).tolist(),
                "tiles": int(len(np.unique(groups))),
            }
        )
        if j in [0, 100, len(rt) - 1]:
            diff = float(abs(velocity_covariance(xyz_native, rv[j], residual, base) - cov[j]).max())
            cov_regressions.append(diff)
            if diff > 1e-12:
                raise ValueError("Conditional covariance regression")
    shared = np.array(shared)
    report["geometry"] = geometry
    report["conditional_covariance_regression_max"] = max(cov_regressions)
    (args.output / "geometry_checkpoint.json").write_text(json.dumps(report, indent=2) + "\n")

    def execute(case, mask, label, outage=None):
        indices = np.flatnonzero(mask)
        velocity = []
        post = []
        influence = []
        reset = []
        frame = Rotation.from_euler(
            "xyz", case.get("frame_euler_xyz_deg", [0, 0, 0]), degrees=True
        ).as_matrix()
        point = np.array(case.get("point_imu_m", cfg["vehicle_prior"]["point_imu_m"]))
        tile_std = case["tile_std_m_s"]
        c_all = cov + shared * tile_std**2
        for pos, j in enumerate(indices):
            vnew = rv[j].copy()
            cnew = c_all[j]
            gain = 0.0
            did_reset = False
            if case["kind"] == "temporal":
                if pos == 0 or rt[j] - rt[indices[pos - 1]] > cfg["temporal"]["max_gap_s"]:
                    did_reset = True
                else:
                    prev = indices[pos - 1]
                    dt = rt[j] - rt[prev]
                    lo = max(0, np.searchsorted(ti, rt[prev]) - 1)
                    hi = np.searchsorted(ti, rt[j]) + 1
                    if np.any(np.diff(ti[lo:hi]) > 0.03):
                        did_reset = True
                    else:
                        d = (rot[j].inv() * rot[prev]).as_matrix()
                        pred, pc = temporal_velocity_prior(
                            rv[prev],
                            c_all[prev],
                            ir,
                            d,
                            omega[prev],
                            omega[j],
                            dt,
                            cfg["temporal"]["accel_std_m_s2"],
                        )
                        noise = gyro_density**2 * dt * np.dot(pred, pred) + 2 * np.trace(
                            gyro_cov
                        ) * np.dot(ir[:3, 3], ir[:3, 3])
                        pc += np.eye(3) * noise
                        vnew, cnew, kg = fuse_velocity(rv[j], cnew, np.eye(3), pred, pc)
                        gain = float(np.trace(kg) / 3)
            elif case["kind"] in ["normal", "transverse"]:
                axes = [2] if case["kind"] == "normal" else [1, 2]
                h, target, r = transverse_prior(
                    ir,
                    frame,
                    point,
                    omega[j],
                    gyro_cov,
                    np.linalg.norm(rv[j]),
                    cfg["vehicle_prior"],
                    axes,
                )
                vnew, cnew, kg = fuse_velocity(rv[j], cnew, h, target, r)
                gain = float(np.trace(kg @ h) / len(axes))
            velocity.append(vnew)
            post.append(cnew)
            influence.append(gain)
            reset.append(did_reset)
        velocity = np.array(velocity)
        post = np.array(post)
        assert np.linalg.eigvalsh(post).min() > 0
        p, r, age = reconstruct(
            t,
            a[use],
            g[use],
            initial,
            zero,
            zero,
            radar_time=rt[mask],
            radar_velocity=velocity,
            imu_from_radar=ir,
            max_radar_age=cfg["outages"]["stress_age_s"] if outage else base["max_radar_age_s"],
        )
        np.savez_compressed(
            args.output / f"{label}.npz",
            time=t,
            position=p,
            quaternion_xyzw=r.as_quat(),
            radar_age=age,
            radar_time=rt[mask],
            velocity_native=velocity,
            covariance_approx=post,
            prior_gain=np.array(influence),
            prior_reset=np.array(reset),
        )
        delta = velocity - rv[mask]
        continuous = age <= base["max_radar_age_s"]
        if not continuous.all():
            continuous[np.flatnonzero(~continuous)[0] :] = False
        report["cases"][label] = {
            "case": case,
            "outage": outage,
            "rms_native_velocity_change_m_s": np.sqrt(np.mean(delta**2, axis=0)).tolist(),
            "prior_reset_count": int(np.sum(reset)),
            "prior_gain_p50_p95": np.percentile(influence, [50, 95]).tolist(),
            "continuous_operational_fraction": float(continuous.mean()),
            "covariance_status": (
                "Conditional approximation; spatial/temporal correlation "
                "and vehicle assumptions uncalibrated"
            ),
        }
        (args.output / "inference_checkpoint.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        print(label, "saved", flush=True)

    full = np.ones(len(rt), bool)
    for case in cfg["cases"]:
        execute(case, full, "nominal__" + case["name"])
    if args.outages:
        moving = np.flatnonzero(
            (rt > t[0] + 2) & (rt < rt[-1] - 10) & (np.linalg.norm(rv, axis=1) > 1)
        )
        for loc, q in enumerate(cfg["outages"]["moving_quantiles"]):
            start = float(rt[moving[int(q * (len(moving) - 1))]])
            end = start + cfg["outages"]["duration_s"]
            mask = ~((rt >= start) & (rt < end))
            for case in cfg["cases"]:
                if case["name"] in cfg["outages"]["methods"]:
                    execute(case, mask, f"drop{loc}__" + case["name"], {"start": start, "end": end})
    # All priors and trajectories above use raw radar/IMU only, before RTK scoring.
    path = args.sequence / "4_NAVIGATION/RTK_GPS.txt"
    gt, fix = load_export(path, 6)
    ref = geodetic_enu(fix)
    report["input_sha256"][str(path)] = sha256(path)
    lines = [
        "# Geometry-aware radar velocity development",
        "",
        "Vehicle frame/point are UNVERIFIED hypotheses; "
        "covariance models uncalibrated. Common frozen initialization.",
        "",
        "| Case | Yaw ATE m | 1-s increment m | Height RMS/peak m | Endpoint m |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for label, record in report["cases"].items():
        with np.load(args.output / f"{label}.npz") as z:
            p = z["position"]
            r = Rotation.from_quat(z["quaternion_xyzw"])
        m, aligned = evaluate_positions(t, p, r, gt, ref, ir[:3, :3] @ [0, 0, 1])
        err = aligned["initial_aligned"] - aligned["reference"]
        m["height_rmse_m"] = float(np.sqrt(np.mean(err[:, 2] ** 2)))
        m["height_peak_abs_m"] = float(abs(err[:, 2]).max())
        record["metrics"] = m
        record["blocks"] = {}
        for name, lo, hi in [("first", 6.0, 50.0), ("second", 52.0, 98.0)]:
            block = (t >= ti[0] + lo) & (t <= ti[0] + hi)
            if block.sum() > 2 and np.ptp(t[block]) > 2:
                bm, ba = evaluate_positions(
                    t[block], p[block], r[block], gt, ref, ir[:3, :3] @ [0, 0, 1]
                )
                bm["height_rmse_m"] = float(
                    np.sqrt(np.mean((ba["initial_aligned"][:, 2] - ba["reference"][:, 2]) ** 2))
                )
                record["blocks"][name] = bm
        lines.append(
            f"| {label} | {m['ate_yaw_translation_rmse_m']:.3f} | "
            f"{m['position_increment_rmse_m']['1']:.3f} | "
            f"{m['height_rmse_m']:.3f}/{m['height_peak_abs_m']:.3f} | {m['endpoint_error_m']:.3f} |"
        )
        if label in [
            "nominal__baseline",
            "nominal__temporal_tile0.1",
            "nominal__normal_tile0.1",
            "nominal__transverse_tile0.1",
        ]:
            clock = aligned["time"] - aligned["time"][0]
            axes[0].plot(clock, err[:, 2], label=record["case"]["name"])
            axes[1].plot(clock, np.linalg.norm(err[:, :2], axis=1), label=record["case"]["name"])
    report["runtime_s"] = time.perf_counter() - began
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (args.output / "summary.md").write_text("\n".join(lines) + "\n")
    axes[0].set(xlabel="Elapsed s", ylabel="Height discrepancy vs RTK m")
    axes[0].legend(fontsize=7)
    axes[1].set(xlabel="Elapsed s", ylabel="Horizontal discrepancy vs RTK m")
    axes[1].legend(fontsize=7)
    fig.savefig(args.output / "comparison.png", dpi=150)
    print("Complete", len(report["cases"]), round(report["runtime_s"], 2), "s", flush=True)


if __name__ == "__main__":
    main()
