"""MSC sensor-only physical diagnostics and matched moving-initialization sensitivity.

Reuse verified Cauchy velocities and conditional covariances; never tune against RTK.
Prefix and bias ablations are development sensitivities, not calibration estimates.
"""

import argparse
import copy
import csv
import json
import subprocess
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
import numpy as np
from scipy.spatial.transform import Rotation

from dsp_project.audit import sha256, timestamp_summary
from dsp_project.cli import environment_report
from dsp_project.fusion_experiment import filter_stream
from dsp_project.gyro_calibration import integrate_gyro
from dsp_project.mscrad4r import (
    geodetic_enu,
    load_calibration,
    load_export,
    load_raw_imu,
    moving_initialization,
)
from dsp_project.pcd import read_pcd
from dsp_project.tilt_aiding import gravity_observations
from dsp_project.trajectory import reconstruct
from dsp_project.velocity import fit_robust_velocity

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def describe(x):
    x = np.asarray(x)
    return dict(
        zip(["p05", "p50", "p95", "max"], np.percentile(x, [5, 50, 95, 100]).tolist(), strict=True)
    )


def radar_geometry(root, rt, velocity, covariance, cfg, stride):
    """Robust geometry and spatial deletion sensitivity, not a covariance estimator."""
    rows = []
    hashes = {}
    for j in range(0, len(rt), stride):
        path = root / "3_RADAR/PCD" / f"{j:06d}.pcd"
        hashes[str(path)] = sha256(path)
        c = read_pcd(path)
        xyz = np.column_stack([c[k] for k in "xyz"]).astype(float)
        ray = xyz / np.linalg.norm(xyz, axis=1)[:, None]
        residual = c["doppler"] + ray @ velocity[j]
        w = 1 / (1 + (residual / cfg["cauchy_scale_m_s"]) ** 2)
        _, s, vt = np.linalg.svd(ray * np.sqrt(w[:, None]), full_matrices=False)
        # Four azimuth sectors, defined from native right/forward rays, not point count.
        sector = np.clip(
            ((np.arctan2(ray[:, 0], ray[:, 2]) + np.pi) / (np.pi / 2)).astype(int), 0, 3
        )
        changes = []
        rejected = 0
        for group in np.unique(sector):
            keep = sector != group
            if keep.sum() < 6 or np.linalg.matrix_rank(ray[keep]) < 3:
                rejected += 1
                continue
            fit, ok, _ = fit_robust_velocity(
                xyz[keep],
                c["doppler"][keep],
                loss_scale=cfg["cauchy_scale_m_s"],
                max_iterations=cfg["max_irls_iterations"],
            )
            if not ok:
                rejected += 1
                continue
            changes.append(fit.velocity - velocity[j])
        changes = np.array(changes).reshape(-1, 3)
        rows.append(
            {
                "time": float(rt[j]),
                "points": len(c),
                "condition": float(s[0] / s[-1]),
                "normalized_singular_values": (s / np.sqrt(w.sum())).tolist(),
                "weak_axis_native": vt[-1].tolist(),
                "weak_axis_vertical_abs": float(abs(vt[-1, 1])),
                "outlier_fraction_0p5": float(np.mean(abs(residual) > 0.5)),
                "signed_residual_median": float(np.median(residual)),
                "sector_deletion_changes_m_s": changes.tolist(),
                "sector_deletion_max_m_s": float(np.linalg.norm(changes, axis=1).max())
                if len(changes)
                else None,
                "sector_deletion_rejected": rejected,
                "conditional_std_native_m_s": np.sqrt(np.diag(covariance[j])).tolist(),
                "range_outlier_fraction": {
                    label: float(np.mean(abs(residual[mask]) > 0.5)) if mask.any() else None
                    for label, mask in [
                        ("below20m", c["range"] < 20),
                        ("20to50m", (c["range"] >= 20) & (c["range"] < 50)),
                        ("above50m", c["range"] >= 50),
                    ]
                },
            }
        )
    return rows, hashes


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sequence", type=Path)
    ap.add_argument("--models", type=Path, default=Path("results/20261116-msc-models-01"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--max-scans", type=int)
    ap.add_argument("--geometry-stride", type=int, default=10)
    args = ap.parse_args()
    if args.geometry_stride < 1 or (args.max_scans is not None and args.max_scans < 200):
        raise ValueError("Positive stride and at least 200 scans required")
    began = time.perf_counter()
    root, output = args.sequence, args.output
    env = environment_report(root)
    if env["storage"]["free_bytes"] < env["storage"]["minimum_free_bytes"]:
        raise ValueError("Storage reserve")
    original = json.loads((args.models / "report.json").read_text())
    cfg = original["protocol"]
    # Validate reused inputs against the original inference receipt, not just filenames.
    for path, digest in original["input_sha256"].items():
        if not path.endswith(".pcd") and sha256(Path(path)) != digest:
            raise ValueError(f"Changed input: {path}")
    with (args.models / "velocity.csv").open() as f:
        rows = [row for row in csv.DictReader(f) if row["method"] == "cauchy"]
    if any(row["status"] != "ok" for row in rows):
        raise ValueError("Converged Cauchy stream required")
    rt = np.array([float(row["time"]) for row in rows])
    velocity = np.array([[float(row[k]) for k in ["vx", "vy", "vz"]] for row in rows])
    with np.load(args.models / "velocity_covariance.npz") as z:
        np.testing.assert_array_equal(z["time"], rt)
        cov = z["covariance"]
    raw_rt, _ = load_export(root / "3_RADAR/timestamp_radar.txt", 3)
    np.testing.assert_array_equal(raw_rt, rt)
    if args.max_scans:
        rt, velocity, cov = rt[: args.max_scans], velocity[: args.max_scans], cov[: args.max_scans]
    ti, a, g = load_raw_imu(root / "4_NAVIGATION/IMU.txt")
    ir, calibration = load_calibration(root / "5_CALIBRATION_URBAN")
    output.mkdir(parents=True, exist_ok=False)
    sources = [Path(__file__), *Path("src/dsp_project").glob("*.py"), Path("uv.lock")]
    with ZipFile(output / "source_snapshot.zip", "x", compression=ZIP_DEFLATED) as z:
        for path in sources:
            z.write(path, str(path))
    report = {
        "environment": env,
        "calibration": calibration,
        "protocol": cfg,
        "source_sha256": {str(p): sha256(p) for p in sources},
        "reused_sha256": {
            str(args.models / p): sha256(args.models / p)
            for p in ["report.json", "velocity.csv", "velocity_covariance.npz"]
        },
        "input_sha256": dict(original["input_sha256"]),
        "revision": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        or None,
        "working_tree_dirty": bool(
            subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout
        ),
        "predeclared": {
            "prefix_s": [2, 5, 10],
            "methods": ["cauchy", "compensated", "eskf_all10", "eskf_accel30"],
            "bias_sensitivity": "5-s Cauchy only; +/- prior std per native IMU axis, no fitting",
            "common_score_start": "first IMU sample after latest (10-s) bootstrap",
            "geometry_stride": args.geometry_stride,
            "policy": "No corrections selected; immutable data; no AHRS inference or RTK tuning",
        },
        "cases": {},
        "initialization": {},
    }
    (output / "frozen_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    zero = np.zeros(3)
    initializations = {}
    for duration in [2, 5, 10]:
        config = copy.deepcopy(cfg)
        config["bootstrap_s"] = duration
        initializations[duration] = moving_initialization(ti, a, g, rt, velocity, cov, ir, config)
        report["initialization"][str(duration)] = initializations[duration][-1]
    common_start = max(x[0] for x in initializations.values())
    end = np.searchsorted(ti, rt[-1], side="right")
    common_time = ti[common_start:end]
    report["common_start_unix_s"] = float(common_time[0])

    def execute(label, duration, method, bg=zero, ba=zero):
        config = copy.deepcopy(cfg)
        config["bootstrap_s"] = duration
        k, initial, iv, prior, gcov, evidence = moving_initialization(
            ti, a - ba, g - bg, rt, velocity, cov, ir, config
        )
        t, accel, gyro = ti[k:end], a[k:end], g[k:end]
        diagnostics = {}
        if method.startswith("eskf"):
            noise = np.repeat(
                [
                    cfg["snail_noise"][n]
                    for n in ["accel_density", "gyro_density", "gyro_bias_rw", "accel_bias_rw"]
                ],
                3,
            )
            if method == "eskf_all10":
                noise *= 10
            else:
                noise[:3] *= 30
            p, r, diagnostics = filter_stream(
                t,
                accel,
                gyro,
                rt,
                velocity,
                cov,
                initial,
                bg,
                ba,
                ir,
                noise,
                gcov,
                cfg["snail_noise"]["nis_gate"],
                initial_covariance=prior,
                initial_velocity=iv,
            )
            updates = diagnostics.pop("updates")
            diagnostics.pop("bias_history")
            diagnostics["radar_accepted_fraction"] = float(
                np.mean([u["accepted"] for u in updates])
            )
        else:
            obs = None
            if method == "compensated":
                full, events = gravity_observations(
                    ti, a, g, bg, ba, rt, velocity, cov, ir, cfg["tilt"], minimum_window_start=t[0]
                )
                obs = full[k:end]
                diagnostics["tilt_accepted"] = sum(e["accepted"] for e in events)
            p, r, _ = reconstruct(
                t,
                accel,
                gyro,
                initial,
                bg,
                ba,
                radar_time=rt,
                radar_velocity=velocity,
                imu_from_radar=ir,
                tilt_measurements=obs,
                tilt_gain=cfg["tilt"]["tilt_gain"],
                max_tilt_correction_deg=cfg["tilt"]["max_correction_deg"],
            )
        take = t >= common_time[0]
        p, r = p[take], r[take]
        np.testing.assert_array_equal(t[take], common_time)
        if not np.isfinite(p).all():
            raise ValueError(f"Nonfinite case: {label}")
        p -= p[0]
        np.savez_compressed(
            output / f"{label}.npz", time=common_time, position=p, quaternion_xyzw=r.as_quat()
        )
        report["cases"][label] = {
            "method": method,
            "prefix_s": duration,
            "assumed_bg": bg.tolist(),
            "assumed_ba": ba.tolist(),
            "bootstrap": evidence,
            "diagnostics": diagnostics,
            "max_position_step_m": float(np.linalg.norm(np.diff(p, axis=0), axis=1).max()),
        }
        print(label, "saved", flush=True)

    for duration in [2, 5, 10]:
        for method in report["predeclared"]["methods"]:
            execute(f"prefix{duration}_{method}", duration, method)
    for sensor, scale in [
        ("gyro", cfg["gyro_bias_prior_std_rad_s"]),
        ("accel", cfg["accel_bias_prior_std_m_s2"]),
    ]:
        for axis in range(3):
            for sign in [-1, 1]:
                bias = np.eye(3)[axis] * sign * scale
                execute(
                    f"bias_{sensor}{axis}_{sign:+d}",
                    5,
                    "cauchy",
                    bg=bias if sensor == "gyro" else zero,
                    ba=bias if sensor == "accel" else zero,
                )
    (output / "inference_checkpoint.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    geometry, hashes = radar_geometry(root, rt, velocity, cov, cfg, args.geometry_stride)
    for path, digest in hashes.items():
        if original["input_sha256"][path] != digest:
            raise ValueError(f"Changed radar input: {path}")
    report["geometry"] = geometry
    report["geometry_summary"] = {
        "condition": describe([r["condition"] for r in geometry]),
        "weak_axis_vertical_abs": describe([r["weak_axis_vertical_abs"] for r in geometry]),
        "sector_deletion_max_m_s": describe(
            [
                r["sector_deletion_max_m_s"]
                for r in geometry
                if r["sector_deletion_max_m_s"] is not None
            ]
        ),
        "note": (
            "Spatial deletions measure sensitivity; "
            "not calibrated sigma or semantic dynamics labels"
        ),
    }
    # Reference-free tilt stability: accepted 2-s observations transported to one gyro gauge.
    obs, events = gravity_observations(ti, a, g, zero, zero, rt, velocity, cov, ir, cfg["tilt"])
    valid = np.isfinite(obs[:, 0])
    q = integrate_gyro(ti, g, zero)
    fixed = q[valid].apply(obs[valid])
    direction = fixed / np.linalg.norm(fixed, axis=1)[:, None]
    bootstrap = initializations[5][1]
    expected = q[initializations[5][0]].apply(bootstrap.inv().apply([0, 0, 1]))
    angle = np.rad2deg(
        np.arctan2(np.linalg.norm(np.cross(direction, expected), axis=1), direction @ expected)
    )
    # Offline sensor consistency, using only radar/raw IMU and the fixed bootstrap.
    # Positive lag reassigns radar sample rt to rt+lag; the score does not identify latency.
    qt = np.arange(max(rt[0], ti[0]) + 1, min(rt[-1], ti[-1]) - 1, 0.1)
    imu_v = velocity @ ir[:3, :3].T
    origin_q = q[initializations[5][0]]
    gravity0 = origin_q.apply(bootstrap.inv().apply([0, 0, 9.80665]))
    from scipy.spatial.transform import Slerp

    qi = Slerp(ti - ti[0], q)(qt - ti[0])
    gravity_i = qi.inv().apply(np.tile(gravity0, (len(qt), 1)))
    aq = np.column_stack([np.interp(qt, ti, c) for c in a.T])
    wq = np.column_stack([np.interp(qt, ti, c) for c in g.T])
    consistency = []
    for lag in np.linspace(-0.1, 0.1, 11):

        def point_velocity(query, lag=lag):
            vr = np.column_stack([np.interp(query, rt + lag, c) for c in imu_v.T])
            w = np.column_stack([np.interp(query, ti, c) for c in g.T])
            return vr - np.cross(w, ir[:3, 3])

        vq = point_velocity(qt)
        derivative = point_velocity(qt + 0.5) - point_velocity(qt - 0.5)
        residual = aq - derivative - np.cross(wq, vq) - gravity_i
        consistency.append(
            {
                "radar_assignment_lag_s": float(lag),
                "component_mean_m_s2": residual.mean(axis=0).tolist(),
                "component_rmse_m_s2": np.sqrt(np.mean(residual**2, axis=0)).tolist(),
                "first_half_rmse_m_s2": float(
                    np.sqrt(np.mean(np.sum(residual[: len(qt) // 2] ** 2, axis=1)))
                ),
                "second_half_rmse_m_s2": float(
                    np.sqrt(np.mean(np.sum(residual[len(qt) // 2 :] ** 2, axis=1)))
                ),
            }
        )
    report["sensor_consistency"] = {
        "equation": "f - (dv_I/dt + omega cross v_I) - gyro-transported g_up",
        "velocity_derivative_window_s": 1.0,
        "lag_grid": consistency,
        "limitation": (
            "Offline diagnostic; bias/gravity/extrinsics confounded; no latency correction adopted"
        ),
        "radar_velocity_median_imu_m_s": np.median(imu_v, axis=0).tolist(),
        "lever_speed_m_s": describe(np.linalg.norm(np.cross(wq, ir[:3, 3]), axis=1)),
        "imu_timestamp_period_s": describe(np.diff(ti)),
        "radar_timestamp_period_s": describe(np.diff(rt)),
    }
    report["tilt_consistency"] = {
        "accepted": int(valid.sum()),
        "decisions": len(events),
        "gyro_transported_angle_from_5s_prefix_deg": describe(angle),
        "limitation": (
            "Shared radar/raw-IMU model; cannot separate bias, timing, "
            "frame error or radar vertical bias"
        ),
    }
    # References are read only after inference and sensor-only diagnostics are persisted.
    (output / "sensor_checkpoint.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    from dsp_project.evaluation import evaluate_positions

    gt, fix = load_export(root / "4_NAVIGATION/RTK_GPS.txt", 6)
    ref = geodetic_enu(fix)
    dt = np.diff(gt)
    dr = np.diff(ref, axis=0)
    report["reference_audit"] = {
        "timing": timestamp_summary(gt),
        "step_m": describe(np.linalg.norm(dr, axis=1)),
        "vertical_step_abs_m": describe(abs(dr[:, 2])),
        "step_speed_m_s": describe(np.linalg.norm(dr, axis=1) / dt),
        "altitude_range_m": float(np.ptp(ref[:, 2])),
        "missing": [
            "fix status",
            "covariance",
            "antenna-to-IMU lever",
            "altitude datum",
            "independent attitude",
        ],
        "closure_claim": "Not established: end poses are not verified identical",
    }
    gps_path = root / "4_NAVIGATION/GPS.txt"
    tg, gps = load_export(gps_path, 6)
    report["input_sha256"][str(gps_path)] = sha256(gps_path)
    gps_enu = geodetic_enu(np.vstack([fix[0], gps]))[1:]
    overlap = (tg >= gt[0]) & (tg <= gt[-1])
    delta = gps_enu[overlap] - np.column_stack([np.interp(tg[overlap], gt, c) for c in ref.T])
    report["reference_audit"]["gps_minus_rtk_median_enu_m"] = np.median(delta, axis=0).tolist()
    report["reference_audit"]["gps_minus_rtk_after_median_norm_m"] = describe(
        np.linalg.norm(delta - np.median(delta, axis=0), axis=1)
    )
    report["wheel_diagnostics"] = {}
    for side in ["LEFT", "RIGHT"]:
        path = root / f"4_NAVIGATION/WHEEL_{side}.txt"
        tw, wheel = load_export(path, 5)
        report["input_sha256"][str(path)] = sha256(path)
        match = (tw >= rt[0]) & (tw <= rt[-1])
        speed = np.interp(tw[match], rt, np.linalg.norm(velocity, axis=1))
        report["wheel_diagnostics"][side] = {
            "columns_median": np.median(wheel[match], axis=0).tolist(),
            "column_ratio_median": float(np.median(wheel[match, 1] / wheel[match, 0])),
            "first_column_minus_radar_speed_rmse": float(
                np.sqrt(np.mean((wheel[match, 0] - speed) ** 2))
            ),
            "limitation": (
                "Units/scale unverified; radar speed is not independent truth; no wheel inference"
            ),
        }
    for label, record in report["cases"].items():
        with np.load(output / f"{label}.npz") as z:
            metrics, _ = evaluate_positions(
                common_time,
                z["position"],
                Rotation.from_quat(z["quaternion_xyzw"]),
                gt,
                ref,
                ir[:3, :3] @ [0, 0, 1],
            )
        record["metrics"] = metrics
    report["runtime_s"] = time.perf_counter() - began
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    lines = [
        "# MSC physical / initialization development diagnostics",
        "",
        "Common interval; causal prefix-specific initialization. "
        "RTK antenna position proxy, unknown quality/lever.",
        "Bias cases are assumed one-prior-standard-deviation sensitivity, "
        "not estimated calibration. No promotion by ATE.",
        "",
        "| Case | Yaw ATE m | 1/10-s increments m | Endpoint m | Height endpoint m | Max step m |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, record in report["cases"].items():
        m = record["metrics"]
        inc = m["position_increment_rmse_m"]
        local = "/".join(
            f"{inc[str(d)]:.3f}" if inc[str(d)] is not None else "unavailable" for d in [1, 10]
        )
        lines.append(
            f"| {label} | {m['ate_yaw_translation_rmse_m']:.3f} | {local} | "
            f"{m['endpoint_error_m']:.3f} | {m['endpoint_vertical_error_m']:+.3f} | "
            f"{record['max_position_step_m']:.3f} |"
        )
    (output / "summary.md").write_text("\n".join(lines) + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for duration in [2, 5, 10]:
        for method in ["cauchy", "compensated"]:
            with np.load(output / f"prefix{duration}_{method}.npz") as z:
                axes[0].plot(
                    common_time - common_time[0], z["position"][:, 2], label=f"{duration}s {method}"
                )
    axes[0].set(xlabel="Common elapsed time (s)", ylabel="World height displacement (m)")
    axes[0].legend(fontsize=8)
    axes[1].plot(ti[valid] - ti[0], angle, ".-")
    axes[1].set(xlabel="Time from first IMU (s)", ylabel="Transported gravity discrepancy (deg)")
    fig.savefig(output / "diagnostics.png", dpi=150)
    print(
        json.dumps(
            {
                "runtime_s": report["runtime_s"],
                "geometry": report["geometry_summary"],
                "tilt": report["tilt_consistency"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
