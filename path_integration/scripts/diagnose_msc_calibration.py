"""MSC raw radar/IMU latency, small rotation and lever-arm diagnostic study.

Use actual native exports, supplied nominal extrinsics and cached Doppler fits.
No RTK/AHRS/wheel input in calibration. Explicit time convention: t_I=t_R+tau.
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
from scipy.spatial.transform import Rotation

from dsp_project.audit import sha256, timestamp_summary
from dsp_project.cli import environment_report
from dsp_project.evaluation import evaluate_positions
from dsp_project.gyro_calibration import integrate_gyro
from dsp_project.imu_bias import BiasWindows
from dsp_project.mscrad4r import geodetic_enu, load_calibration, load_export, load_raw_imu
from dsp_project.radar_calibration import CalibrationWindows, corrected_transform, fit_calibration
from dsp_project.trajectory import reconstruct

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sequence", type=Path)
    ap.add_argument("--config", type=Path, default=Path("configs/msc_calibration_study.json"))
    ap.add_argument("--models", type=Path, default=Path("results/20261116-msc-models-01"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    began = time.perf_counter()
    cfg = json.loads(args.config.read_text())
    env = environment_report(args.sequence)
    if env["storage"]["free_bytes"] < env["storage"]["minimum_free_bytes"]:
        raise ValueError("Storage reserve")
    old = json.loads((args.models / "report.json").read_text())
    for path, digest in old["input_sha256"].items():
        if sha256(Path(path)) != digest:
            raise ValueError(f"Changed input: {path}")
    with (args.models / "velocity.csv").open() as f:
        rows = list(csv.DictReader(f))
    streams = {}
    for name in ["cauchy", "ransac_0"]:
        selected = [r for r in rows if r["method"] == name]
        if not selected or any(r["status"] != "ok" for r in selected):
            raise ValueError("Converged velocity required")
        rt = np.array([float(r["time"]) for r in selected])
        streams[name] = np.array([[float(r[k]) for k in ["vx", "vy", "vz"]] for r in selected])
    ti, a, g = load_raw_imu(args.sequence / "4_NAVIGATION/IMU.txt")
    ir, cal = load_calibration(args.sequence / "5_CALIBRATION_URBAN")
    args.output.mkdir(parents=True, exist_ok=False)
    sources = [
        Path(__file__),
        *Path("src/dsp_project").glob("*.py"),
        args.config,
        Path("uv.lock"),
        Path("pyproject.toml"),
    ]
    with ZipFile(args.output / "source_snapshot.zip", "x", compression=ZIP_DEFLATED) as z:
        for p in sources:
            z.write(p, str(p))
    report = {
        "protocol": cfg,
        "environment": env,
        "calibration": cal,
        "input_sha256": old["input_sha256"],
        "source_sha256": {str(p): sha256(p) for p in sources},
        "protocol_sha256": sha256(args.config),
        "cache_sha256": {
            str(args.models / p): sha256(args.models / p) for p in ["report.json", "velocity.csv"]
        },
        "revision": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        or None,
        "working_tree_dirty": bool(
            subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout
        ),
        "partial": args.smoke,
        "profiles": {},
        "fits": {},
        "observability": {},
        "tail_cases": {},
    }
    (args.output / "frozen_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    report["timing_audit"] = {
        "radar": timestamp_summary(rt),
        "imu": timestamp_summary(ti),
        "clock_semantics": (
            "Acquisition/scan-reference/transport delay is not independently documented in export"
        ),
        "time_parameter": "positive tau assigns radar timestamp to later IMU time",
        "camera_imu_shift_status": (
            "Provided -14.549241ms is camera-to-IMU, not radar latency; not applied"
        ),
    }
    report["algebra_audit"] = {
        "rotation_determinant": float(np.linalg.det(ir[:3, :3])),
        "rotation_orthogonality_max": float(abs(ir[:3, :3].T @ ir[:3, :3] - np.eye(3)).max()),
        "camera_composition_roundtrip_max": float(
            abs(np.array(cal["T_camera0_imu"]) @ ir - np.array(cal["T_camera0_radar"])).max()
        ),
        "lever_imu_m": ir[:3, 3].tolist(),
        "status": "Algebraic consistency only; no independent physical distance/angle truth",
    }
    problems = {}

    def problem(spec):
        key = (spec["window_s"], spec["radar"])
        if key not in problems:
            starts = []
            first = []
            for side in ["first", "second"]:
                lo, hi = cfg["blocks_s"][side]
                local = np.arange(lo, hi - spec["window_s"] + 1e-5, spec["window_s"])
                starts.extend(local)
                first.extend([side == "first"] * len(local))
            starts = ti[0] + np.array(starts)
            ends = starts + spec["window_s"]
            windows = BiasWindows(ti, a, g, rt, streams[spec["radar"]], ir, starts, ends)
            problems[key] = (
                CalibrationWindows(windows, rt, streams[spec["radar"]], cfg["max_lag_s"]),
                np.array(first),
            )
        p, first = problems[key]
        return p, first if spec["side"] == "first" else ~first

    for side in ["first", "second"]:
        p, mask = problem(dict(window_s=0.5, radar="cauchy", side=side))
        for gyro in [False, True]:
            report["observability"][side + ("_with_bg" if gyro else "_fixed_bg")] = p.observability(
                mask, gyro
            )
    profile_specs = cfg["profiles"][:1] if args.smoke else cfg["profiles"]
    grid = [-0.1, 0.0, 0.1] if args.smoke else cfg["timing_grid_s"]
    for spec in profile_specs:
        tick = time.perf_counter()
        p, mask = problem(spec)
        profile = []
        for lag in grid:
            fit = fit_calibration(
                p,
                mask,
                {"fixed_lag_s": lag, "accel_bias": spec["accel_bias"]},
                max_nfev=cfg["max_nfev"],
            )
            profile.append({"lag_s": lag, **fit})
        report["profiles"][spec["name"]] = {
            "spec": spec,
            "grid": profile,
            "runtime_s": time.perf_counter() - tick,
        }
        (args.output / "calibration_checkpoint.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        best = min(profile, key=lambda c: c["fit"]["mean_soft_l1_m2_s4"])
        print(
            "profile",
            spec["name"],
            "best",
            best["lag_s"],
            round(time.perf_counter() - tick, 2),
            "s",
            flush=True,
        )
    fits = cfg["fits"][:4] if args.smoke else cfg["fits"]
    for spec in fits:
        p, mask = problem(spec)
        tick = time.perf_counter()
        starts = [0.0]
        if spec.get("time") and not spec.get("gyro_bias"):
            starts = list(cfg["time_fit_starts_s"])
            for profile in report["profiles"].values():
                ps = profile["spec"]
                if all(ps[key] == spec[key] for key in ["side", "window_s", "radar", "accel_bias"]):
                    best = min(profile["grid"], key=lambda c: c["fit"]["mean_soft_l1_m2_s4"])
                    seed = float(
                        np.clip(
                            best["lag_s"], -cfg["max_lag_s"] * 0.9999, cfg["max_lag_s"] * 0.9999
                        )
                    )
                    if not any(np.isclose(seed, v) for v in starts):
                        starts.append(seed)
        attempts = [
            fit_calibration(
                p, mask, spec, max_nfev=cfg["max_nfev"], initial={"radar_assignment_shift_s": lag}
            )
            for lag in starts
        ]
        result = min(attempts, key=lambda c: c["fit"]["mean_soft_l1_m2_s4"])
        result["multistart"] = [
            {
                "start_s": lag,
                "success": c["success"],
                "nfev": c["nfev"],
                "fit_objective": c["fit"]["mean_soft_l1_m2_s4"],
                "result_shift_s": c["radar_assignment_shift_s"],
            }
            for lag, c in zip(starts, attempts, strict=True)
        ]
        result["runtime_s"] = time.perf_counter() - tick
        report["fits"][spec["name"]] = result
        (args.output / "calibration_checkpoint.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        print(
            "fit",
            spec["name"],
            result["success"],
            "shift",
            round(result["radar_assignment_shift_s"], 5),
            "rot",
            np.round(np.rad2deg(result["rotation_delta_imu_rad"]), 3),
            "lever",
            np.round(result["lever_delta_imu_m"], 3),
            "bound",
            result["bound_hit"],
            round(result["runtime_s"], 2),
            "s",
            flush=True,
        )
    # Predictive tail, after first-block fits are available. No reference for initialization.
    use = (ti >= ti[0] + 52) & (ti <= ti[0] + 98)
    t = ti[use]
    with np.load(args.models / "cauchy.npz") as z:
        common = Rotation.from_quat(z["quaternion_xyzw"][np.searchsorted(z["time"], t[0])])
    baseline_fit = {
        "rotation_delta_imu_rad": [0.0, 0.0, 0.0],
        "lever_delta_imu_m": [0.0, 0.0, 0.0],
        "radar_assignment_shift_s": 0.0,
        "gyro_bias_rad_s": [0.0, 0.0, 0.0],
        "accel_bias_m_s2": [0.0, 0.0, 0.0],
    }
    chosen = {"baseline": baseline_fit}
    if "first_nominal" in report["fits"]:
        chosen["nominal_nuisance"] = report["fits"]["first_nominal"]
    for name in cfg["correction_tests"]:
        fit = report["fits"].get(name)
        if fit and fit["success"] and not fit["bound_hit"]:
            chosen[name] = fit
    for name, fit in chosen.items():
        transform = corrected_transform(
            ir, np.array(fit["rotation_delta_imu_rad"]), np.array(fit["lever_delta_imu_m"])
        )
        shift = fit["radar_assignment_shift_s"]
        bg = np.array(fit["gyro_bias_rad_s"])
        ba = np.array(fit["accel_bias_m_s2"])
        for kind in ["common", "calibrated"]:
            if kind == "calibrated" and name == "baseline":
                continue
            initial = common
            if kind == "calibrated":
                spec = fit["spec"]
                p, _ = problem(spec)
                # Prefix only: include all preintegral boundary insertions up to the start.
                query = np.unique(np.r_[p.windows.time[p.windows.time <= t[0]], t[0]])
                w = np.column_stack([np.interp(query, ti, c) for c in g.T])
                q = integrate_gyro(query, w, bg)[-1]
                grav = np.array(fit["gravity_gauge_m_s2"])
                align = Rotation.align_vectors([[0, 0, 1]], [grav / np.linalg.norm(grav)])[0]
                initial = align * q
            label = name + "__" + kind
            pos, rot, _ = reconstruct(
                t,
                a[use],
                g[use],
                initial,
                bg,
                ba,
                radar_time=rt + shift,
                radar_velocity=streams["cauchy"],
                imu_from_radar=transform,
            )
            np.savez_compressed(
                args.output / f"tail_{label}.npz",
                time=t,
                position=pos,
                quaternion_xyzw=rot.as_quat(),
            )
            report["tail_cases"][label] = {"fit_name": name, "initialization": kind}
    (args.output / "inference_checkpoint.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    # Scoring-only references; calibration above never sees GPS/AHRS/wheels or ATE.
    gt, fix = load_export(args.sequence / "4_NAVIGATION/RTK_GPS.txt", 6)
    ref = geodetic_enu(fix)
    forward = ir[:3, :3] @ [0, 0, 1]
    for label, c in report["tail_cases"].items():
        with np.load(args.output / f"tail_{label}.npz") as z:
            m, aligned = evaluate_positions(
                t, z["position"], Rotation.from_quat(z["quaternion_xyzw"]), gt, ref, forward
            )
        e = aligned["initial_aligned"] - aligned["reference"]
        m["height_rmse_m"] = float(np.sqrt(np.mean(e[:, 2] ** 2)))
        c["metrics"] = m
    report["runtime_s"] = time.perf_counter() - began
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    lines = [
        "# Radar/IMU calibration and synchronization diagnostics",
        "",
        "Conditional fits, no independent physical truth; positive tau: t_IMU=t_radar+tau.",
        "",
        "| Case | Shift ms | Rotation xyz deg | Lever delta m | Fit/check RMSE | Bound | Success |",
        "|---|---:|---|---|---|---|---|",
    ]
    for name, c in report["fits"].items():
        angles = "/".join(f"{v:.3f}" for v in np.rad2deg(c["rotation_delta_imu_rad"]))
        lever = "/".join(f"{v:.3f}" for v in c["lever_delta_imu_m"])
        lines.append(
            f"| {name} | {1000 * c['radar_assignment_shift_s']:.2f} | {angles} | {lever} | "
            f"{c['fit']['rmse_m_s2']:.4f}/{c['check']['rmse_m_s2']:.4f} | "
            f"{c['bound_hit']} | {c['success']} |"
        )
    (args.output / "summary.md").write_text("\n".join(lines) + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for name, item in report["profiles"].items():
        x = np.array([c["lag_s"] for c in item["grid"]]) * 1e3
        y = np.array([c["fit"]["mean_soft_l1_m2_s4"] for c in item["grid"]])
        axes[0].plot(x, (y / y.min() - 1) * 100, label=name)
        axes[1].plot(x, [c["check"]["rmse_m_s2"] for c in item["grid"]], label=name)
    axes[0].set(xlabel="Radar assignment shift ms", ylabel="Fit objective above minimum %")
    axes[0].legend(fontsize=6)
    axes[1].set(xlabel="Radar assignment shift ms", ylabel="Other-block gravity residual RMSE m/s²")
    fig.savefig(args.output / "timing_profiles.png", dpi=150)
    print("Complete", round(report["runtime_s"], 2), "s", flush=True)


if __name__ == "__main__":
    main()
