"""Bounded initialization development or frozen transfer, with matched scoring."""

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
import numpy as np
from evaluate_msc_radar_imu import get_velocity
from scipy.spatial.transform import Rotation

from dsp_project.audit import sha256
from dsp_project.cli import environment_report
from dsp_project.evaluation import evaluate_positions
from dsp_project.initialization import prefix_initialization
from dsp_project.mscrad4r import geodetic_enu, load_calibration, load_export, load_raw_imu
from dsp_project.trajectory import reconstruct

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sequence", type=Path)
    ap.add_argument("--study", type=Path, default=Path("configs/msc_initialization_study.json"))
    ap.add_argument("--base", type=Path, default=Path("configs/msc_radar_imu_candidate.json"))
    ap.add_argument("--calibration", type=Path, required=True)
    ap.add_argument("--velocity-cache", type=Path)
    ap.add_argument("--frozen", type=Path)
    ap.add_argument(
        "--max-scans", type=int, help="Explicit diagnostic prefix; never full validation"
    )
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    tick = time.perf_counter()
    study = json.loads(args.study.read_text())
    base = json.loads(args.base.read_text())
    cfg = base["base"]
    args.output.mkdir(parents=True, exist_ok=False)
    env = environment_report(args.sequence)
    if env["storage"]["free_bytes"] < env["storage"]["minimum_free_bytes"]:
        raise ValueError("Storage reserve")
    sources = [
        Path(__file__),
        Path("scripts/evaluate_msc_radar_imu.py"),
        *Path("src/dsp_project").glob("*.py"),
        args.base,
        args.study,
        Path("uv.lock"),
    ]
    if args.frozen:
        sources.append(args.frozen)
    with ZipFile(args.output / "source_snapshot.zip", "x", compression=ZIP_DEFLATED) as z:
        for p in sources:
            z.write(p, str(p))
    if args.frozen:
        frozen_check = json.loads(args.frozen.read_text())
        if frozen_check["base_sha256"] != sha256(args.base) or frozen_check[
            "study_sha256"
        ] != sha256(args.study):
            raise ValueError("Frozen protocol mismatch")
    preprocessing = {
        "stage": "raw_velocity",
        "protocol": base,
        "study": study,
        "environment": env,
        "source_sha256": {str(p): sha256(p) for p in sources},
        "dataset_manifest_sha256": sha256(args.sequence / "download_manifest.json"),
        "partial": args.max_scans is not None,
    }
    (args.output / "preprocessing_manifest.json").write_text(
        json.dumps(preprocessing, indent=2) + "\n"
    )
    rt, _ = load_export(args.sequence / "3_RADAR/timestamp_radar.txt", 3)
    if args.max_scans is not None:
        if args.max_scans < 650 or args.velocity_cache is not None:
            raise ValueError("Diagnostic prefix requires >=650 raw scans and no cache")
        rt = rt[: args.max_scans]
    try:
        rv, cov, inputs = get_velocity(args.sequence, rt, cfg, args.velocity_cache)
    except ValueError as error:
        preprocessing.update(
            status="rejected", reason=str(error), elapsed_s=time.perf_counter() - tick
        )
        (args.output / "preprocessing_failure.json").write_text(
            json.dumps(preprocessing, indent=2) + "\n"
        )
        raise

    with (args.output / "velocity.csv").open("x") as f:
        w = csv.writer(f)
        w.writerow(["time", "method", "status", "vx", "vy", "vz"])
        w.writerows([[t, "cauchy", "ok", *v] for t, v in zip(rt, rv, strict=True)])
    np.savez_compressed(args.output / "velocity_covariance.npz", time=rt, covariance=cov)
    ti, a, g = load_raw_imu(args.sequence / "4_NAVIGATION/IMU.txt")
    ir, cal = load_calibration(args.calibration)
    for p in [
        args.sequence / "4_NAVIGATION/IMU.txt",
        args.sequence / "3_RADAR/timestamp_radar.txt",
        *args.calibration.glob("*.txt"),
    ]:
        inputs[str(p)] = sha256(p)
    report = {
        "partial": args.max_scans is not None,
        "partial_scan_limit": args.max_scans,
        "protocol": base,
        "study": study,
        "environment": env,
        "calibration": cal,
        "input_sha256": inputs,
        "source_sha256": {str(p): sha256(p) for p in sources},
        "working_tree_dirty": bool(
            subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout
        ),
        "revision": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        or None,
        "cases": {},
    }
    specs = [
        (d, m, w)
        for d in study["startup_s"]
        for m in ["control", "full_prefix", "nuisance"]
        for w in (study["windows_s"] if m == "nuisance" else [1])
    ]
    if args.frozen:
        frozen = json.loads(args.frozen.read_text())
        if frozen["base_sha256"] != sha256(args.base) or frozen["study_sha256"] != sha256(
            args.study
        ):
            raise ValueError("Frozen protocol mismatch")
        specs = [tuple(v) for v in frozen["validation_cases"]]
        report["freeze"] = frozen
    common = ti[np.searchsorted(ti, rt[np.searchsorted(rt, rt[0] + study["common_startup_s"])])]
    for d, mode, w in specs:
        name = f"{mode}_{d:g}s_{w:g}s"
        try:
            k, r, info = prefix_initialization(
                ti,
                a,
                g,
                rt,
                rv,
                cov,
                ir,
                cfg,
                duration=d,
                mode=mode,
                window=w,
                max_nfev=study["max_nfev"],
                max_condition=study["max_scaled_condition"],
            )
            use = (ti >= ti[k]) & (ti <= rt[-1])
            t = ti[use]
            # Actual operational age/gap fail-stop rules; no stress continuation here.
            p, q, age = reconstruct(
                t,
                a[use],
                g[use],
                r,
                np.zeros(3),
                np.zeros(3),
                radar_time=rt,
                radar_velocity=rv,
                imu_from_radar=ir,
                max_radar_age=cfg["max_radar_age_s"],
            )
            np.savez_compressed(
                args.output / f"{name}.npz",
                time=t,
                position=p,
                quaternion_xyzw=q.as_quat(),
                radar_age=age,
            )
            report["cases"][name] = {
                "status": "ok",
                "initialization": info,
                "spec": [d, mode, w],
                "max_step_m": float(np.linalg.norm(np.diff(p, axis=0), axis=1).max()),
                "availability_after_startup": 1.0,
                "unavailable_startup_s": info["actual_startup_s"],
            }
        except ValueError as e:
            report["cases"][name] = {"status": "rejected", "spec": [d, mode, w], "reason": str(e)}
        print(name, report["cases"][name]["status"], flush=True)
        (args.output / "inference_checkpoint.json").write_text(json.dumps(report, indent=2) + "\n")
    # This boundary is deliberately after all estimates, fits and rejection decisions.
    path = args.sequence / "4_NAVIGATION/RTK_GPS.txt"
    tg, fix = load_export(path, 6)
    ref = geodetic_enu(fix)
    report["reference_sha256"] = sha256(path)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for name, c in report["cases"].items():
        if c["status"] != "ok":
            continue
        with np.load(args.output / f"{name}.npz") as z:
            t, p, q = z["time"], z["position"], Rotation.from_quat(z["quaternion_xyzw"])
        c["metrics"] = {}
        for label, mask in [("native", np.ones(len(t), bool)), ("common", t >= common)]:
            m, aligned = evaluate_positions(
                t[mask], p[mask], q[mask], tg, ref, ir[:3, :3] @ [0, 0, 1]
            )
            error = aligned["initial_aligned"] - aligned["reference"]
            m["height_rmse_m"] = float(np.sqrt(np.mean(error[:, 2] ** 2)))
            m["height_peak_abs_m"] = float(abs(error[:, 2]).max())
            m["horizontal_rmse_m"] = float(np.sqrt(np.mean(np.sum(error[:, :2] ** 2, axis=1))))
            c["metrics"][label] = m
            np.savez_compressed(args.output / f"{name}_{label}_evaluation.npz", **aligned)
            if label == "common" and (c["spec"][1] != "control" or c["spec"][0] == 5):
                axes[0].plot(aligned["time"] - common, error[:, 2], label=name)
                axes[1].plot(
                    aligned["time"] - common, np.linalg.norm(error[:, :2], axis=1), label=name
                )
    decision = {"selected": "control_5s_1s", "admissible": [], "checks": {}}
    sel = study["selection"]
    if not args.frozen:
        control = report["cases"]["control_5s_1s"]["metrics"]["common"]
        for d in study["startup_s"]:
            passed = []
            for w in study["windows_s"]:
                name = f"nuisance_{d:g}s_{w:g}s"
                c = report["cases"][name]
                checks = {"fit_valid": c["status"] == "ok", "delay": d <= sel["maximum_startup_s"]}
                if c["status"] == "ok":
                    m = c["metrics"]["common"]
                    for key, ratio in [
                        ("height_rmse_m", sel["height_ratio"]),
                        ("ate_yaw_translation_rmse_m", sel["ate_ratio"]),
                    ]:
                        checks[key] = m[key] <= control[key] * ratio
                    checks["local"] = (
                        m["position_increment_rmse_m"]["1"]
                        <= control["position_increment_rmse_m"]["1"] * sel["increment_ratio"]
                    )
                    checks["endpoint"] = (
                        m["endpoint_error_m"]
                        <= control["endpoint_error_m"] * sel["endpoint_ratio"]
                        + sel["endpoint_allowance_m"]
                    )
                decision["checks"][name] = checks
                passed.append(all(checks.values()))
            if all(passed):
                decision["admissible"].append(d)
        # Full-prefix gravity has no nuisance window hyperparameter. Its existing
        # covariance/gravity bootstrap gates provide the sensor-only admission test.
        for d in study["startup_s"]:
            name = f"full_prefix_{d:g}s_1s"
            c = report["cases"][name]
            checks = {"valid": c["status"] == "ok", "delay": d <= sel["maximum_startup_s"]}
            if c["status"] == "ok":
                m = c["metrics"]["common"]
                checks["height"] = (
                    m["height_rmse_m"] <= control["height_rmse_m"] * sel["height_ratio"]
                )
                checks["local"] = (
                    m["position_increment_rmse_m"]["1"]
                    <= control["position_increment_rmse_m"]["1"] * sel["increment_ratio"]
                )
                checks["ate"] = (
                    m["ate_yaw_translation_rmse_m"]
                    <= control["ate_yaw_translation_rmse_m"] * sel["ate_ratio"]
                )
                checks["endpoint"] = (
                    m["endpoint_error_m"]
                    <= control["endpoint_error_m"] * sel["endpoint_ratio"]
                    + sel["endpoint_allowance_m"]
                )
            decision["checks"][name] = checks
            if all(checks.values()):
                decision["admissible"].append(d)
        if decision["admissible"]:
            d = min(decision["admissible"])
            # Prefer the simpler bias-free bootstrap at an equally short delay.
            plain = f"full_prefix_{d:g}s_1s"
            decision["selected"] = (
                plain if all(decision["checks"][plain].values()) else f"nuisance_{d:g}s_1s"
            )
        report["selection"] = decision
    report["common_start_unix_s"] = float(common)
    report["runtime_s"] = time.perf_counter() - tick
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    lines = [
        "# Bounded initialization",
        "",
        "Native intervals differ; compare common >=40-s scores below. Inputs: radar/raw IMU only.",
        "",
        "| Case | Startup s | Yaw ATE m | 1/10-s increment m | Height RMS/peak m | Endpoint m |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, c in report["cases"].items():
        if c["status"] != "ok":
            lines.append(f"| {name} | rejected | — | — | — | — |")
            continue
        m = c["metrics"]["common"]
        inc = m["position_increment_rmse_m"]
        lines.append(
            f"| {name} | {c['unavailable_startup_s']:.3f} | "
            f"{m['ate_yaw_translation_rmse_m']:.3f} | {inc['1']:.3f}/{inc['10']:.3f} | "
            f"{m['height_rmse_m']:.3f}/{m['height_peak_abs_m']:.3f} | {m['endpoint_error_m']:.3f} |"
        )
    (args.output / "summary.md").write_text("\n".join(lines) + "\n")
    for ax, title in zip(
        axes, ["Height error versus RTK (m)", "Horizontal error versus RTK (m)"], strict=True
    ):
        ax.set(xlabel="Time after common start (s)", ylabel=title)
    axes[0].legend(fontsize=5)
    fig.savefig(args.output / "errors.png", dpi=160)
    plt.close(fig)
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
