"""Conditional gyro/accelerometer bias identifiability on moving MSC raw data.

No RTK/AHRS/wheel input enters fitting. Fits are development diagnostics; held
blocks test consistency within this already consumed recording, not new sensors.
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

from dsp_project.audit import sha256
from dsp_project.cli import environment_report
from dsp_project.evaluation import evaluate_positions
from dsp_project.imu_bias import BiasWindows, fit_bias
from dsp_project.mscrad4r import geodetic_enu, load_calibration, load_export, load_raw_imu
from dsp_project.trajectory import reconstruct

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sequence", type=Path)
    ap.add_argument("--models", type=Path, default=Path("results/20261116-msc-models-01"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--case-limit", type=int)
    ap.add_argument("--case-names", nargs="+", help="Explicit cases for convergence follow-up")
    ap.add_argument("--max-nfev", type=int, default=25)
    ap.add_argument(
        "--warm-start", type=Path, help="Previous report for numerical convergence only"
    )
    args = ap.parse_args()
    began = time.perf_counter()
    env = environment_report(args.sequence)
    if env["storage"]["free_bytes"] < env["storage"]["minimum_free_bytes"]:
        raise ValueError("Storage reserve")
    if args.max_nfev < 1 or (args.case_limit is not None and args.case_limit < 1):
        raise ValueError("Positive fit budgets required")
    original = json.loads((args.models / "report.json").read_text())
    for p, digest in original["input_sha256"].items():
        if sha256(Path(p)) != digest:
            raise ValueError(f"Changed input: {p}")
    with (args.models / "velocity.csv").open() as f:
        rows = list(csv.DictReader(f))
    streams = {}
    for method in ["cauchy", "ransac_0"]:
        chosen = [r for r in rows if r["method"] == method]
        if not chosen or any(r["status"] != "ok" for r in chosen):
            raise ValueError("Converged Cauchy/RANSAC streams required")
        rt = np.array([float(r["time"]) for r in chosen])
        streams[method] = np.array([[float(r[k]) for k in ["vx", "vy", "vz"]] for r in chosen])
    ti, a, g = load_raw_imu(args.sequence / "4_NAVIGATION/IMU.txt")
    ir, cal = load_calibration(args.sequence / "5_CALIBRATION_URBAN")
    cases = []
    for side in ["first", "second"]:
        for mode in ["zero_bg_free_ba", "free_bg_zero_ba", "joint"]:
            cases.append(
                dict(
                    name=f"{side}_2s_{mode}",
                    side=side,
                    window_s=2.0,
                    mode=mode,
                    lag=0.0,
                    radar="cauchy",
                )
            )
    for name, window, mode, lag, radar in [
        ("radar_offset_nuisance", 2.0, "joint_radar_offset", 0.0, "cauchy"),
        ("window1s", 1.0, "joint", 0.0, "cauchy"),
        ("window5s", 5.0, "joint", 0.0, "cauchy"),
        ("lag_minus50ms", 2.0, "joint", -0.05, "cauchy"),
        ("lag_plus50ms", 2.0, "joint", 0.05, "cauchy"),
        ("ransac_velocity", 2.0, "joint", 0.0, "ransac_0"),
    ]:
        cases.append(
            dict(name=name, side="first", window_s=window, mode=mode, lag=lag, radar=radar)
        )
    if args.case_names:
        unknown = set(args.case_names) - {c["name"] for c in cases}
        if unknown:
            raise ValueError(f"Unknown diagnostic cases: {unknown}")
        cases = [c for c in cases if c["name"] in args.case_names]
    if args.case_limit:
        cases = cases[: args.case_limit]
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    sources = [
        Path(__file__),
        *Path("src/dsp_project").glob("*.py"),
        Path("uv.lock"),
        Path("pyproject.toml"),
    ]
    with ZipFile(output / "source_snapshot.zip", "x", compression=ZIP_DEFLATED) as z:
        for p in sources:
            z.write(p, str(p))
    report = {
        "environment": env,
        "calibration": cal,
        "partial": args.case_limit is not None or args.case_names is not None,
        "input_sha256": original["input_sha256"],
        "cache_sha256": {
            str(args.models / p): sha256(args.models / p) for p in ["report.json", "velocity.csv"]
        },
        "source_sha256": {str(p): sha256(p) for p in sources},
        "revision": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        or None,
        "working_tree_dirty": bool(
            subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout
        ),
        "predeclared": {
            "windows": {"first": [6.0, 50.0], "second": [52.0, 98.0]},
            "cases": cases,
            "gravity_m_s2": 9.80665,
            "bias_limits_rad_s": 0.02,
            "accel_bias_limits_m_s2": 1.0,
            "radar_offset_limits_m_s": 0.5,
            "gravity_tilt_limits_rad": 0.3,
            "robust_loss": "soft_l1 residual m/s², scale 0.1",
            "max_nfev": args.max_nfev,
            "policy": "No zero-centered bias regularizer, reference fit or correction promotion",
        },
        "fits": {},
    }
    (output / "frozen_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    speed = np.linalg.norm(streams["cauchy"], axis=1)
    scores = []
    for end in rt:
        use = (rt >= end - 5) & (rt <= end)
        if end >= rt[0] + 5:
            scores.append(np.percentile(speed[use], 95))
    report["direct_evidence"] = {
        "minimum_instantaneous_radar_speed_m_s": float(speed.min()),
        "minimum_5s_window_p95_radar_speed_m_s": float(min(scores)),
        "gyro_mean_rad_s": g.mean(axis=0).tolist(),
        "gyro_std_rad_s": g.std(axis=0).tolist(),
        "limitations": [
            "No verified standstill",
            "No IMU temperature or bias-estimate export",
            "AHRS is derived/correlated, not independent gyro truth",
            "Calibration report residuals are not measured Urban A0 sensor biases",
        ],
    }
    warm = json.loads(args.warm_start.read_text())["fits"] if args.warm_start else {}
    if args.warm_start:
        report["warm_start"] = {"path": str(args.warm_start), "sha256": sha256(args.warm_start)}
    for spec in cases:
        tick = time.perf_counter()
        duration = spec["window_s"]
        first = np.arange(6, 50 - duration + 1e-5, duration)
        second = np.arange(52, 98 - duration + 1e-5, duration)
        starts = ti[0] + np.r_[first, second]
        ends = starts + duration
        mask = np.r_[np.ones(len(first), bool), np.zeros(len(second), bool)]
        if spec["side"] == "second":
            mask = ~mask
        data = BiasWindows(ti, a, g, rt, streams[spec["radar"]], ir, starts, ends, spec["lag"])
        fit = fit_bias(
            data, mask, spec["mode"], max_nfev=args.max_nfev, warm_start=warm.get(spec["name"])
        )
        fit["runtime_s"] = time.perf_counter() - tick
        fit["spec"] = spec
        report["fits"][spec["name"]] = fit
        (output / "fit_checkpoint.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        print(
            spec["name"],
            fit["success"],
            np.round(fit["gyro_bias_rad_s"], 6),
            "ba",
            np.round(fit["accel_bias_m_s2"], 4),
            round(fit["runtime_s"], 2),
            "s",
            flush=True,
        )
        data.integrals.cache_clear()
    # Direct correction ablation starts after fitting has ended. All cases share
    # the saved baseline attitude at 52 s; biases affect only subsequent gyro/lever.
    with np.load(args.models / "cauchy.npz") as z:
        k = np.searchsorted(ti, ti[0] + 52)
        j = np.searchsorted(z["time"], ti[k])
        initial = Rotation.from_quat(z["quaternion_xyzw"][j])
    use = (ti >= ti[k]) & (ti <= rt[-1])
    t = ti[use]
    correction = {"zero": np.zeros(3)}
    for key in ["first_2s_free_bg_zero_ba", "first_2s_joint", "radar_offset_nuisance"]:
        if key in report["fits"]:
            correction[key] = np.array(report["fits"][key]["gyro_bias_rad_s"])
    report["tail_corrections"] = {}
    for key, bg in correction.items():
        p, r, _ = reconstruct(
            t,
            a[use],
            g[use],
            initial,
            bg,
            np.zeros(3),
            radar_time=rt,
            radar_velocity=streams["cauchy"],
            imu_from_radar=ir,
        )
        np.savez_compressed(
            output / f"tail_{key}.npz", time=t, position=p, quaternion_xyzw=r.as_quat()
        )
        report["tail_corrections"][key] = {
            "bg_rad_s": bg.tolist(),
            "role": (
                "Diagnostic prediction after first-block calibration; "
                "common inherited initial attitude"
            ),
        }
    (output / "inference_checkpoint.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    # Evaluation-only RTK, after all fits and all correction outputs are persisted.
    gt, fix = load_export(args.sequence / "4_NAVIGATION/RTK_GPS.txt", 6)
    ref = geodetic_enu(fix)
    for key, record in report["tail_corrections"].items():
        with np.load(output / f"tail_{key}.npz") as z:
            metric, aligned = evaluate_positions(
                t,
                z["position"],
                Rotation.from_quat(z["quaternion_xyzw"]),
                gt,
                ref,
                ir[:3, :3] @ [0, 0, 1],
            )
        error = aligned["initial_aligned"] - aligned["reference"]
        metric["height_rmse_m"] = float(np.sqrt(np.mean(error[:, 2] ** 2)))
        record["metrics"] = metric
    report["runtime_s"] = time.perf_counter() - began
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    lines = [
        "# MSC conditional bias diagnostics",
        "",
        "Fitted parameters depend on radar/extrinsics/time/gravity assumptions. "
        "No independent bias truth.",
        "",
        "| Case | bg xyz rad/s | ba xyz m/s² | Fit/check gravity RMSE m/s² | Bound hit | Success |",
        "|---|---|---|---|---|---|",
    ]
    for key, fit in report["fits"].items():
        bg = "/".join(f"{v:.6f}" for v in fit["gyro_bias_rad_s"])
        ba = "/".join(f"{v:.4f}" for v in fit["accel_bias_m_s2"])
        lines.append(
            f"| {key} | {bg} | {ba} | {fit['fit']['gravity_residual_rmse_m_s2']:.4f}/"
            f"{fit['check']['gravity_residual_rmse_m_s2']:.4f} | "
            f"{fit['bound_hit']} | {fit['success']} |"
        )
    (output / "summary.md").write_text("\n".join(lines) + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), layout="constrained")
    keys = list(report["fits"])
    biases = np.array([report["fits"][key]["gyro_bias_rad_s"] for key in keys])
    for axis in range(3):
        axes[0].plot(np.arange(len(keys)), biases[:, axis] * 1e3, ".-", label="xyz"[axis])
    axes[0].set(
        xticks=np.arange(len(keys)), xticklabels=keys, ylabel="Conditional gyro bias (mrad/s)"
    )
    axes[0].tick_params(axis="x", labelrotation=75)
    axes[0].legend()
    for key, c in report["tail_corrections"].items():
        axes[1].scatter(
            c["metrics"]["position_increment_rmse_m"]["1"], c["metrics"]["height_rmse_m"], label=key
        )
    axes[1].set(xlabel="Tail 1-s increment error (m)", ylabel="Tail height RMS vs RTK (m)")
    axes[1].legend(fontsize=7)
    fig.savefig(output / "bias_diagnostics.png", dpi=150)
    print("Complete", round(report["runtime_s"], 2), "s", flush=True)


if __name__ == "__main__":
    main()
