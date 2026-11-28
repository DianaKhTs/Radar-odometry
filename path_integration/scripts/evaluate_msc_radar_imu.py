"""Radar/raw-IMU development, uncertainty ablations and bounded-outage validation.

A frozen protocol runs exactly its listed controls/candidate; no ESKF is executed.
Use fresh output directories. References enter only after all inference is saved.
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

from dsp_project.audit import sha256
from dsp_project.cli import environment_report
from dsp_project.evaluation import evaluate_positions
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
from dsp_project.tilt_aiding import gravity_observations
from dsp_project.trajectory import reconstruct
from dsp_project.velocity import fit_robust_velocity

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def get_velocity(root, rt, cfg, cache):
    """Verify source hashes when reusing old inference; fit Cauchy only otherwise."""
    hashes = {}
    if cache is not None:
        old = json.loads((cache / "report.json").read_text())
        old_cfg = old.get("protocol", {})
        old_cfg = old_cfg.get("base", old_cfg)
        for key in ["covariance", "cauchy_scale_m_s", "max_irls_iterations"]:
            if old_cfg[key] != cfg[key]:
                raise ValueError(f"Incompatible velocity-cache model: {key}")
        with (cache / "velocity.csv").open() as stream:
            rows = [r for r in csv.DictReader(stream) if r["method"] == "cauchy"]
        if any(r["status"] != "ok" for r in rows):
            raise ValueError("Nonconverged cached scans")
        np.testing.assert_array_equal(rt, [float(r["time"]) for r in rows])
        velocity = np.array([[float(r[k]) for k in ["vx", "vy", "vz"]] for r in rows])
        with np.load(cache / "velocity_covariance.npz") as z:
            np.testing.assert_array_equal(rt, z["time"])
            cov = z["covariance"].copy()
        for path, digest in old["input_sha256"].items():
            # RTK is a scoring input; checking its bytes is not an inference input.
            if not Path(path).exists() or sha256(Path(path)) != digest:
                raise ValueError(f"Changed cached input: {path}")
            hashes[path] = digest
        return velocity, cov, hashes
    velocity, cov = [], []
    for j in range(len(rt)):
        path = root / "3_RADAR/PCD" / f"{j:06d}.pcd"
        c = read_pcd(path)
        hashes[str(path)] = sha256(path)
        xyz = np.column_stack([c[k] for k in "xyz"])
        fit, ok, _ = fit_robust_velocity(
            xyz,
            c["doppler"],
            loss_scale=cfg["cauchy_scale_m_s"],
            max_iterations=cfg["max_irls_iterations"],
        )
        if not ok:
            raise ValueError(f"Cauchy did not converge: scan {j}; no missing data fabricated")
        velocity.append(fit.velocity)
        cov.append(velocity_covariance(xyz, fit.velocity, fit.residuals, cfg))
    return np.array(velocity), np.array(cov), hashes


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sequence", type=Path)
    ap.add_argument("--config", type=Path, default=Path("configs/msc_radar_imu_candidate.json"))
    ap.add_argument("--velocity-cache", type=Path)
    ap.add_argument("--calibration", type=Path, help="Sequence-specific camera/IMU/radar reports")
    ap.add_argument("--max-scans", type=int)
    ap.add_argument("--outages", action="store_true")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    started = time.perf_counter()
    protocol = json.loads(args.config.read_text())
    cfg = protocol["base"]
    env = environment_report(args.sequence)
    if env["storage"]["free_bytes"] < env["storage"]["minimum_free_bytes"]:
        raise ValueError("Storage reserve")
    rt, _ = load_export(args.sequence / "3_RADAR/timestamp_radar.txt", 3)
    if args.max_scans is not None and args.max_scans < 200:
        raise ValueError("Smoke requires at least 200 scans")
    # Bound raw fitting before processing; a smoke test must not fit a long recording.
    if args.max_scans is not None and args.velocity_cache is None:
        rt = rt[: args.max_scans]
    rv, cov, inputs = get_velocity(args.sequence, rt, cfg, args.velocity_cache)
    if args.max_scans is not None:
        if args.max_scans < 200:
            raise ValueError("Smoke requires at least 200 scans")
        rt, rv, cov = rt[: args.max_scans], rv[: args.max_scans], cov[: args.max_scans]
    ti, a, g = load_raw_imu(args.sequence / "4_NAVIGATION/IMU.txt")
    calibration_path = args.calibration or args.sequence / "5_CALIBRATION_URBAN"
    ir, calibration = load_calibration(calibration_path)
    for path in [
        args.sequence / "4_NAVIGATION/IMU.txt",
        args.sequence / "3_RADAR/timestamp_radar.txt",
        *sorted(calibration_path.glob("*.txt")),
    ]:
        inputs[str(path)] = sha256(path)
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    sources = [
        Path(__file__),
        *Path("src/dsp_project").glob("*.py"),
        args.config,
        Path("pyproject.toml"),
        Path("uv.lock"),
    ]
    with ZipFile(output / "source_snapshot.zip", "x", compression=ZIP_DEFLATED) as z:
        for path in sources:
            z.write(path, str(path))
    report = {
        "protocol": protocol,
        "protocol_sha256": sha256(args.config),
        "environment": env,
        "calibration": calibration,
        "input_sha256": inputs,
        "source_sha256": {str(p): sha256(p) for p in sources},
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
    if args.velocity_cache:
        report["velocity_cache_sha256"] = {
            str(args.velocity_cache / p): sha256(args.velocity_cache / p)
            for p in ["report.json", "velocity.csv", "velocity_covariance.npz"]
        }
    (output / "frozen_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(output / "velocity_covariance.npz", time=rt, covariance=cov)
    with (output / "velocity.csv").open("x") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time", "method", "status", "vx", "vy", "vz"])
        writer.writerows([[stamp, "cauchy", "ok", *v] for stamp, v in zip(rt, rv, strict=True)])
    k, initial, _, _, _, init = moving_initialization(ti, a, g, rt, rv, cov, ir, cfg)
    report["initialization"] = init
    use = (ti >= ti[k]) & (ti <= rt[-1])
    t = ti[use]
    zero = np.zeros(3)
    observation_cache = {}

    def execute(method, mask, outage, label):
        tick = time.perf_counter()
        tilt, events, gains = None, [], None
        if method != "baseline" and method != "baseline_coast":
            aware = method.startswith("uncertainty")
            key = (label.split("__")[0], aware)
            if key not in observation_cache:
                settings = copy.deepcopy(cfg["tilt"])
                if aware:
                    settings["uncertainty"] = protocol["uncertainty"]
                obs, ev = gravity_observations(
                    ti,
                    a,
                    g,
                    zero,
                    zero,
                    rt[mask],
                    rv[mask],
                    cov[mask],
                    ir,
                    settings,
                    minimum_window_start=t[0],
                )
                observation_cache[key] = (obs[use], ev)
            tilt, events = observation_cache[key]
            gains = np.full(len(t), cfg["tilt"]["tilt_gain"])
            if "gain" in method:
                for e in events:
                    if e["accepted"]:
                        j = np.searchsorted(t, e["time"])
                        if j < len(t):
                            gains[j] *= e["gain_scale"]
            if outage:
                for e in events:
                    if e["accepted"]:
                        assert (
                            e["window_end"] < outage["start"] or e["window_start"] >= outage["end"]
                        )
                        assert e["window_start"] >= t[0]
        coast = method.endswith("_coast")
        limit = protocol["coast_max_age_s"] if coast else cfg["max_radar_age_s"]
        p, rot, age = reconstruct(
            t,
            a[use],
            g[use],
            initial,
            zero,
            zero,
            radar_time=rt[mask],
            radar_velocity=rv[mask],
            imu_from_radar=ir,
            max_radar_age=protocol["stress_max_age_s"] if outage else limit,
            inertial_coast_after_s=protocol["coast_after_s"] if coast else None,
            tilt_measurements=tilt,
            tilt_gain_history=gains,
            tilt_gain=cfg["tilt"]["tilt_gain"],
            max_tilt_correction_deg=cfg["tilt"]["max_correction_deg"],
        )
        support = age <= limit
        first_fail = np.flatnonzero(~support)
        # Operational fail-stop: a stress trajectory cannot silently restart after loss of support.
        continuous = support.copy()
        if len(first_fail):
            continuous[first_fail[0] :] = False
        if not np.isfinite(p).all():
            raise ValueError(f"Nonfinite output: {label}")
        np.savez_compressed(
            output / f"{label}.npz",
            time=t,
            position=p,
            quaternion_xyzw=rot.as_quat(),
            radar_age=age,
            age_support=support,
            continuous_support=continuous,
        )
        report["cases"][label] = {
            "method": method,
            "outage": outage,
            "tilt_decisions": events,
            "runtime_s": time.perf_counter() - tick,
            "max_position_step_m": float(np.linalg.norm(np.diff(p, axis=0), axis=1).max()),
            "operational_age_support_fraction": float(support.mean()),
            "operational_continuous_fraction": float(continuous.mean()),
            "first_unsupported_unix_s": float(t[first_fail[0]]) if len(first_fail) else None,
            "stress_continuation": bool(outage),
        }
        print(label, "saved", flush=True)
        (output / "inference_checkpoint.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )

    full = np.ones(len(rt), bool)
    for method in protocol["methods"]:
        execute(method, full, None, f"nominal__{method}")
    if args.outages:
        moving = np.flatnonzero(
            (np.linalg.norm(rv, axis=1) > protocol["outages"]["speed_threshold_m_s"])
            & (rt > t[0] + 2)
            & (rt < rt[-1] - 10)
        )
        if not len(moving):
            raise ValueError("No predeclared moving outage location")
        for location, quantile in enumerate(protocol["outages"]["moving_quantiles"]):
            start = float(rt[moving[int(quantile * (len(moving) - 1))]])
            for duration in protocol["outages"]["durations_s"]:
                end = start + duration
                mask = ~((rt >= start) & (rt < end))
                for method in protocol["methods"]:
                    execute(
                        method,
                        mask,
                        {"start": start, "end": end},
                        f"drop{location}_{duration:g}s__{method}",
                    )
    # Reference-free gravity variation/correlation diagnostic, not a fitted noise model.
    aware = report["cases"].get(
        "nominal__uncertainty_gain", report["cases"].get("nominal__uncertainty_gate")
    )
    if aware:
        events = [e for e in aware["tilt_decisions"] if "gravity_vector_end_imu_m_s2" in e]
        q = integrate_gyro(ti, g, zero)
        fixed = []
        for e in events:
            j = np.searchsorted(ti, e["time"])
            fixed.append(q[j].apply(e["gravity_vector_end_imu_m_s2"]))
        fixed = np.array(fixed)
        centered = fixed - fixed.mean(axis=0)
        diag = {
            "windows": len(events),
            "accepted": sum(e["accepted"] for e in events),
            "tilt_std_p05_p50_p95_deg": np.percentile(
                [e["tilt_std_deg"] for e in events], [5, 50, 95]
            ).tolist(),
            "gain_scale_p05_p50_p95": np.percentile(
                [e["gain_scale"] for e in events], [5, 50, 95]
            ).tolist(),
            "transported_gravity_component_std_m_s2": fixed.std(axis=0).tolist(),
            "lag1_component_correlation": [
                float(np.corrcoef(centered[:-1, j], centered[1:, j])[0, 1]) for j in range(3)
            ],
            "limitation": (
                "Trend/shared bias confound correlation; "
                "not stationary noise or independent attitude truth"
            ),
        }
        report["gravity_diagnostic"] = diag
    (output / "sensor_checkpoint.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    # Scoring only: no reference channels were used to generate any trajectory or observation.
    path = args.sequence / "4_NAVIGATION/RTK_GPS.txt"
    tg, fix = load_export(path, 6)
    ref = geodetic_enu(fix)
    report["input_sha256"][str(path)] = sha256(path)
    for label, c in report["cases"].items():
        with np.load(output / f"{label}.npz") as z:
            p = z["position"]
            m, aligned = evaluate_positions(
                t, p, Rotation.from_quat(z["quaternion_xyzw"]), tg, ref, ir[:3, :3] @ [0, 0, 1]
            )
        error = aligned["initial_aligned"] - aligned["reference"]
        m["height_rmse_m"] = float(np.sqrt(np.mean(error[:, 2] ** 2)))
        m["height_peak_abs_m"] = float(abs(error[:, 2]).max())
        c["metrics"] = m
        if c["outage"]:
            start, end = c["outage"].values()
            # The same initial scoring gauge applies to both relative increments.
            tq = aligned["time"]
            pp = aligned["initial_aligned"]
            gg = aligned["reference"]

            def delta(points, a, b, tq=tq):
                return np.array([np.interp(b, tq, col) - np.interp(a, tq, col) for col in points.T])

            c["outage_metrics"] = {
                "displacement_error_m": float(
                    np.linalg.norm(delta(pp, start, end) - delta(gg, start, end))
                ),
                "recovery_5s_error_m": float(
                    np.linalg.norm(delta(pp, end, end + 5) - delta(gg, end, end + 5))
                ),
                "warning": (
                    "Stress increments; operational recovery requires "
                    "continuous support to remain true"
                ),
            }
        if c["outage"] is None:
            np.savez_compressed(output / f"{label}_evaluation.npz", **aligned)
    report["runtime_s"] = time.perf_counter() - started
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    lines = [
        "# MSC radar/raw-IMU study",
        "",
        f"{args.sequence.name}: RTK antenna position proxy; unknown quality/lever/altitude datum. "
        + ("Partial smoke run." if args.max_scans else protocol.get("role", "")),
        "Outage outputs continue for stress comparison; "
        "continuous_support defines the operational fail-stop interval.",
        "",
        "| Case | Yaw ATE | 1/10-s increments | Height RMS/peak | Endpoint | Continuous % |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, c in report["cases"].items():
        m = c["metrics"]
        inc = m["position_increment_rmse_m"]
        local = "/".join(f"{inc[str(d)]:.3f}" if inc[str(d)] is not None else "NA" for d in [1, 10])
        lines.append(
            f"| {label} | {m['ate_yaw_translation_rmse_m']:.3f} | {local} | "
            f"{m['height_rmse_m']:.3f}/{m['height_peak_abs_m']:.3f} | "
            f"{m['endpoint_error_m']:.3f} | "
            f"{100 * c['operational_continuous_fraction']:.1f} |"
        )
    (output / "summary.md").write_text("\n".join(lines) + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for method in protocol["methods"]:
        if method.endswith("_coast"):
            continue
        with np.load(output / f"nominal__{method}_evaluation.npz") as z:
            error = z["initial_aligned"] - z["reference"]
            clock = z["time"] - z["time"][0]
            axes[0].plot(clock, error[:, 2], label=method)
            axes[1].plot(clock, np.linalg.norm(error[:, :2], axis=1), label=method)
    axes[0].set(xlabel="Elapsed (s)", ylabel="Height error versus RTK (m)")
    axes[0].legend(fontsize=8)
    axes[1].set(xlabel="Elapsed (s)", ylabel="Horizontal error versus RTK (m)")
    axes[1].legend(fontsize=8)
    fig.savefig(output / "comparison.png", dpi=150)
    print("Complete", len(report["cases"]), "cases", round(report["runtime_s"], 2), "s", flush=True)


if __name__ == "__main__":
    main()
