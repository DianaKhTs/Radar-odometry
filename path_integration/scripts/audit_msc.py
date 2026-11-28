"""MSC raw-export audit and reference-free velocity smoke test; no trajectory scoring."""

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
import numpy as np

from dsp_project.audit import sha256, timestamp_summary
from dsp_project.cli import environment_report
from dsp_project.mscrad4r import load_export, load_raw_imu, native_rays
from dsp_project.pcd import read_pcd
from dsp_project.velocity import fit_robust_velocity

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sequence", type=Path)
    ap.add_argument("--calibration", type=Path, help="Sequence-specific calibration folder")
    ap.add_argument("--max-scans", type=int)
    ap.add_argument(
        "--scan-wait-s",
        type=float,
        default=0,
        help="Allow this long for each missing scan during an active acquisition",
    )
    ap.add_argument("--robust-scale", type=float, default=0.25)
    ap.add_argument("--max-iterations", type=int, default=50)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.max_scans is not None and args.max_scans < 1:
        raise ValueError("Positive scan limit required")
    if not np.isfinite(args.scan_wait_s) or not 0 <= args.scan_wait_s <= 120:
        ap.error("Scan wait must be between 0 and 120 seconds")
    root = args.sequence
    start = time.perf_counter()
    rt, _ = load_export(root / "3_RADAR/timestamp_radar.txt", 3)
    ti, a, g = load_raw_imu(root / "4_NAVIGATION/IMU.txt")
    gt, fix = load_export(root / "4_NAVIGATION/RTK_GPS.txt", 6)
    paths = [root / "3_RADAR/PCD" / f"{i:06d}.pcd" for i in range(len(rt))]
    if args.max_scans:
        paths = paths[: args.max_scans]
    if not args.scan_wait_s and not all(p.exists() for p in paths):
        raise ValueError("Requested radar scans are not all installed")
    args.output.mkdir(parents=True, exist_ok=False)
    fields = [
        "index",
        "time",
        "points",
        "vx",
        "vy",
        "vz",
        "speed",
        "converged",
        "iterations",
        "condition",
        "ray_error_max",
        "range_error_max_m",
        "doppler_median",
        "power_median",
        "projected_beta_p05_deg",
        "projected_beta_p95_deg",
        "denoised_fraction",
        "runtime_s",
    ]
    results = []
    hashes = {}
    with (args.output / "velocity_audit.csv").open("x") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for i, path in enumerate(paths):
            deadline = time.monotonic() + args.scan_wait_s
            while not path.is_file():
                if time.monotonic() >= deadline:
                    raise ValueError(f"Requested radar scan is unavailable: {path}")
                time.sleep(0.25)
            began = time.perf_counter()
            cloud = read_pcd(path)
            hashes[str(path)] = sha256(path)
            needed = ["x", "y", "z", "alpha", "beta", "range", "doppler", "power"]
            if not set(needed) <= set(cloud.dtype.names):
                raise ValueError(f"Missing required radar fields: {path}")
            if not all(np.isfinite(cloud[k]).all() for k in needed) or np.any(cloud["range"] <= 0):
                raise ValueError(f"Nonfinite or zero-range detections: {path}")
            xyz = np.column_stack([cloud[k] for k in "xyz"])
            norm = np.linalg.norm(xyz, axis=1)
            ray = native_rays(cloud)
            fit, converged, iterations = fit_robust_velocity(
                xyz,
                cloud["doppler"],
                loss_scale=args.robust_scale,
                max_iterations=args.max_iterations,
            )
            row = dict(zip(["vx", "vy", "vz"], fit.velocity.tolist(), strict=True))
            row.update(
                index=i,
                time=float(rt[i]),
                points=len(cloud),
                speed=float(np.linalg.norm(fit.velocity)),
                converged=bool(converged),
                iterations=iterations,
                condition=fit.condition,
                ray_error_max=float(np.linalg.norm(xyz / norm[:, None] - ray, axis=1).max()),
                range_error_max_m=float(abs(norm - cloud["range"]).max()),
                doppler_median=float(np.median(cloud["doppler"])),
                power_median=float(np.median(cloud["power"])),
                projected_beta_p05_deg=float(np.percentile(cloud["beta"], 5)),
                projected_beta_p95_deg=float(np.percentile(cloud["beta"], 95)),
                denoised_fraction=float(np.mean(cloud["denoiseFlag"])),
                runtime_s=time.perf_counter() - began,
            )
            writer.writerow(row)
            results.append(row)
    # A strict descriptive radar-stop screen, not covariance-aware certification.
    speeds = np.array([r["speed"] for r in results])
    times = rt[: len(results)]
    windows = []
    for end in times[times >= max(ti[0], times[0]) + 5]:
        use = (times > end - 5) & (times <= end)
        if times[use][-1] - times[use][0] < 4.8 or np.max(np.diff(times[use])) > 0.2:
            continue
        p95 = float(np.percentile(speeds[use], 95))
        windows.append((float(end), p95))
    eligible = [t for t, p95 in windows if p95 <= 0.05]
    initial = ti <= ti[0] + 5
    # Reference integrity diagnostics only; never feeds velocity fitting.
    xy = (fix[:, :2] - fix[0, :2]) * [111320, 111320 * np.cos(np.deg2rad(fix[0, 0]))]
    displacement5 = float(np.linalg.norm(xy[np.searchsorted(gt, gt[0] + 5)]))
    sources = [
        Path(__file__),
        *Path("src/dsp_project").glob("*.py"),
        Path("uv.lock"),
        Path("pyproject.toml"),
    ]
    with ZipFile(args.output / "source_snapshot.zip", "x", compression=ZIP_DEFLATED) as z:
        for p in sources:
            z.write(p, str(p.resolve().relative_to(Path.cwd())))
    metadata = [
        root / "3_RADAR/timestamp_radar.txt",
        root / "4_NAVIGATION/IMU.txt",
        root / "4_NAVIGATION/RTK_GPS.txt",
        *sorted((args.calibration or root / "5_CALIBRATION_URBAN").glob("*.txt")),
    ]
    revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True)
    report = {
        "revision": revision.stdout.strip() if revision.returncode == 0 else None,
        "working_tree_dirty": bool(status.stdout.strip()),
        "robust_scale_m_s": args.robust_scale,
        "max_iterations": args.max_iterations,
        "scan_wait_s": args.scan_wait_s,
        "purpose": (
            "Raw data QA and reference-free native-axis velocity; no accuracy/trajectory claims"
        ),
        "partial": len(paths) != len(rt),
        "scans_checked": len(paths),
        "radar": timestamp_summary(rt),
        "imu": timestamp_summary(ti),
        "rtk": timestamp_summary(gt),
        "environment": environment_report(root),
        "source_sha256": {str(p): sha256(p) for p in sources},
        "input_sha256": {str(p): sha256(p) for p in metadata},
        "radar_sha256": hashes,
        "schema": list(cloud.dtype.names),
        "native_xyz_convention": (
            "alpha=atan2(x,z), beta=atan(y/z); fit native XYZ/range, no cloud transform"
        ),
        "doppler_policy": (
            "Use named doppler; no power swap. Sign d=-u.v is a hypothesis "
            "pending independent motion validation."
        ),
        "initial_imu_5s": {
            "accel_mean_m_s2": a[initial].mean(axis=0).tolist(),
            "accel_std_m_s2": a[initial].std(axis=0).tolist(),
            "gyro_mean_rad_s": g[initial].mean(axis=0).tolist(),
            "gyro_std_rad_s": g[initial].std(axis=0).tolist(),
        },
        "radar_stop_screen": {
            "window_s": 5,
            "p95_speed_limit_m_s": 0.05,
            "passing_windows": len(eligible),
            "first_passing_end_unix_s": min(eligible) if eligible else None,
            "minimum_window_p95_speed_m_s": min(v for _, v in windows) if windows else None,
            "note": (
                "Descriptive screen only; no calibrated velocity covariance "
                "or stationary initialization established"
            ),
        },
        "rtk_reference": {
            "columns": "index/sec/nsec/latitude/longitude/altitude; no fix quality or covariance",
            "first_5s_horizontal_displacement_m": displacement5,
            "endpoint_horizontal_separation_m": float(np.linalg.norm(xy[-1])),
            "endpoint_height_difference_m": float(fix[-1, 2] - fix[0, 2]),
            "note": (
                "Endpoints are not verified identical poses; "
                "differences are not proven closure errors"
            ),
        },
        "summary": {
            "converged_scans": sum(r["converged"] for r in results),
            "max_ray_error": max(r["ray_error_max"] for r in results),
            "max_range_error_m": max(r["range_error_max_m"] for r in results),
            "speed_p05_p50_p95_m_s": np.percentile(speeds, [5, 50, 95]).tolist(),
            "scan_runtime_p50_p95_s": np.percentile(
                [r["runtime_s"] for r in results], [50, 95]
            ).tolist(),
        },
        "runtime_s": time.perf_counter() - start,
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), layout="constrained")
    for axis in "xyz":
        axes[0].plot(times - times[0], [r["v" + axis] for r in results], label=axis)
    axes[0].set(
        ylabel="Native radar velocity (m/s)",
        title="MSC Urban A0: exploratory Doppler fits; no GT inputs",
    )
    axes[0].legend()
    axes[1].plot(times - times[0], speeds)
    axes[1].set(xlabel="Time since first radar scan (s)", ylabel="Speed (m/s)")
    fig.savefig(args.output / "velocity_audit.png", dpi=140)
    print(
        json.dumps(
            {k: report[k] for k in ["scans_checked", "summary", "radar_stop_screen", "runtime_s"]},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
