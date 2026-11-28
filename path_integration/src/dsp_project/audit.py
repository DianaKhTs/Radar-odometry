"""Streaming input audit and preliminary OLS diagnostic for a SNAIL export."""

import csv
import hashlib
import json
import os
import platform
import resource
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from dsp_project.pcd import read_pcd
from dsp_project.snail import load_imu, load_transforms, scan_paths
from dsp_project.velocity import fit_robust_velocity, fit_velocity


def timestamp_summary(stamps: np.ndarray) -> dict:
    """Describe gaps relative to the measured median; no samples are excluded."""
    delta = np.diff(stamps)
    return {
        "count": len(stamps),
        "start_unix_s": float(stamps[0]),
        "end_unix_s": float(stamps[-1]),
        "duration_s": float(stamps[-1] - stamps[0]),
        "start_utc": datetime.fromtimestamp(float(stamps[0]), UTC).isoformat(),
        "median_rate_hz": float(1 / np.median(delta)),
        "average_rate_hz": float((len(stamps) - 1) / (stamps[-1] - stamps[0])),
        "period_p05_p50_p95_s": np.percentile(delta, [5, 50, 95]).tolist(),
        "max_gap_s": float(delta.max()),
        "gaps_over_3_median_periods": int(np.sum(delta > 3 * np.median(delta))),
    }


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def audit_sequence(
    sequence: Path,
    output: Path,
    robust_scale: float | None = None,
    radar_streams: tuple[str, ...] = ("ars548/points", "eagleg7/pcl", "eagleg7/enhanced"),
) -> dict:
    """Audit explicitly selected radar streams and raw IMUs; never read IMU attitude.

    OLS uses all finite XYZ/Doppler observations with positive range, with no
    outlier rejection. Its sign is a hypothesis pending independent reference
    validation. Scan failures are recorded and no velocity covariance is claimed.
    """
    started = time.perf_counter()
    if robust_scale is not None and (not np.isfinite(robust_scale) or robust_scale <= 0):
        raise ValueError("Robust scale must be positive and finite")
    if (
        "ars548/points" not in radar_streams
        or len(set(radar_streams)) != len(radar_streams)
        or not set(radar_streams) <= {"ars548/points", "eagleg7/pcl", "eagleg7/enhanced"}
    ):
        raise ValueError("Unique supported streams including primary ARS548 required")
    output.mkdir(parents=True, exist_ok=False)
    transforms = load_transforms(sequence / "tf_static.launch")
    source_root = Path.cwd()
    source_paths = sorted(Path(__file__).resolve().parent.glob("*.py"))
    source_paths += [
        source_root / p for p in ("pyproject.toml", "uv.lock") if (source_root / p).exists()
    ]
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=source_root, capture_output=True, text=True
    )
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=source_root, capture_output=True, text=True
    )
    report = {
        "sequence_path": str(sequence.resolve()),
        "purpose": "Input QA and preliminary radar-origin OLS; not trajectory/accuracy evaluation",
        "doppler_assumption": "positive away; not independently validated on this recording",
        "gap_diagnostic": "3 times median period, descriptive only",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "logical_cpu_count": os.cpu_count(),
        "threads": {
            k: os.environ.get(k)
            for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
        "revision": revision.stdout.strip() if revision.returncode == 0 else None,
        "git_status": status.stdout if status.returncode == 0 else None,
        "source_sha256": {str(p): sha256(p) for p in source_paths},
        "ars548_cauchy_scale_m_s": robust_scale,
        "transforms_parent_from_child": {name: t.tolist() for name, t in transforms.items()},
        "input_metadata_sha256": {"tf_static.launch": sha256(sequence / "tf_static.launch")},
        "imu": {},
        "radar": {},
        "selected_radar_streams": list(radar_streams),
        "reference": "TLS/PGO reference files absent from sequence export; GNSS/INS fixes not used",
    }
    archive_manifest = (
        sequence.parent.parent
        / "archives"
        / f"{sequence.parent.name}-{sequence.name}.manifest.json"
    )
    if archive_manifest.exists():
        report["archive_provenance"] = json.loads(archive_manifest.read_text())
    for sensor in ("mti3dk", "x36d", "zed2i"):
        path = sequence / sensor / "imu.txt"
        try:
            stamps, accel, gyro = load_imu(path)
        except ValueError as exc:
            # Independent sensors can fail QA without hiding usable primary data.
            # Preserve every raw sample and explicitly report why it is unusable.
            raw = np.loadtxt(path, ndmin=2)
            report["input_metadata_sha256"][str(path.relative_to(sequence))] = sha256(path)
            report["imu"][sensor] = {
                "status": "invalid",
                "reason": str(exc),
                "rows": len(raw),
                "duplicate_timestamps": int(np.sum(np.diff(raw[:, 0]) == 0)),
                "backward_timestamps": int(np.sum(np.diff(raw[:, 0]) < 0)),
            }
            continue
        report["input_metadata_sha256"][str(path.relative_to(sequence))] = sha256(path)
        report["imu"][sensor] = {
            "status": "valid",
            **timestamp_summary(stamps),
            "acceleration_norm_p05_p50_p95_m_s2": np.percentile(
                np.linalg.norm(accel, axis=1), [5, 50, 95]
            ).tolist(),
            "gyro_norm_p05_p50_p95_rad_s": np.percentile(
                np.linalg.norm(gyro, axis=1), [5, 50, 95]
            ).tolist(),
            "first_2s_acceleration_mean_m_s2": accel[stamps < stamps[0] + 2].mean(axis=0).tolist(),
            "first_2s_gyro_mean_rad_s": gyro[stamps < stamps[0] + 2].mean(axis=0).tolist(),
            "initial_stationarity": "not established; means are diagnostics, not bias calibration",
        }
    plot_rows = None
    for stream_name in radar_streams:
        paths = scan_paths(sequence / stream_name)
        stamps = np.array([float(p.stem) for p in paths])
        report["input_metadata_sha256"][f"{stream_name}/times.txt"] = sha256(
            sequence / stream_name / "times.txt"
        )
        counts, fields, extrema, rows = [], None, {}, []
        for path in paths:
            cloud = read_pcd(path)
            if fields is None:
                fields = list(cloud.dtype.names)
            if list(cloud.dtype.names) != fields:
                raise ValueError(f"Changing PCD schema: {path}")
            counts.append(len(cloud))
            for field in fields:
                values = cloud[field]
                finite = values[np.isfinite(values)]
                entry = extrema.setdefault(
                    field, {"min": None, "max": None, "nonfinite": 0, "zero": 0}
                )
                entry["nonfinite"] += int(np.sum(~np.isfinite(values)))
                entry["zero"] += int(np.sum(values == 0))
                if len(finite):
                    entry["min"] = (
                        float(finite.min())
                        if entry["min"] is None
                        else min(entry["min"], float(finite.min()))
                    )
                    entry["max"] = (
                        float(finite.max())
                        if entry["max"] is None
                        else max(entry["max"], float(finite.max()))
                    )
            xyz = np.column_stack([cloud[f] for f in ("x", "y", "z")])
            doppler = cloud["doppler" if "doppler" in fields else "Doppler"]
            valid = (
                np.isfinite(xyz).all(axis=1)
                & np.isfinite(doppler)
                & (np.linalg.norm(xyz, axis=1) > 0)
            )
            row = {
                "time_unix_s": path.stem,
                "n_points": len(cloud),
                "n_valid": int(valid.sum()),
                "status": "ok",
            }
            try:
                fit = fit_velocity(xyz[valid], doppler[valid])
                row.update(
                    dict(zip(("vx_m_s", "vy_m_s", "vz_m_s"), fit.velocity.tolist(), strict=True))
                )
                row.update(
                    condition=fit.condition,
                    residual_rms_m_s=float(np.sqrt(np.mean(fit.residuals**2))),
                )
            except ValueError as exc:
                row["status"] = str(exc)
            if robust_scale is not None and stream_name == "ars548/points":
                try:
                    robust, converged, iterations = fit_robust_velocity(
                        xyz[valid], doppler[valid], loss_scale=robust_scale
                    )
                    row.update(
                        cauchy_status="ok",
                        cauchy_vx=robust.velocity[0],
                        cauchy_vy=robust.velocity[1],
                        cauchy_vz=robust.velocity[2],
                        cauchy_converged=converged,
                        cauchy_iterations=iterations,
                    )
                except ValueError as exc:
                    row["cauchy_status"] = str(exc)
            rows.append(row)
        with (output / f"{stream_name.replace('/', '_')}_ols.csv").open("x") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "time_unix_s",
                    "n_points",
                    "n_valid",
                    "status",
                    "vx_m_s",
                    "vy_m_s",
                    "vz_m_s",
                    "condition",
                    "residual_rms_m_s",
                ]
                + (
                    [
                        "cauchy_status",
                        "cauchy_vx",
                        "cauchy_vy",
                        "cauchy_vz",
                        "cauchy_converged",
                        "cauchy_iterations",
                    ]
                    if robust_scale is not None and stream_name == "ars548/points"
                    else []
                ),
            )
            writer.writeheader()
            writer.writerows(rows)
        report["radar"][stream_name] = {
            **timestamp_summary(stamps),
            "fields": fields,
            "points_p05_p50_p95": np.percentile(counts, [5, 50, 95]).tolist(),
            "field_statistics": extrema,
            "ols_failed_scans": sum(row["status"] != "ok" for row in rows),
        }
        if stream_name == "ars548/points":
            plot_rows = rows
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axes = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
    for row in plot_rows:
        if row["status"] != "ok":
            continue
        t = float(row["time_unix_s"]) - float(plot_rows[0]["time_unix_s"])
        axes[0].plot(t, row["vx_m_s"], ".", color="C0", markersize=1)
        axes[1].plot(t, row["vz_m_s"], ".", color="C0", markersize=1)
        if row.get("cauchy_status") == "ok":
            axes[1].plot(t, row["cauchy_vz"], ".", color="C3", markersize=1)
        axes[2].plot(t, row["condition"], ".", color="C1", markersize=1)
        axes[3].plot(t, row["residual_rms_m_s"], ".", color="C2", markersize=1)
    axes[0].set_ylabel("Radar vx [m/s]")
    axes[1].set_ylabel("Radar vz [m/s]")
    axes[1].set_title("Blue: OLS; red: Cauchy (if requested)", fontsize=9)
    axes[2].set_ylabel("Condition number")
    axes[3].set_ylabel("Doppler RMS [m/s]")
    axes[3].set_xlabel("Time since first ARS548 scan [s]")
    figure.suptitle("ARS548 OLS input diagnostic; no reference comparison")
    figure.tight_layout()
    figure.savefig(output / "ars548_diagnostic.png", dpi=130)
    plt.close(figure)
    report["runtime_s"] = time.perf_counter() - started
    report["peak_rss_mib_linux"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    (output / "audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
