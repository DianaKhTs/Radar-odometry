"""Pilot reconstruction, separating estimation from TLS evaluation."""

import csv
import json
import subprocess
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from dsp_project.audit import sha256
from dsp_project.cli import environment_report
from dsp_project.evaluation import evaluate_trajectory
from dsp_project.reference import Reference
from dsp_project.snail import load_imu, load_transforms
from dsp_project.trajectory import reconstruct, stationary_initialization


def run_reconstruction(
    sequence: Path, velocity_csv: Path, reference_path: Path, output: Path, max_age: float = 0.6
) -> dict:
    """Five radar baselines and IMU-only, with common clock/initialization."""
    started = time.perf_counter()
    t, accel, gyro = load_imu(sequence / "mti3dk/imu.txt")
    transforms = load_transforms(sequence / "tf_static.launch")
    body_from_imu = transforms["base_link_T_mti3dk"]
    imu_from_radar = np.linalg.solve(body_from_imu, transforms["base_link_T_ars548"])
    with velocity_csv.open() as stream:
        rows = [
            {k: r[k] for k in ("time", "method", "status", "vx", "vy", "vz")}
            for r in csv.DictReader(stream)
        ]
    streams = {}
    for method in ("ols", "wls_doppler", "cauchy", "welsch", "ransac"):
        selected = [r for r in rows if r["method"] == method]
        if not selected or any(r["status"] != "ok" for r in selected):
            raise ValueError("Baseline requires complete converged velocity streams")
        streams[method] = (
            np.array([float(r["time"]) for r in selected]),
            np.array([[float(r["v" + a]) for a in "xyz"] for r in selected]),
        )
    warmup = t < t[0] + 10
    rt, rv = streams["cauchy"]
    initial, bg, ba = stationary_initialization(
        accel[warmup], gyro[warmup], rv[(rt >= t[0]) & (rt < t[0] + 10)]
    )
    start = max(t[0] + 10, max(ts[0] for ts, _ in streams.values()))
    end = min(t[-1], min(ts[-1] for ts, _ in streams.values()))
    use = (t >= start) & (t <= end)
    clock = t[use]
    estimates = {}
    output.mkdir(parents=True, exist_ok=False)
    paths = list(Path(__file__).parent.glob("*.py"))
    source_hashes = {str(p): sha256(p) for p in paths}
    revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True)
    with ZipFile(output / "source_snapshot.zip", "x", compression=ZIP_DEFLATED) as z:
        for p in paths:
            z.write(p, "src/dsp_project/" + p.name)
        for p in ("pyproject.toml", "uv.lock", "uv.toml", ".python-version"):
            z.write(p, p)
    # Persist independent estimator outputs before loading reference poses.
    for method in (*streams, "imu_only"):
        kw = (
            {}
            if method == "imu_only"
            else {
                "radar_time": streams[method][0],
                "radar_velocity": streams[method][1],
                "imu_from_radar": imu_from_radar,
                "max_radar_age": max_age,
            }
        )
        p, r, age = reconstruct(clock, accel[use], gyro[use], initial, bg, ba, **kw)
        estimates[method] = (p, r, age)
        np.savez_compressed(
            output / f"{method}.npz",
            time=clock,
            position=p,
            quaternion_xyzw=r.as_quat(),
            radar_age=age,
        )
    ref = Reference.load(reference_path)
    supported = ref.valid_times(clock)
    q = clock[supported] - ref.time[0]
    world_from_lidar = Slerp(ref.time - ref.time[0], ref.rotation)(q)
    lidar_from_imu = np.linalg.solve(transforms["base_link_T_PandarXT-32"], body_from_imu)
    gt_rotation = world_from_lidar * Rotation.from_matrix(lidar_from_imu[:3, :3])
    gt_position = np.column_stack([np.interp(q, ref.time - ref.time[0], p) for p in ref.position.T])
    gt_position += world_from_lidar.apply(lidar_from_imu[:3, 3])
    report = {
        "config": {
            "initialization_seconds": 10,
            "max_radar_age_s": max_age,
            "max_imu_gap_s": 0.03,
            "gravity_m_s2": 9.80665,
            "dropout_policy": "causal zero-order hold in radar axes; gyro continues",
            "imu": "mti3dk raw",
            "reference_role": "evaluation only; initial-pose and global SE3 alignment",
            "velocity_source": str(velocity_csv),
            "reference": str(reference_path),
        },
        "initialization": {
            "gyro_bias_rad_s": bg.tolist(),
            "accel_consistency_correction_m_s2": ba.tolist(),
            "rotation_xyzw": initial.as_quat().tolist(),
        },
        "source_sha256": source_hashes,
        "revision": revision.stdout.strip() or None,
        "git_status": status.stdout,
        "input_sha256": {
            str(p): sha256(p)
            for p in (
                velocity_csv,
                reference_path,
                sequence / "mti3dk/imu.txt",
                sequence / "tf_static.launch",
            )
        },
        "environment": environment_report(sequence),
        "methods": {},
    }
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(gt_position[:, 0], gt_position[:, 1], "k--", label="TLS reference")
    for method, (p, r, age) in estimates.items():
        metrics, aligned = evaluate_trajectory(
            clock[supported], p[supported], r[supported], gt_position, gt_rotation
        )
        metrics["max_radar_age_s"] = float(np.nanmax(age)) if method != "imu_only" else None
        metrics["fraction_radar_age_over_0p15s"] = (
            float(np.mean(age > 0.15)) if method != "imu_only" else None
        )
        report["methods"][method] = metrics
        if method != "imu_only":
            axes[0].plot(aligned[:, 0], aligned[:, 1], label=method, lw=0.9)
        error = np.linalg.norm(aligned - gt_position, axis=1)
        axes[1].semilogy(
            clock[supported] - clock[supported][0], np.maximum(error, 1e-6), label=method
        )
    axes[0].set(xlabel="World x [m]", ylabel="World y [m]", title="Initial-pose aligned radar/gyro")
    axes[0].axis("equal")
    axes[0].legend()
    axes[1].set(
        xlabel="Elapsed time [s]",
        ylabel="Position error [m]",
        title="Includes IMU-only dead reckoning",
    )
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output / "trajectories.png", dpi=140)
    plt.close(fig)
    report["runtime_s"] = time.perf_counter() - started
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
