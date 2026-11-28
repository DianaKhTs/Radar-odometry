"""Development-only radar velocity comparison against an evaluation-only TLS reference."""

import csv
import json
import os
import platform
import resource
import subprocess
import time
from pathlib import Path

import numpy as np

from dsp_project.audit import sha256, timestamp_summary
from dsp_project.pcd import read_pcd
from dsp_project.reference import Reference
from dsp_project.snail import load_transforms, scan_paths
from dsp_project.velocity import fit_ransac_velocity, fit_robust_velocity, fit_velocity


def compare_velocity(sequence: Path, reference_path: Path, output: Path, seed: int = 0) -> dict:
    """Compare ARS548 methods, fixed scales, no tuning and no oracle estimator inputs.

    Reference associations use <=0.2 s brackets and exclude unsupported endpoints.
    Report common-support errors as well as each method's own valid support.
    Nonconvergent robust estimates are retained in CSV, excluded from metrics.
    """
    start = time.perf_counter()
    ref = Reference.load(reference_path)
    transforms = load_transforms(sequence / "tf_static.launch")
    body_from_lidar = transforms["base_link_T_PandarXT-32"]
    body_from_radar = transforms["base_link_T_ars548"]
    lidar_from_radar = np.linalg.solve(body_from_lidar, body_from_radar)
    paths = scan_paths(sequence / "ars548/points")
    times = np.array([float(p.stem) for p in paths])
    supported = ref.valid_times(times)
    paths = [p for p, valid in zip(paths, supported, strict=True) if valid]
    times = times[supported]
    if not len(paths):
        raise ValueError("No supported radar/reference overlap")
    truth = ref.radar_velocity(times, lidar_from_radar)
    output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    methods = ("ols", "wls_doppler", "cauchy", "welsch", "ransac")
    estimates = {name: np.full((len(paths), 3), np.nan) for name in methods}
    valid = {name: np.zeros(len(paths), dtype=bool) for name in methods}
    latency = {name: [] for name in methods}
    rows = []
    source = {str(p): sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True)
    for index, path in enumerate(paths):
        cloud = read_pcd(path)
        xyz = np.column_stack([cloud[f] for f in ("x", "y", "z")])
        d, sigma = cloud["doppler"], cloud["doppler_std"]
        keep = np.isfinite(xyz).all(axis=1) & np.isfinite(d) & (np.linalg.norm(xyz, axis=1) > 0)
        keep &= np.isfinite(sigma) & (sigma > 0)  # Same observation set for every method.
        xyz, d, sigma = xyz[keep], d[keep], sigma[keep]
        for method in methods:
            stamp = time.perf_counter()
            row = {"time": path.stem, "method": method, "status": "ok", "n_valid": len(d)}
            try:
                if method in ("ols", "wls_doppler"):
                    fit = fit_velocity(xyz, d, sigma if method == "wls_doppler" else None)
                elif method in ("cauchy", "welsch"):
                    fit, converged, iterations = fit_robust_velocity(
                        xyz, d, loss=method, loss_scale=0.25
                    )
                    row["iterations"] = iterations
                    if not converged:
                        row["status"] = "nonconverged"
                else:
                    fit = fit_ransac_velocity(xyz, d, rng=rng, threshold=0.25, trials=100)
                estimates[method][index] = fit.velocity
                valid[method][index] = row["status"] == "ok"
                for j, axis in enumerate("xyz"):
                    row[f"v{axis}"] = float(fit.velocity[j])
                    row[f"ref_v{axis}"] = float(truth[index, j])
            except ValueError as exc:
                row["status"] = str(exc)
            row["latency_ms"] = (time.perf_counter() - stamp) * 1000
            latency[method].append(row["latency_ms"])
            rows.append(row)
    common = np.logical_and.reduce(list(valid.values()))

    def metrics(error: np.ndarray) -> dict:
        if not len(error):
            return {"count": 0}
        norm = np.linalg.norm(error, axis=1)
        return {
            "count": len(error),
            "vector_rmse_m_s": float(np.sqrt(np.mean(norm**2))),
            "mean_vector_error_m_s": float(norm.mean()),
            "component_rmse_m_s": np.sqrt(np.mean(error**2, axis=0)).tolist(),
            "component_bias_m_s": error.mean(axis=0).tolist(),
            "vector_error_p95_m_s": float(np.percentile(norm, 95)),
        }

    report = {
        "purpose": "Framewise comparison; method parameters fixed, one RANSAC seed",
        "sequence": str(sequence),
        "reference": str(reference_path),
        "seed": seed,
        "scale_and_threshold_m_s": 0.25,
        "ransac_trials": 100,
        "irls_max_iterations": 50,
        "irls_relative_step_tolerance": 1e-7,
        "max_ref_bracket_s": 0.2,
        "time_shift_s": 0,
        "doppler_scale": 1,
        "reference_sha256": sha256(reference_path),
        "calibration_sha256": sha256(sequence / "tf_static.launch"),
        "archive_manifests": {
            str(p): json.loads(p.read_text())
            for p in sorted((sequence.parent.parent / "archives").glob("*.manifest.json"))
        },
        "source_sha256": source,
        "revision": revision.stdout.strip() or None,
        "git_status": dirty.stdout,
        "reference_sampling": timestamp_summary(ref.time),
        "reference_pose_derivative_vs_velocity_m_s_p50_p95_max": np.percentile(
            np.linalg.norm(np.gradient(ref.position, ref.time, axis=0) - ref.velocity, axis=1),
            [50, 95, 100],
        ).tolist(),
        "reference_deviations_p50_p95_max": np.percentile(
            np.loadtxt(reference_path.with_name("deviations.csv"), delimiter=",")[:, 1:],
            [50, 95, 100],
            axis=0,
        ).tolist(),
        "excluded_outside_reference": int((~supported).sum()),
        "common_support_count": int(common.sum()),
        "methods": {},
        "environment": {
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "numpy": np.__version__,
            "python": platform.python_version(),
            "threads": {
                k: os.environ.get(k)
                for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
            },
        },
    }
    for name in methods:
        error = estimates[name] - truth
        report["methods"][name] = {
            "failed_or_nonconverged": int((~valid[name]).sum()),
            "common": metrics(error[common]),
            "own_valid": metrics(error[valid[name]]),
            "opposite_sign_mean_vector_error_m_s": (
                float(
                    np.mean(
                        np.linalg.norm(-estimates[name][valid[name]] - truth[valid[name]], axis=1)
                    )
                )
                if valid[name].any()
                else None
            ),
            "latency_ms_p50_p95": np.percentile(latency[name], [50, 95]).tolist(),
        }
    with (output / "velocity.csv").open("x") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "time",
                "method",
                "status",
                "n_valid",
                "vx",
                "vy",
                "vz",
                "ref_vx",
                "ref_vy",
                "ref_vz",
                "iterations",
                "latency_ms",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    for j, axis in enumerate("xyz"):
        for name in ("ols", "cauchy", "welsch", "ransac"):
            axes[j].plot(times - times[0], estimates[name][:, j] - truth[:, j], label=name, lw=0.7)
        axes[j].set_ylabel(f"Radar v{axis} error [m/s]")
    axes[0].legend(ncol=4)
    axes[-1].set_xlabel("Time since first supported scan [s]")
    fig.suptitle("ARS548 vs TLS reference, with rotational lever arm; no scale/time fitting")
    fig.tight_layout()
    fig.savefig(output / "velocity_errors.png", dpi=130)
    plt.close(fig)
    report["runtime_s"] = time.perf_counter() - start
    report["peak_rss_mib_linux"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def compare_seeds(sequence: Path, reference: Path, output: Path, seeds: int) -> dict:
    """Repeat the fixed development protocol with seeds 0..seeds-1."""
    if seeds < 1:
        raise ValueError("At least one seed required")
    output.mkdir(parents=True, exist_ok=False)
    runs = [
        compare_velocity(sequence, reference, output / f"seed-{i:02d}", i) for i in range(seeds)
    ]
    summary = {
        "seeds": list(range(seeds)),
        "purpose": "development repeated-run variation",
        "methods": {},
    }
    for method in runs[0]["methods"]:
        rmse = [r["methods"][method]["common"]["vector_rmse_m_s"] for r in runs]
        summary["methods"][method] = {
            "vector_rmse_mean_m_s": float(np.mean(rmse)),
            "vector_rmse_std_m_s": float(np.std(rmse, ddof=1)) if seeds > 1 else None,
            "vector_rmse_min_max_m_s": [min(rmse), max(rmse)],
            "failed_or_nonconverged_per_seed": [
                r["methods"][method]["failed_or_nonconverged"] for r in runs
            ],
        }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary
