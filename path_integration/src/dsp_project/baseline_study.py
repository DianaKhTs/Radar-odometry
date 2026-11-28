"""Bounded baseline/ESKF ablations on development data; references evaluate only."""

import csv
import json
import resource
import time
import tomllib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from dsp_project.audit import sha256
from dsp_project.cli import environment_report
from dsp_project.evaluation import evaluate_trajectory
from dsp_project.fusion_experiment import filter_stream
from dsp_project.reference import Reference
from dsp_project.snail import load_imu, load_transforms
from dsp_project.stationarity import (
    baseline_stop_inputs,
    detect_stops,
    initialize_first_stationary,
    initialize_stationary,
)
from dsp_project.trajectory import reconstruct


def noise_cases(noise: np.ndarray, multiplier: float) -> dict[str, tuple[np.ndarray, bool]]:
    """One predeclared factor at a time; densities, not variances, are multiplied."""
    if noise.shape != (12,) or not np.isfinite(noise).all() or np.any(noise < 0):
        raise ValueError("Twelve finite nonnegative noise densities required")
    if not np.isfinite(multiplier) or multiplier <= 0:
        raise ValueError("Positive finite noise multiplier required")
    cases = {"eskf": (noise.copy(), False)}
    for i, name in enumerate(["accel", "gyro", "gyro_bias_rw", "accel_bias_rw"]):
        variant = noise.copy()
        variant[3 * i : 3 * i + 3] *= multiplier
        cases["eskf_" + name + "_x10"] = (variant, False)
    cases["eskf_all_x10"] = (noise * multiplier, False)
    cases["eskf_fixed_gyro_bias"] = (noise.copy(), True)
    cases["eskf_all_x10_fixed_gyro_bias"] = (noise * multiplier, True)
    return cases


def outage_metrics(
    t: np.ndarray,
    p: np.ndarray,
    r: Rotation,
    gt: np.ndarray,
    gr: Rotation,
    full_position: np.ndarray,
    start: float,
    end: float,
    recovery: float,
) -> dict:
    """Fixed outage/recovery intervals; no fitted trajectory alignment or scale."""

    def displacement_error(a: float, b: float) -> float:
        def position_at(points: np.ndarray, stamp: float) -> np.ndarray:
            return np.array([np.interp(stamp, t, c) for c in points.T])

        local = t - t[0]
        estimate = Slerp(local, r)(a - t[0]).inv().apply(position_at(p, b) - position_at(p, a))
        reference = Slerp(local, gr)(a - t[0]).inv().apply(position_at(gt, b) - position_at(gt, a))
        return float(np.linalg.norm(estimate - reference))

    use = (t >= start) & (t <= end + recovery)
    deviation = np.linalg.norm((p - p[0]) - (full_position - full_position[0]), axis=1)
    return {
        "outage_displacement_error_m": displacement_error(start, end),
        "recovery_displacement_error_m": displacement_error(end, end + recovery),
        "max_deviation_from_unmasked_m": float(deviation[use].max()),
        "final_deviation_from_unmasked_m": float(deviation[-1]),
    }


def run_baseline_study(
    sequence: Path,
    reference_path: Path,
    velocities: Path,
    covariance_path: Path,
    config_path: Path,
    stationarity_path: Path,
    study_path: Path,
    output: Path,
    frozen_test: bool = False,
    first_stationary_init: bool = False,
) -> dict:
    """Run matched full trajectories and masked-radar stress tests, then evaluate."""
    started = time.perf_counter()
    if frozen_test and first_stationary_init:
        raise ValueError(
            "Revised initialization cannot be labelled as the frozen held-out protocol"
        )
    cfg, stop, study = [
        tomllib.loads(p.read_text()) for p in [config_path, stationarity_path, study_path]
    ]
    ti, acc, gyro = load_imu(sequence / "mti3dk/imu.txt")
    transforms = load_transforms(sequence / "tf_static.launch")
    bi = transforms["base_link_T_mti3dk"]
    ir = np.linalg.solve(bi, transforms["base_link_T_ars548"])
    with velocities.open() as stream:
        rows = [row for row in csv.DictReader(stream) if row["method"] == "cauchy"]
    if not rows or any(row["status"] != "ok" for row in rows):
        raise ValueError("Usable Cauchy velocity stream required")
    rt = np.array([float(row["time"]) for row in rows])
    rv = np.array([[float(row["v" + a]) for a in "xyz"] for row in rows])
    with np.load(covariance_path) as saved:
        covariance = saved["expanded_covariance"].copy()
        if not np.array_equal(rt, saved["time"]):
            raise ValueError("Velocity/covariance timestamps differ")
    requested_stop = stop.copy()
    if first_stationary_init:
        initial, bg, ba, initialization, stop = initialize_first_stationary(
            ti, acc, gyro, rt, rv, covariance, stop
        )
    else:
        initial, bg, ba, initialization = initialize_stationary(
            ti, acc, gyro, rt, rv, covariance, stop
        )
    prior = np.array(initialization["state_covariance"])
    use = (ti >= ti[0] + stop["initialization_end_s"]) & (ti >= rt[0]) & (ti <= rt[-1])
    t, a, g = ti[use], acc[use], gyro[use]
    initial_gyro_cov = np.cov(gyro[ti < ti[0] + stop["initialization_end_s"]].T)
    noise = np.repeat(
        [cfg[k] for k in ["accel_density", "gyro_density", "gyro_bias_rw", "accel_bias_rw"]], 3
    )
    cases = noise_cases(noise, study["noise_density_multiplier"])
    if frozen_test or first_stationary_init:
        cases = {name: cases[name] for name in ["eskf", "eskf_all_x10"]}
    baseline_names = [
        "radar_gyro",
        "radar_gyro_stop_bias",
        "radar_gyro_stop_tilt",
        "radar_gyro_stop_both",
    ]
    durations = study["dropout_durations_s"]
    if (
        not durations
        or min(durations) <= 0
        or max(durations) + 0.2 > study["dropout_baseline_age_limit_s"]
    ):
        raise ValueError("Dropout durations exceed declared stress age limit")
    output.mkdir(parents=True, exist_ok=False)
    inputs = [
        velocities,
        covariance_path,
        reference_path,
        sequence / "mti3dk/imu.txt",
        sequence / "tf_static.launch",
        config_path,
        stationarity_path,
        study_path,
    ]
    sources = list(Path(__file__).parent.glob("*.py"))
    with ZipFile(output / "source_snapshot.zip", "x", compression=ZIP_DEFLATED) as archive:
        for path in sources:
            archive.write(path, "src/dsp_project/" + path.name)
        for path in [
            config_path,
            stationarity_path,
            study_path,
            Path("pyproject.toml"),
            Path("uv.lock"),
        ]:
            archive.write(path, str(path))
    report = {
        "config": cfg,
        "stationarity_config": stop,
        "requested_stationarity_config": requested_stop,
        "study_config": study,
        "environment": environment_report(sequence),
        "initialization": initialization,
        "input_sha256": {str(p): sha256(p) for p in inputs},
        "source_sha256": {str(p): sha256(p) for p in sources},
        "information_policy": (
            "Raw gyro/accel and Cauchy radar only; reference loaded after all "
            "non-oracle cases saved. "
            + (
                "Frozen held-out protocol; no retuning."
                if frozen_test
                else "Revised development, no untouched-test claim."
            )
        ),
        "frozen_test": frozen_test,
        "first_stationary_init": first_stationary_init,
        "selected_methods": baseline_names + list(cases),
        "methods": {},
        "dropouts": {},
    }
    (output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    records = {}

    def stop_inputs(keep: np.ndarray, label: str) -> tuple[np.ndarray, np.ndarray, list[dict]]:
        flags, evidence = detect_stops(
            ti, acc, gyro, rt[keep], rv[keep], covariance[keep], bg, stop
        )
        (output / f"{label}_stop_decisions.json").write_text(json.dumps(evidence, indent=2) + "\n")
        return baseline_stop_inputs(
            t, rt[keep], flags, evidence, bg, prior[9:12, 9:12], cfg["gyro_bias_rw"], stop
        )

    def run_case(
        name: str, method: str, keep: np.ndarray, corrections: tuple, stress: bool
    ) -> None:
        begin = time.perf_counter()
        history, tilt, stop_updates = corrections
        arrays = {}
        if method in baseline_names:
            p, r, age = reconstruct(
                t,
                a,
                g,
                initial,
                bg,
                ba,
                radar_time=rt[keep],
                radar_velocity=rv[keep],
                imu_from_radar=ir,
                max_radar_age=study["dropout_baseline_age_limit_s"] if stress else 0.6,
                gyro_bias_history=history if method.endswith(("bias", "both")) else None,
                tilt_measurements=tilt if method.endswith(("tilt", "both")) else None,
                tilt_gain=study["tilt_gain"],
                max_tilt_correction_deg=study["max_tilt_correction_deg"],
            )
            arrays["radar_age"] = age
            arrays["biases"] = (
                history if method.endswith(("bias", "both")) else np.tile(bg, (len(t), 1))
            )
            diag = {
                "age_limit_violations_above_0p6s": int(np.sum(age > 0.6)),
                "max_radar_age_s": float(age.max()),
                "gyro_bias_updates": stop_updates if method.endswith(("bias", "both")) else [],
                "tilt_updates": int(np.isfinite(tilt[:, 0]).sum())
                if method.endswith(("tilt", "both"))
                else 0,
            }
        else:
            densities, freeze = cases[method]
            p, r, diag = filter_stream(
                t,
                a,
                g,
                rt[keep],
                rv[keep],
                covariance[keep],
                initial,
                bg,
                ba,
                ir,
                densities,
                initial_gyro_cov,
                cfg["nis_gate"],
                freeze_gyro_bias=freeze,
                initial_covariance=prior,
            )
            arrays["biases"] = diag.pop("bias_history")
            updates = diag.pop("updates")
            for key in ["time", "nis", "accepted", "innovation"]:
                arrays["radar_update_" + key] = np.array([u[key] for u in updates])
            innovations = arrays["radar_update_innovation"]
            diag["summary"] = {
                "attempted": len(updates),
                "accepted": sum(u["accepted"] for u in updates),
                "nis_p50_p95": np.percentile(arrays["radar_update_nis"], [50, 95]).tolist(),
                "innovation_lag1_correlation": [
                    float(np.corrcoef(e[:-1], e[1:])[0, 1]) for e in innovations.T
                ],
            }
        diag["runtime_s"] = time.perf_counter() - begin
        np.savez_compressed(
            output / f"{name}.npz", time=t, position=p, quaternion_xyzw=r.as_quat(), **arrays
        )
        (output / f"{name}_diagnostics.json").write_text(
            json.dumps(diag, indent=2, allow_nan=False) + "\n"
        )
        records[name] = {"method": method, "diagnostics": diag}

    keep = np.ones(len(rt), bool)
    corrections = stop_inputs(keep, "full")
    for method in baseline_names + list(cases):
        run_case(method, method, keep, corrections, False)
    report["resources_before_dropouts"] = environment_report(sequence)
    storage = report["resources_before_dropouts"]["storage"]
    if storage["free_bytes"] < storage["minimum_free_bytes"]:
        raise ValueError("Insufficient free storage before dropout stage; full cases retained")
    moving = np.flatnonzero(
        (np.linalg.norm(rv, axis=1) > study["dropout_motion_threshold_m_s"])
        & (rt > t[0] + 2)
        & (rt < t[-1] - max(durations) - study["dropout_recovery_s"])
    )
    if not len(moving):
        raise ValueError("No input-defined moving interval available for dropout testing")
    for location, q in enumerate(study["dropout_moving_quantiles"]):
        if not 0 < q < 1:
            raise ValueError("Interior dropout quantiles required")
        start = float(rt[moving[int(q * (len(moving) - 1))]])
        for duration in durations:
            label = f"drop{location}_{duration:g}s"
            keep = ~((rt >= start) & (rt < start + duration))
            corrections = stop_inputs(keep, label)
            for method in ["radar_gyro", "radar_gyro_stop_bias", "eskf", "eskf_all_x10"]:
                name = label + "_" + method
                run_case(name, method, keep, corrections, True)
                records[name]["outage"] = {
                    "start": start,
                    "end": start + duration,
                    "removed_frames": int((~keep).sum()),
                }
    # All estimator outputs exist before reference poses/velocities are loaded.
    report["resources_before_evaluation"] = environment_report(sequence)
    ref = Reference.load(reference_path)
    rw = Slerp(ref.time - ref.time[0], ref.rotation)(t - ref.time[0])
    li = np.linalg.solve(transforms["base_link_T_PandarXT-32"], bi)
    gr = rw * Rotation.from_matrix(li[:3, :3])
    gt = np.column_stack([np.interp(t, ref.time, c) for c in ref.position.T]) + rw.apply(li[:3, 3])
    np.savez_compressed(
        output / "evaluation_reference.npz", time=t, position=gt, quaternion_xyzw=gr.as_quat()
    )
    for name, record in records.items():
        with np.load(output / f"{name}.npz") as saved:
            p, r = saved["position"], Rotation.from_quat(saved["quaternion_xyzw"])
        metrics, _ = evaluate_trajectory(t, p, r, gt, gr)
        record["metrics"] = metrics
        if "outage" in record:
            with np.load(output / f"{record['method']}.npz") as full:
                record["outage_metrics"] = outage_metrics(
                    t,
                    p,
                    r,
                    gt,
                    gr,
                    full["position"],
                    record["outage"]["start"],
                    record["outage"]["end"],
                    study["dropout_recovery_s"],
                )
            report["dropouts"][name] = record
        else:
            report["methods"][name] = record
    report["runtime_s"] = time.perf_counter() - started
    report["process_peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    plot_study(output)
    return {
        "output": str(output),
        "runtime_s": report["runtime_s"],
        "ate_se3_rmse_m": {k: v["metrics"]["ate_se3_rmse_m"] for k, v in report["methods"].items()},
    }


def plot_study(output: Path) -> None:
    """Plot only initial-pose-aligned errors and causal bias histories."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    with np.load(output / "evaluation_reference.npz") as saved:
        t, gt, gr = saved["time"], saved["position"], Rotation.from_quat(saved["quaternion_xyzw"])
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for name in [
        "radar_gyro",
        "radar_gyro_stop_bias",
        "radar_gyro_stop_tilt",
        "radar_gyro_stop_both",
        "eskf",
        "eskf_all_x10",
    ]:
        with np.load(output / f"{name}.npz") as saved:
            p, r, biases = (
                saved["position"],
                Rotation.from_quat(saved["quaternion_xyzw"]),
                saved["biases"],
            )
        _, aligned = evaluate_trajectory(t, p, r, gt, gr)
        axes[0, 0].plot(t - t[0], np.linalg.norm(aligned[:, :2] - gt[:, :2], axis=1), label=name)
        axes[0, 1].plot(t - t[0], aligned[:, 2] - gt[:, 2], label=name)
        axes[1, 0].plot(t - t[0], biases[:, 2], label=name)
    report = json.loads((output / "report.json").read_text())
    for method in ["radar_gyro", "radar_gyro_stop_bias", "eskf", "eskf_all_x10"]:
        points = [
            (
                r["outage"]["end"] - r["outage"]["start"],
                r["outage_metrics"]["outage_displacement_error_m"],
            )
            for r in report["dropouts"].values()
            if r["method"] == method
        ]
        axes[1, 1].scatter(*np.array(points).T, label=method, alpha=0.8)
    for ax, ylabel in zip(
        axes.flat,
        [
            "Horizontal error [m]",
            "Vertical error [m]",
            "Gyro z bias [rad/s]",
            "Outage displacement error [m]",
        ],
        strict=True,
    ):
        ax.set(xlabel="Elapsed time [s]", ylabel=ylabel)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7)
    axes[1, 1].set_xlabel("Injected outage duration [s]")
    fig.suptitle(
        ("Frozen held-out test" if report.get("frozen_test") else "Development ablations")
        + "; nominal error uses initial-pose alignment"
    )
    fig.savefig(output / "comparison.png", dpi=140)
    plt.close(fig)
