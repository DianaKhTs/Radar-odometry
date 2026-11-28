"""Compare MSC velocity modes and audit the Eagle radial-speed range.

The manual specifies a maximum radial speed magnitude of 86.8 m/s. The
doubled 173.6 m/s span is only a conditional period; outliers are never wrapped
automatically by this diagnostic.
"""

import argparse
import json
import platform
import subprocess
from pathlib import Path

import matplotlib
import numpy as np
from scipy.spatial.transform import Rotation

from dsp_project.audit import sha256
from dsp_project.evaluation import evaluate_positions, horizontal_metrics
from dsp_project.mscrad4r import geodetic_enu, load_export
from dsp_project.offline_velocity import integrate_linear, smooth_velocity, timestamp_weights
from dsp_project.pcd import read_pcd

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

SEQUENCES = {
    "urban": {
        "sequence": Path("data/raw/mscrad4r/URBAN_A0"),
        "cascade": Path("results/20261117-msc-recovery-urban-01"),
        "bridge": Path("results/20261117-msc-bridge-urban-01"),
        "offline": Path("results/20261117-msc-offline-urban-01"),
        "hypotheses": Path("results/20261117-msc-hypothesis-urban-01"),
    },
    "loop": {
        "sequence": Path("data/raw/mscrad4r/LOOP_A0"),
        "cascade": Path("results/20261117-msc-recovery-loop-01"),
        "bridge": Path("results/20261117-msc-bridge-loop-01"),
        "offline": Path("results/20261117-msc-offline-loop-01"),
        "hypotheses": Path("results/20261117-msc-hypothesis-loop-01"),
    },
}


def greedy_continuity(time, velocity, valid, unary, integrated_acceleration, config):
    """Forward-only mode choice with the MSC study's finite IMU transition cost."""
    choice = np.zeros(len(time), dtype=int)
    for i in range(1, len(time)):
        dt = time[i] - time[i - 1]
        scale = (
            np.array([config["transition_sigma_xy_m_s"]] * 2 + [config["transition_sigma_z_m_s"]])
            + config["acceleration_uncertainty_m_s2"] * dt
        )
        predicted = velocity[i - 1, choice[i - 1]] + (
            integrated_acceleration[i] - integrated_acceleration[i - 1]
        )
        candidates = np.flatnonzero(valid[i])
        delta = (velocity[i, candidates] - predicted) / scale
        magnitude = abs(delta)
        limit = config["transition_huber_delta"]
        transition = np.where(
            magnitude <= limit,
            0.5 * magnitude**2,
            limit * (magnitude - 0.5 * limit),
        ).sum(axis=1)
        choice[i] = candidates[np.argmin(unary[i, candidates] + transition)]
    return choice


def audit_doppler_range(sequence, limit_m_s=86.8):
    """Stream scans and count detections outside the manufacturer's speed range."""
    files = sorted((sequence / "3_RADAR/PCD").glob("*.pcd"))
    total = finite = outside = near_limit = 0
    minima, maxima = np.inf, -np.inf
    outlier_examples = []
    for i, path in enumerate(files):
        cloud = read_pcd(path)
        doppler = np.asarray(cloud["doppler"], float)
        d = doppler[np.isfinite(doppler)]
        bad = np.flatnonzero(np.isfinite(doppler) & (np.abs(doppler) > limit_m_s))
        total += len(doppler)
        finite += len(d)
        outside += len(bad)
        near_limit += int(np.count_nonzero(np.abs(d) >= 0.9 * limit_m_s))
        if len(d):
            minima = min(minima, float(np.min(d)))
            maxima = max(maxima, float(np.max(d)))
        for point_index in bad[: max(0, 20 - len(outlier_examples))]:
            outlier_examples.append(
                {"scan": i, "point": int(point_index), "doppler_m_s": float(doppler[point_index])}
            )
        if (i + 1) % 1000 == 0:
            print(f"{sequence.name}: audited {i + 1}/{len(files)} radar scans", flush=True)
    return {
        "scans": len(files),
        "detections_total": total,
        "detections_finite": finite,
        "doppler_min_m_s": minima,
        "doppler_max_m_s": maxima,
        "outside_manual_range_count": outside,
        "outside_manual_range_fraction": outside / finite if finite else None,
        "within_10_percent_of_limit_count": near_limit,
        "manual_limit_m_s": limit_m_s,
        "conditional_period_m_s": 2 * limit_m_s,
        "outlier_examples_first_20": outlier_examples,
        "interpretation": (
            "A speed range alone does not establish the sampled-data ambiguity period. "
            "The doubled range is conditional; out-of-range values are not automatically wrapped."
        ),
    }


def run_sequence(name, spec, output):
    root = spec["sequence"]
    hyp = spec["hypotheses"]
    bridge = spec["bridge"]
    offline = spec["offline"]
    with np.load(hyp / "candidates.npz") as z:
        time, world, valid, balanced, cost, condition, target = (
            z[k].copy()
            for k in ["time", "world", "valid", "balanced", "cost", "condition", "target"]
        )
    with np.load(bridge / "observations.npz") as z:
        obs_time = z["time"].copy()
        confidence = z["confidence"].copy()
        acceleration = z["integrated_acceleration"].copy()
    with np.load(bridge / "quality_adaptive.npz") as z:
        query_time = z["time"].copy()
        baseline_position = z["position"].copy()
    with np.load(hyp / "control.npz") as z:
        baseline_velocity = z["velocity"].copy()
    with np.load(spec["cascade"] / "scan_velocities.npz") as z:
        radar_time = z["radar_time"].copy()
    with np.load(hyp / "temporal_spatial.npz") as z:
        reseed_position = z["position"].copy()
        reseed_velocity = z["velocity"].copy()
    with np.load(spec["cascade"] / "cascade.npz") as z:
        base_time = z["time"].copy()
        base_quat = z["quaternion_xyzw"].copy()
    if not np.array_equal(time, obs_time):
        raise ValueError("Candidate and radar-observation timelines differ")
    if not np.array_equal(query_time, base_time[: len(query_time)]):
        raise ValueError("Trajectory/orientation timelines differ")
    config = json.loads(Path("configs/msc_doppler_hypotheses.json").read_text())
    bridge_report = json.loads((bridge / "report.json").read_text())
    smoothing = bridge_report["protocol"]["smoothing"]

    unary = (
        -2 * np.log(np.maximum(balanced, 0.01))
        + config["cost_weight"] * cost
        + config["geometry_weight"] * np.log(np.maximum(condition, 1))
    )
    unary[~target, 0] = 0
    choice = greedy_continuity(time, world, valid, unary, acceleration, config)
    selected = world[np.arange(len(time)), choice]
    ids = np.searchsorted(radar_time, time)
    np.testing.assert_array_equal(radar_time[ids], time)
    weights = timestamp_weights(radar_time)[ids] * confidence
    profile = 0.3 + 0.7 * (1 - (confidence[:-1] + confidence[1:]) / 2)
    smoothed, solver = smooth_velocity(
        time,
        selected,
        weights,
        tau_s=0.3,
        order=1,
        loss="huber",
        derivative_scale=(profile / 0.3) ** 2,
        **smoothing,
    )
    position = integrate_linear(time, smoothed, query_time)
    if name == "urban" and not target.any():
        # The adapted selector must be exactly the control when no hypotheses
        # passed the development target policy.
        np.testing.assert_array_equal(choice, np.zeros_like(choice))
        np.testing.assert_allclose(position, baseline_position, atol=2e-10, rtol=0)

    gt_time, llh = load_export(root / "4_NAVIGATION/RTK_GPS.txt", 6)
    reference = geodetic_enu(llh)
    yaw = json.loads((offline / "report.json").read_text())["fixed_scoring_yaw_rad"]
    rotation = Rotation.from_quat(base_quat[: len(query_time)])
    forward_imu = np.array(
        json.loads((spec["cascade"] / "report.json").read_text())["calibration"]["T_imu_radar"]
    )[:3, :3] @ np.array([0.0, 0.0, 1.0])

    methods = {
        "cascade_control": (
            baseline_position,
            baseline_velocity,
            "Cascade + frozen smoother",
            "black",
        ),
        "spatial_reseed": (
            reseed_position,
            reseed_velocity,
            "Spatially balanced reseeding",
            "tab:blue",
        ),
        "greedy_continuity": (
            position,
            smoothed,
            "Forward continuity over admitted modes",
            "tab:orange",
        ),
    }
    report = {
        "sequence": name,
        "target_scans": int(target.sum()),
        "greedy_continuity_changed_scans": int(np.count_nonzero(choice)),
        "candidate_labels": ["original", "temporal_seed", "ransac_seed", "far_seed"],
        "selector": (
            "Forward-only Huber transition energy from the existing MSC competing-fit archive; "
            "no Doppler-period offsets or per-return integer wraps."
        ),
        "smoother": {"tau_s": 0.3, "loss": "Huber", **smoothing},
        "models": {},
    }
    fig_path, ax_path = plt.subplots(figsize=(8.5, 7), layout="constrained")
    fig_speed, ax_speed = plt.subplots(figsize=(11, 5), layout="constrained")
    aligned_reference = None
    for key, (path, velocity, label, color) in methods.items():
        metrics, aligned = evaluate_positions(
            query_time,
            path,
            rotation,
            gt_time,
            reference,
            forward_imu,
            initial_yaw_rad=yaw,
        )
        metrics.update(horizontal_metrics(aligned))
        length = metrics["reference_distance_m"]
        metrics["horizontal_rmse_percent_of_reference_length"] = (
            metrics["horizontal_rmse_m"] / length * 100
        )
        metrics["horizontal_endpoint_percent_of_reference_length"] = (
            metrics["horizontal_endpoint_m"] / length * 100
        )
        report["models"][key] = metrics
        aligned_path = aligned["initial_aligned"]
        aligned_reference = aligned["reference"]
        ax_path.plot(aligned_path[:, 0], aligned_path[:, 1], color=color, lw=1.2, label=label)
        ax_speed.plot(
            time - time[0], np.linalg.norm(velocity, axis=1), color=color, lw=0.8, label=label
        )
    ax_path.scatter(
        *aligned_reference[0, :2], marker="o", color="gray", s=26, label="Reference start"
    )
    ax_path.scatter(
        *aligned_reference[-1, :2], marker="x", color="gray", s=34, label="Reference end"
    )
    ax_path.set(
        title=f"MSC {name.upper()} A0 — initial-gauge trajectories",
        xlabel="East (m)",
        ylabel="North (m)",
    )
    ax_path.axis("equal")
    ax_path.grid(alpha=0.25)
    ax_path.legend(fontsize=8)
    ax_speed.set(
        title=f"MSC {name.upper()} A0 — horizontal speed magnitude",
        xlabel="Time after first radar scan (s)",
        ylabel="Horizontal speed (m/s)",
    )
    ax_speed.grid(alpha=0.25)
    ax_speed.legend(fontsize=8)
    fig_path.savefig(output / f"{name}_trajectories.png", dpi=160)
    fig_speed.savefig(output / f"{name}_speed_magnitude.png", dpi=160)
    plt.close(fig_path)
    plt.close(fig_speed)
    np.savez_compressed(
        output / f"{name}_models.npz",
        radar_time=time,
        query_time=query_time,
        continuity_choice=choice,
        continuity_position=position,
        continuity_velocity=smoothed,
        cascade_position=baseline_position,
        cascade_velocity=baseline_velocity,
        reseed_position=reseed_position,
        reseed_velocity=reseed_velocity,
    )
    report["continuity_smoother_solver"] = solver
    report["scoring_protocol"] = (
        "Same RTK interval, fixed historical scoring yaw, initial-pose horizontal RMSE, "
        "and unscaled endpoint error. Both horizontal errors are also divided by the "
        "reference path length. Reference is used only after candidate selection."
    )
    (output / f"{name}_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    reports = {name: run_sequence(name, spec, args.output) for name, spec in SEQUENCES.items()}
    range_audits = {name: audit_doppler_range(spec["sequence"]) for name, spec in SEQUENCES.items()}
    rows = [
        "| Sequence | Method | XY RMS (m) | RMS / length (%) | XY endpoint (m) | "
        "Endpoint / length (%) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for name, report in reports.items():
        for key, label in [
            ("cascade_control", "Cascade control"),
            ("spatial_reseed", "Spatial reseed"),
            ("greedy_continuity", "Greedy continuity (no integer wrap)"),
        ]:
            m = report["models"][key]
            rows.append(
                f"| {name.upper()} A0 | {label} | {m['horizontal_rmse_m']:.3f} | "
                f"{m['horizontal_rmse_percent_of_reference_length']:.3f} | "
                f"{m['horizontal_endpoint_m']:.3f} | "
                f"{m['horizontal_endpoint_percent_of_reference_length']:.3f} |"
            )
    (args.output / "metrics.md").write_text("\n".join(rows) + "\n")
    (args.output / "doppler_range_audit.json").write_text(json.dumps(range_audits, indent=2) + "\n")
    metadata = {
        "date": "2026-11-28",
        "working_tree_dirty": True,
        "revision": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
        ).stdout.strip()
        if subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True).returncode == 0
        else None,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
        "script_sha256": sha256(Path(__file__)),
        "entry_point": (
            "PYTHONPATH=src .venv/bin/python scripts/compare_msc_continuity_transfer.py "
            "--output results/<new-id>"
        ),
    }
    (args.output / "report.json").write_text(
        json.dumps(
            {"metadata": metadata, "models": reports, "doppler_range_audit": range_audits},
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
