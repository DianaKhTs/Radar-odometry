"""Evaluate horizontal error in the selected MSC Urban and Loop trajectories."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from scipy.spatial.transform import Rotation

from dsp_project.audit import sha256
from dsp_project.evaluation import evaluate_positions, horizontal_metrics
from dsp_project.mscrad4r import geodetic_enu, load_export

CASES = {
    "Urban": ("URBAN_A0", "bias-transfer-urban-01", "loop_full"),
    "Loop": ("LOOP_A0", "stop-loop-03", "full_bias_tilt"),
}


def interpolate(time, points, query):
    return np.column_stack([np.interp(query, time, component) for component in points.T])


def rms(values):
    return float(np.sqrt(np.mean(np.sum(values**2, axis=1))))


def decompose(time, estimate, reference):
    """Project nonoverlapping one-second displacement errors onto RTK chord axes."""
    edges = np.r_[np.arange(0, time[-1], 1.0), time[-1]]
    est = np.diff(interpolate(time, estimate, edges), axis=0)
    ref = np.diff(interpolate(time, reference, edges), axis=0)
    err = est - ref
    length = np.linalg.norm(ref, axis=1)
    moving = length > 3 * np.diff(edges)
    tangents = ref[moving] / length[moving, None]
    parallel = np.zeros_like(err)
    parallel[moving] = np.sum(err[moving] * tangents, axis=1)[:, None] * tangents
    lateral = np.where(moving[:, None], err - parallel, 0)
    slow = np.where(moving[:, None], 0, err)

    # These vectors omit one component of the measured error for attribution.
    # The cumulative diagnostic starts at the same origin as the estimator.
    def prefix(x):
        return np.vstack(([0.0, 0.0], np.cumsum(x, axis=0)))

    np.testing.assert_allclose(
        (parallel + lateral + slow).sum(axis=0),
        estimate[-1] - reference[-1],
        atol=1e-9,
    )
    turn = np.arctan2(*tangents[:, ::-1].T)
    est_angle = np.arctan2(*est[moving, ::-1].T)
    angle = np.rad2deg(np.angle(np.exp(1j * (est_angle - turn))))
    speed_ratio = np.linalg.norm(est[moving], axis=1) / length[moving]
    return {
        "moving_chords": int(moving.sum()),
        "moving_along_rms_m": rms(parallel[moving]),
        "moving_cross_rms_m": rms(lateral[moving]),
        "moving_course_rms_deg": float(np.sqrt(np.mean(angle**2))),
        "moving_speed_ratio_p10_p50_p90": np.percentile(speed_ratio, [10, 50, 90]).tolist(),
        "endpoint_along_en_m": parallel.sum(axis=0).tolist(),
        "endpoint_cross_en_m": lateral.sum(axis=0).tolist(),
        "endpoint_slow_en_m": slow.sum(axis=0).tolist(),
        "grid_xy_rms_m": rms(prefix(err)),
        "grid_xy_rms_without_along_m": rms(prefix(lateral + slow)),
        "grid_xy_rms_without_cross_m": rms(prefix(parallel + slow)),
        "grid_xy_rms_without_slow_m": rms(prefix(parallel + lateral)),
    }


def segment(time, estimate, reference, start, end):
    edges = np.r_[start, time[(time > start) & (time < end)], end]
    ref = interpolate(time, reference, edges)
    length = float(np.linalg.norm(np.diff(ref, axis=0), axis=1).sum())
    est = interpolate(time, estimate, edges)
    estimated_length = float(np.linalg.norm(np.diff(est, axis=0), axis=1).sum())
    error = (est[-1] - est[0]) - (ref[-1] - ref[0])
    norm = float(np.linalg.norm(error))
    return {
        "start_s": float(start),
        "end_s": float(end),
        "reference_distance_m": length,
        "estimated_distance_m": estimated_length,
        "error_en_m": error.tolist(),
        "error_m": norm,
        "error_pct": 100 * norm / length if length > 0 else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "revision": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        or None,
        "working_tree_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"])),
        "source_sha256": sha256(Path(__file__)),
        "description": "RTK evaluation only, fixed prior scoring yaw, no estimator changes",
        "sequences": {},
    }
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), layout="constrained")
    for row, (tag, (seq, run, name)) in enumerate(CASES.items()):
        folder = Path("results") / f"20261117-msc-{run}"
        ref_path = Path("data/raw/mscrad4r") / seq / "4_NAVIGATION/RTK_GPS.txt"
        yaw_path = Path("results") / f"20261117-msc-offline-{tag.lower()}-01/report.json"
        report_path = folder / "report.json"
        source = json.loads(report_path.read_text())
        saved = source["cases"][name]
        expected = saved.get("full_radar_metrics", saved)
        calibration_path = (
            report_path if tag == "Loop" else Path("results/20261117-msc-stop-urban-03/report.json")
        )
        rig = json.loads(calibration_path.read_text())["calibration"]
        forward = np.asarray(rig["T_imu_radar"])[:3, 2]
        yaw = json.loads(yaw_path.read_text())["fixed_scoring_yaw_rad"]
        tg, fix = load_export(ref_path, 6)
        path = folder / f"{name}.npz"
        with np.load(path) as z:
            _, aligned = evaluate_positions(
                z["time"],
                z["position"],
                Rotation.from_quat(z["quaternion_xyzw"]),
                tg,
                geodetic_enu(fix),
                forward,
                initial_yaw_rad=yaw,
            )
            startup = z["time"][0]
        metrics = horizontal_metrics(aligned)
        for key in ["horizontal_rmse_m", "horizontal_endpoint_m"]:
            np.testing.assert_allclose(metrics[key], expected[key], atol=1e-10, rtol=0)
        time = aligned["time"] - aligned["time"][0]
        est, ref = (aligned[k][:, :2] for k in ["initial_aligned", "reference"])
        starts = np.arange(0, time[-1] - 10, 1.0)
        blocks = [segment(time, est, ref, x, x + 10) for x in starts]
        worst = max(blocks, key=lambda x: x["error_m"])
        detail = {
            "metrics": metrics,
            "reference_distance_xy_m": float(np.linalg.norm(np.diff(ref, axis=0), axis=1).sum()),
            "seconds_from_startup_at_score_start": float(aligned["time"][0] - startup),
            "peak_xy_error_m": float(np.linalg.norm(est - ref, axis=1).max()),
            "worst_10s_by_absolute_error": worst,
            "chords": decompose(time, est, ref),
            "input_sha256": {
                str(p): sha256(p) for p in [path, ref_path, yaw_path, report_path, calibration_path]
            },
        }
        if tag == "Loop":
            detail["previously_flagged_loop_block"] = segment(time, est, ref, 255.57, 270.23)
        report["sequences"][tag] = detail
        axes[row, 0].plot(time, est - ref, label=["East", "North"])
        axes[row, 0].set(title=f"{tag} position error", ylabel="m", xlabel="Scored time (s)")
        axes[row, 0].legend()
        axes[row, 1].plot(starts, [x["error_m"] for x in blocks])
        axes[row, 1].set(
            title=f"{tag} 10 s displacement error", ylabel="m", xlabel="Window start (s)"
        )
    fig.savefig(args.output / "horizontal_errors.png", dpi=150)
    plt.close(fig)
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (args.output / Path(__file__).name).write_text(Path(__file__).read_text())


if __name__ == "__main__":
    main()
