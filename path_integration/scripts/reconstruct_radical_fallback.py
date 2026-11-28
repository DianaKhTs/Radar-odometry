"""Reconstruct upright radar–gyro trajectories using the Cauchy-prior fallback."""

import argparse
import json
import platform
import subprocess
from pathlib import Path

import matplotlib
import numpy as np
from reconstruct_radical_full import integrate, rolling
from scipy.spatial.transform import Rotation, Slerp

from dsp_project.audit import sha256
from dsp_project.gyro_calibration import integrate_gyro

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    source = Path("results/20261128-radical-cauchy-prior-01/velocity.npz")
    imu_path = Path("results/20261117-radical-planar-02/imu.npz")
    calibration = Path("results/20261128-radical-stops-01/calibration.json")
    with np.load(source) as z:
        t, ns = z["time"], z["timestamp_ns"]
        native, fallback_used = z["fallback_velocity"], z["fallback_used"]
    with np.load(imu_path) as z:
        gt, gyro = (z["gyro_ns"] - ns[0]) * 1e-9, z["gyro"]
    bias = np.array(json.loads(calibration.read_text())["gyro_bias_optical_rad_s"])
    lo, hi = np.searchsorted(gt, t[0], side="right") - 1, np.searchsorted(gt, t[-1]) + 1
    if lo < 0 or hi > len(gt) or np.diff(gt[lo:hi]).max() > 0.03:
        raise ValueError("Incomplete gyro coverage")
    optical = Rotation.from_matrix([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
    q = Slerp(gt[lo:hi], integrate_gyro(gt[lo:hi], gyro[lo:hi], bias))(t)
    q = optical.inv() * q[0].inv() * q * optical
    world = q.apply(np.c_[native, np.zeros(len(t))])
    variants = {
        "seeded": world,
        "rolling": rolling(t, world, 0.25),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    values = {"time": t, "timestamp_ns": ns, "fallback_used": fallback_used}
    summaries = {}
    fig_speed, speed_axes = plt.subplots(
        2, 1, figsize=(12, 7), sharex=True, sharey=True, layout="constrained"
    )
    fig_path, path_axes = plt.subplots(
        1, 2, figsize=(12, 6), sharex=True, sharey=True, layout="constrained"
    )
    for speed_ax, path_ax, (key, velocity), label, color in zip(
        speed_axes,
        path_axes,
        variants.items(),
        ("Upright + seeded velocity", "Upright + rolling"),
        ("green", "red"),
        strict=True,
    ):
        position, segments = integrate(t, velocity, 0.25)
        speed = np.linalg.norm(velocity, axis=1)
        values[key + "_world_velocity"] = velocity
        values[key + "_position"] = position
        speed_ax.scatter(t, speed, s=2, color=color)
        speed_ax.set(title=label, ylabel="Speed (m/s)", ylim=(0, 45))
        speed_ax.grid(alpha=0.3)
        for segment in segments:
            if not len(segment):
                continue
            path_ax.plot(position[segment, 0], position[segment, 1], color=color, linewidth=1)
            path_ax.scatter(*position[segment[0], :2], marker="o", color=color, s=18, zorder=3)
            path_ax.scatter(*position[segment[-1], :2], marker="x", color=color, s=25, zorder=3)
        path_ax.set(title=label, xlabel="Local x (m)")
        path_ax.set_aspect("equal", adjustable="box")
        path_ax.grid(alpha=0.3)
        summaries[key] = {
            "accepted_frames": int(np.isfinite(velocity).all(axis=1).sum()),
            "segments": [
                {
                    "start_s": float(t[x[0]]),
                    "end_s": float(t[x[-1]]),
                    "frames": len(x),
                    "endpoint_xy_m": position[x[-1], :2].tolist(),
                    "distance_m": float(
                        np.linalg.norm(np.diff(position[x, :2], axis=0), axis=1).sum()
                    ),
                }
                for x in segments
                if len(x)
            ],
            "speed_over_45_m_s": int((speed > 45).sum()),
        }
    speed_axes[-1].set_xlabel("Time from first radar frame (s)")
    fig_speed.suptitle("Velocity from current-frame fit and windowed-prior fallback")
    fig_speed.savefig(args.output / "velocity_magnitude.png", dpi=160)
    plt.close(fig_speed)
    path_axes[0].set_ylabel("Local y (m)")
    path_axes[0].scatter([], [], marker="o", color="black", label="Segment start")
    path_axes[0].scatter([], [], marker="x", color="black", label="Segment end")
    path_axes[0].legend()
    fig_path.suptitle("Radar-origin trajectory — each unsupported segment starts at zero")
    fig_path.savefig(args.output / "trajectories.png", dpi=160)
    plt.close(fig_path)
    np.savez_compressed(args.output / "trajectories.npz", **values)
    report = {
        "protocol": (
            "Use accepted current-frame Cauchy alias fit, otherwise use causal "
            "Cauchy-windowed prior. Upright initial orientation, nominal gyro-axis "
            "transform and retrospective stop gyro bias. World velocity integration "
            "is trapezoidal between accepted observations, with segments restarting "
            "after gaps over 0.25 s. Rolling uses existing 8 s history, 1 s lookahead "
            "and 0.3 s quadratic penalty."
        ),
        "fallback_frames": int(fallback_used.sum()),
        "cases": summaries,
        "limitations": (
            "Radar-origin path with no measured lever arm or independent truth. Doppler "
            "wrap counts and optical-to-radar orientation are not verified. Prior may "
            "lag acceleration; future gyro interpolation, retrospective bias and rolling "
            "lookahead make the full pipeline noncausal."
        ),
        "source_sha256": {
            str(p): sha256(p)
            for p in [
                Path(__file__),
                Path("scripts/reconstruct_radical_full.py"),
                source,
                imu_path,
                calibration,
            ]
        },
        "revision": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        or None,
        "working_tree_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"])),
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
