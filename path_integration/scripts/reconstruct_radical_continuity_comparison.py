"""Compare four upright radar–gyro trajectories with marked unsupported gaps."""

import argparse
import json
import platform
import subprocess
from pathlib import Path

import matplotlib
import numpy as np
from reconstruct_radical_full import rolling
from scipy.spatial.transform import Rotation, Slerp

from dsp_project.audit import sha256
from dsp_project.gyro_calibration import integrate_gyro

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def integrate_with_gaps(time, velocity, max_gap):
    """Integrate supported intervals and carry position over unsupported gaps."""
    ids = np.flatnonzero(np.isfinite(velocity).all(axis=1))
    position = np.full_like(velocity, np.nan)
    breaks = []
    if not len(ids):
        return position, breaks
    position[ids[0]] = 0
    for before, after in zip(ids[:-1], ids[1:], strict=True):
        dt = time[after] - time[before]
        if dt > max_gap:
            position[after] = position[before]
            breaks.append(
                {
                    "before_index": int(before),
                    "after_index": int(after),
                    "start_s": float(time[before]),
                    "end_s": float(time[after]),
                    "duration_s": float(dt),
                }
            )
        else:
            position[after] = position[before] + dt * (velocity[before] + velocity[after]) / 2
    return position, breaks


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    existing = Path("results/20261128-radical-fallback-trajectories-01/trajectories.npz")
    continuity = Path("results/20261128-radical-mode-continuity-01/velocity.npz")
    imu = Path("results/20261117-radical-planar-02/imu.npz")
    calibration = Path("results/20261128-radical-stops-01/calibration.json")
    with np.load(existing) as z:
        t, ns = z["time"], z["timestamp_ns"]
        original = z["seeded_world_velocity"].copy()
        original_rolling = z["rolling_world_velocity"].copy()
    with np.load(continuity) as z:
        np.testing.assert_array_equal(t, z["time"])
        native = z["velocity"].copy()
    with np.load(imu) as z:
        gt, gyro = (z["gyro_ns"] - ns[0]) * 1e-9, z["gyro"]
    bias = np.array(json.loads(calibration.read_text())["gyro_bias_optical_rad_s"])
    lo, hi = np.searchsorted(gt, t[0], side="right") - 1, np.searchsorted(gt, t[-1]) + 1
    if lo < 0 or hi > len(gt) or np.diff(gt[lo:hi]).max() > 0.03:
        raise ValueError("Gyroscope coverage incomplete")
    optical = Rotation.from_matrix([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
    q = Slerp(gt[lo:hi], integrate_gyro(gt[lo:hi], gyro[lo:hi], bias))(t)
    q = optical.inv() * q[0].inv() * q * optical
    corrected = q.apply(np.c_[native, np.zeros(len(t))])
    print("Smoothing continuity-selected velocities", flush=True)
    corrected_rolling = rolling(t, corrected, 0.25)
    variants = [
        ("existing_seeded", "Existing estimate + seeded", "green", original),
        ("existing_rolling", "Existing estimate + rolling", "red", original_rolling),
        ("continuity_seeded", "Continuity experiment + seeded", "blue", corrected),
        ("continuity_rolling", "Continuity experiment + rolling", "purple", corrected_rolling),
    ]
    args.output.mkdir(parents=True, exist_ok=False)
    arrays = {"time": t, "timestamp_ns": ns}
    reports = {}
    fig_v, vaxes = plt.subplots(
        4, 1, figsize=(12, 11), sharex=True, sharey=True, layout="constrained"
    )
    fig_p, paxes = plt.subplots(
        2, 2, figsize=(12, 10), sharex=True, sharey=True, layout="constrained"
    )
    for (key, title, color, velocity), va, pa in zip(variants, vaxes, paxes.flat, strict=True):
        position, gaps = integrate_with_gaps(t, velocity, 0.25)
        speed = np.linalg.norm(velocity, axis=1)
        arrays[key + "_velocity"] = velocity
        arrays[key + "_position"] = position
        ids = np.flatnonzero(np.isfinite(position).all(axis=1))
        va.scatter(t, speed, s=2, color=color)
        va.set(title=title, ylabel="Speed (m/s)", ylim=(0, 45))
        va.grid(alpha=0.3)
        segments = np.split(ids, [np.searchsorted(ids, gap["after_index"]) for gap in gaps])
        for segment in segments:
            if len(segment):
                pa.plot(position[segment, 0], position[segment, 1], color=color, linewidth=1)
        pa.scatter(*position[ids[0], :2], color=color, marker="o", s=22, label="Start")
        pa.scatter(*position[ids[-1], :2], color=color, marker="x", s=28, label="End")
        for j, gap in enumerate(gaps):
            pa.scatter(
                *position[gap["before_index"], :2],
                color="black",
                marker="D",
                s=32,
                label="Unsupported gap" if j == 0 else None,
                zorder=4,
            )
        pa.set(title=title, xlabel="Local x (m)", ylabel="Local y (m)")
        pa.set_aspect("equal", adjustable="box")
        pa.grid(alpha=0.3)
        reports[key] = {
            "accepted_frames": len(ids),
            "gaps": gaps,
            "endpoint_xy_m": position[ids[-1], :2].tolist(),
            "speed_above_45_m_s": int((speed > 45).sum()),
        }
    vaxes[-1].set_xlabel("Time from first radar frame (s)")
    fig_v.suptitle("Estimated velocity magnitude")
    fig_v.savefig(args.output / "velocity_magnitude.png", dpi=160)
    plt.close(fig_v)
    paxes.flat[0].legend()
    fig_p.suptitle("Radar-origin trajectories — position held across unsupported gaps")
    fig_p.savefig(args.output / "trajectories.png", dpi=160)
    plt.close(fig_p)
    np.savez_compressed(args.output / "trajectories.npz", **arrays)
    report = {
        "gap_policy": (
            "For accepted scans separated by more than 0.25 s, carry the previous position "
            "forward unchanged and resume integration from the next accepted scan. "
            "No displacement is integrated during the gap; the gap is marked."
        ),
        "orientation": "Upright, nominal radar/gyro mapping and retrospective stop gyro bias.",
        "rolling": (
            "Existing bounded smoother, 8 s history, 1 s future lookahead, 0.3 s quadratic penalty."
        ),
        "cases": reports,
        "limitations": (
            "The fixed-position gap is an explicit assumption, not measured movement. "
            "No ground truth or verified lever arm; continuity alias selection is "
            "experimental. Future gyro interpolation and rolling lookahead apply."
        ),
        "source_sha256": {
            str(p): sha256(p)
            for p in [
                Path(__file__),
                Path("scripts/reconstruct_radical_full.py"),
                existing,
                continuity,
                imu,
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
