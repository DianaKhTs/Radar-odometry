"""Causal Cauchy smoothing of past-pooled velocities for radar alias assignment."""

import argparse
import contextlib
import io
import json
import platform
import subprocess
from pathlib import Path
from zipfile import ZipFile

import matplotlib
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from dsp_project.audit import sha256
from dsp_project.gyro_calibration import integrate_gyro
from dsp_project.velocity import fit_robust_velocity

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

PERIOD = 64 * 0.4800833129250555
BAND = 0.6001041411563194
WINDOW = 1.0
SCALE = 1.0


def robust_location(values):
    """Cauchy radial IRLS, initialized with the componentwise median."""
    x = np.median(values, axis=0)
    for _ in range(100):
        norm2 = np.sum((values - x) ** 2, axis=1)
        w = 1 / (1 + norm2 / SCALE**2)
        y = np.sum(w[:, None] * values, axis=0) / w.sum()
        if np.linalg.norm(y - x) <= 1e-6 * (1 + np.linalg.norm(x)):
            return y, True
        x = y
    return x, False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = Path("results/20261128-radical-past-unwrap-01/velocity.npz")
    old_path = Path("results/20261128-radical-three-trajectories-01/trajectories.npz")
    imu_path = Path("results/20261117-radical-planar-02/imu.npz")
    cal_path = Path("results/20261128-radical-stops-01/calibration.json")
    with np.load(source) as z:
        t, ns = z["time"], z["timestamp_ns"]
        prior, old_fit = z["past_prior"], z["corrected"]
    with np.load(old_path) as z:
        baseline = z["native_velocity"]
    with np.load(imu_path) as z:
        gt, gyro = (z["gyro_ns"] - ns[0]) * 1e-9, z["gyro"]
    bias = np.array(json.loads(cal_path.read_text())["gyro_bias_optical_rad_s"])
    lo, hi = np.searchsorted(gt, t[0], side="right") - 1, np.searchsorted(gt, t[-1]) + 1
    if lo < 0 or hi > len(gt) or np.diff(gt[lo:hi]).max() > 0.03:
        raise ValueError("Gyroscope coverage")
    optical = Rotation.from_matrix([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
    q = Slerp(gt[lo:hi], integrate_gyro(gt[lo:hi], gyro[lo:hi], bias))(t)
    q = optical.inv() * q[0].inv() * q * optical
    available = np.isfinite(prior).all(axis=1)
    world = np.full((len(t), 3), np.nan)
    world[available] = q[available].apply(np.c_[prior[available], np.zeros(available.sum())])
    filtered = np.full_like(prior, np.nan)
    window_size = np.zeros(len(t), int)
    convergence = 0
    for i in range(len(t)):
        first = np.searchsorted(t, t[i] - WINDOW)
        indices = np.flatnonzero(available[first : i + 1]) + first
        if len(indices) < 5 or t[i] - t[indices[-1]] > 0.15:
            continue
        value, ok = robust_location(world[indices, :2])
        if not ok:
            continue
        convergence += 1
        # Average full 3D velocities with the same robust weights for rotation.
        distances = np.linalg.norm(world[indices, :2] - value, axis=1)
        weights = 1 / (1 + (distances / SCALE) ** 2)
        vworld = np.average(world[indices], axis=0, weights=weights)
        filtered[i] = q[i].inv().apply(vworld)[:2]
        window_size[i] = len(indices)
    files = sorted(Path(".").glob("in_car_all_hann-*.zip"))
    entries = {}
    for file in files:
        with ZipFile(file) as z:
            for name in z.namelist():
                if "/points_capon/frame_" in name and name.endswith(".npz") and "(" not in name:
                    idx = int(Path(name).stem[6:])
                    if idx in entries:
                        raise ValueError("Duplicate frame")
                    entries[idx] = file, name
    if set(entries) != set(range(len(t))):
        raise ValueError("Incomplete radar archive")
    corrected = np.full_like(prior, np.nan)
    aliases = np.zeros(len(t), int)
    inliers = np.zeros(len(t), int)
    args.output.mkdir(parents=True, exist_ok=False)
    with contextlib.ExitStack() as stack:
        archives = {f: stack.enter_context(ZipFile(f)) for f in files}
        for i in np.flatnonzero(np.isfinite(filtered).all(axis=1)):
            file, name = entries[i]
            with np.load(io.BytesIO(archives[file].read(name))) as z:
                if int(z["timestamp_ns"]) != ns[i]:
                    raise ValueError("Radar timestamp mismatch")
                keep = (z["range_m"] >= 1) & ~z["angle_at_search_edge"]
                theta, d = np.deg2rad(z["azimuth_deg"][keep]), z["radial_velocity_m_s"][keep]
            if len(d) < 8:
                continue
            rays = np.c_[np.cos(theta), np.sin(theta)]
            alias = np.rint((-rays @ filtered[i] - d) / PERIOD).astype(int)
            aliases[i] = np.count_nonzero(alias)
            try:
                fit, ok, _ = fit_robust_velocity(
                    rays,
                    d + PERIOD * alias,
                    loss_scale=0.4800833129250555,
                    max_iterations=1000,
                    tolerance=1e-7,
                    initial_velocity=filtered[i],
                )
            except ValueError:
                continue
            mask = abs(fit.residuals) <= BAND
            inliers[i] = int(mask.sum())
            if ok and fit.condition <= 20 and mask.sum() >= 8:
                corrected[i] = fit.velocity
            if i % 2000 == 0:
                print("processed", i, "/", len(t), flush=True)
    fit_valid = np.isfinite(corrected).all(axis=1)
    fallback = np.where(fit_valid[:, None], corrected, filtered)
    fallback_used = ~fit_valid & np.isfinite(filtered).all(axis=1)
    np.savez_compressed(
        args.output / "velocity.npz",
        time=t,
        timestamp_ns=ns,
        past_prior=prior,
        windowed_prior=filtered,
        corrected=corrected,
        fallback_velocity=fallback,
        fallback_used=fallback_used,
        alias_count=aliases,
        current_inliers=inliers,
        window_samples=window_size,
    )
    fig, axes = plt.subplots(4, 1, figsize=(12, 11), sharex=True, sharey=True, layout="constrained")
    for ax, (label, v, color) in zip(
        axes,
        [
            ("Past-only pooled prior", prior, "gray"),
            ("Past prior, causal Cauchy window", filtered, "blue"),
            ("Current-scan refit using windowed prior", corrected, "red"),
            ("Current-scan fit with windowed-prior fallback", fallback, "green"),
        ],
        strict=True,
    ):
        ax.scatter(t, np.linalg.norm(v, axis=1), s=2, color=color)
        ax.set(title=label, ylabel="Speed (m/s)", ylim=(0, 45))
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Time from first radar frame (s)")
    fig.savefig(args.output / "velocity_magnitude.png", dpi=160)
    plt.close(fig)
    valid = np.isfinite(corrected).all(axis=1)
    window_valid = np.isfinite(filtered).all(axis=1)
    base_valid = np.isfinite(baseline).all(axis=1)
    old_valid = np.isfinite(old_fit).all(axis=1)
    matched = valid & old_valid & base_valid
    problem = (t >= 213) & (t <= 250)
    stopped = (t >= 134) & (t <= 195)
    report = {
        "protocol": (
            "Trailing 1 s Cauchy location, 1 m/s radial scale, componentwise median "
            "initialization, 5 samples minimum and maximum age 0.15 s. Previous-window "
            "radar estimates transformed to world using nominal gyro, then result transformed "
            "to current radar frame. Window includes the current past-only estimate, which "
            "itself uses preceding radar scans. Current-frame alias assignment and Cauchy "
            "acceptance use eight inliers. No future radar samples used."
        ),
        "location_solver_converged": convergence,
        "past_prior_frames": int(available.sum()),
        "windowed_prior_frames": int(window_valid.sum()),
        "current_fit_frames": int(valid.sum()),
        "fallback_frames": int(fallback_used.sum()),
        "combined_frames": int(np.isfinite(fallback).all(axis=1).sum()),
        "previous_current_fit_frames": int(old_valid.sum()),
        "baseline_matched_with_both": int(matched.sum()),
        "baseline_difference_old_p50_p90_m_s": np.quantile(
            np.linalg.norm(old_fit[matched] - baseline[matched], axis=1), [0.5, 0.9]
        ).tolist(),
        "baseline_difference_new_p50_p90_m_s": np.quantile(
            np.linalg.norm(corrected[matched] - baseline[matched], axis=1), [0.5, 0.9]
        ).tolist(),
        "problem_interval_frames": int(problem.sum()),
        "problem_window_prior_frames": int((problem & window_valid).sum()),
        "problem_old_current_frames": int((problem & old_valid).sum()),
        "problem_new_current_frames": int((problem & valid).sum()),
        "stop_old_speed_p90_m_s": float(
            np.quantile(np.linalg.norm(old_fit[stopped & old_valid], axis=1), 0.9)
        ),
        "stop_new_speed_p90_m_s": float(
            np.quantile(np.linalg.norm(corrected[stopped & valid], axis=1), 0.9)
        ),
        "alias_assigned_frames": int((aliases > 0).sum()),
        "plot_speed_above_45": {
            key: int(np.sum(np.linalg.norm(v, axis=1) > 45))
            for key, v in [("prior", prior), ("window", filtered), ("corrected", corrected)]
        },
        "limits": (
            "The one-second window and 1 m/s scale are exploratory and cause lag on "
            "acceleration. The radar-derived prior may share aliases and moving-target "
            "errors. Raw radar is causal but gyro interpolation and retrospective "
            "calibration use future information. No independent truth."
        ),
        "source_sha256": {
            str(p): sha256(p)
            for p in [Path(__file__), source, old_path, imu_path, cal_path, *files]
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
