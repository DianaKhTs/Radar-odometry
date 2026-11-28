"""Evaluate past-only pooled radar velocities as per-detection Doppler alias priors."""

import argparse
import contextlib
import io
import json
import platform
import subprocess
from collections import deque
from pathlib import Path
from zipfile import ZipFile

import matplotlib
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from dsp_project.audit import sha256
from dsp_project.gyro_calibration import integrate_gyro
from dsp_project.planar_velocity import fit_planar_velocity
from dsp_project.velocity import fit_robust_velocity

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

PERIOD = 64 * 0.4800833129250555
RESIDUAL = 0.6001041411563194


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    old_path = Path("results/20261128-radical-three-trajectories-01/trajectories.npz")
    future_path = Path("results/20261128-radical-future-scans-01/velocity.npz")
    imu_path = Path("results/20261117-radical-planar-02/imu.npz")
    calibration = Path("results/20261128-radical-stops-01/calibration.json")
    with np.load(old_path) as z:
        t, ns, baseline = z["time"], z["timestamp_ns"], z["native_velocity"]
    with np.load(future_path) as z:
        future = z["all_rejected_velocity"]
    with np.load(imu_path) as z:
        gt = (z["gyro_ns"] - ns[0]) * 1e-9
        gyro = z["gyro"]
    bias = np.array(json.loads(calibration.read_text())["gyro_bias_optical_rad_s"])
    lo, hi = np.searchsorted(gt, t[0], side="right") - 1, np.searchsorted(gt, t[-1]) + 1
    if lo < 0 or hi > len(gt) or np.diff(gt[lo:hi]).max() > 0.03:
        raise ValueError("Incomplete gyro coverage")
    optical = Rotation.from_matrix([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
    q = Slerp(gt[lo:hi], integrate_gyro(gt[lo:hi], gyro[lo:hi], bias))(t)
    q = optical.inv() * q[0].inv() * q * optical
    files = sorted(Path(".").glob("in_car_all_hann-*.zip"))
    entries = {}
    for p in files:
        with ZipFile(p) as z:
            for name in z.namelist():
                if "/points_capon/frame_" in name and name.endswith(".npz") and "(" not in name:
                    index = int(Path(name).stem[6:])
                    if index in entries:
                        raise ValueError("Duplicate frame")
                    entries[index] = p, name
    if set(entries) != set(range(len(t))):
        raise ValueError("Incomplete radar archive")
    prior = np.full_like(baseline, np.nan)
    corrected = np.full_like(baseline, np.nan)
    candidate_wraps = np.zeros(len(t), int)
    prior_inliers = np.zeros(len(t), int)
    current_inliers = np.zeros(len(t), int)
    current_count = np.zeros(len(t), int)
    prior_scans = np.zeros(len(t), int)
    history = deque()
    args.output.mkdir(parents=True, exist_ok=False)
    with contextlib.ExitStack() as stack:
        archives = {p: stack.enter_context(ZipFile(p)) for p in files}
        for i in range(len(t)):
            p, name = entries[i]
            with np.load(io.BytesIO(archives[p].read(name)), allow_pickle=False) as z:
                if int(z["timestamp_ns"]) != ns[i]:
                    raise ValueError("Radar timestamp mismatch")
                keep = (z["range_m"] >= 1) & ~z["angle_at_search_edge"]
                theta = np.deg2rad(z["azimuth_deg"][keep])
                doppler = z["radial_velocity_m_s"][keep]
            current_count[i] = len(doppler)
            while history and t[history[0][0]] < t[i] - 0.2:
                history.popleft()
            if history and len(doppler):
                angles, past_d = [], []
                for j, a, d in history:
                    rotated = (q[i].inv() * q[j]).apply(
                        np.c_[np.cos(a), np.sin(a), np.zeros(len(a))]
                    )
                    angles.extend(np.arctan2(rotated[:, 1], rotated[:, 0]))
                    past_d.extend(d)
                if len(past_d) >= 8:
                    try:
                        fit = fit_planar_velocity(
                            angles,
                            past_d,
                            method="ransac",
                            scale=RESIDUAL,
                            trials=48,
                            rng=np.random.default_rng(1729 + i),
                        )
                        inlier = abs(fit.residuals) <= RESIDUAL
                        if fit.condition <= 20 and inlier.sum() >= 8:
                            prior[i] = fit.velocity
                            prior_inliers[i] = int(inlier.sum())
                            prior_scans[i] = len(history)
                    except ValueError:
                        pass
            if np.isfinite(prior[i]).all() and len(doppler) >= 8:
                rays = np.c_[np.cos(theta), np.sin(theta)]
                # Unwrap to the nearest Doppler alias predicted from strictly past scans.
                k = np.rint((-rays @ prior[i] - doppler) / PERIOD).astype(int)
                unwrapped = doppler + PERIOD * k
                candidate_wraps[i] = int(np.count_nonzero(k))
                try:
                    fit, converged, _ = fit_robust_velocity(
                        rays,
                        unwrapped,
                        loss_scale=0.4800833129250555,
                        max_iterations=1000,
                        tolerance=1e-7,
                        initial_velocity=prior[i],
                    )
                    inlier = abs(fit.residuals) <= RESIDUAL
                    current_inliers[i] = int(inlier.sum())
                    if converged and fit.condition <= 20 and inlier.sum() >= 8:
                        corrected[i] = fit.velocity
                except ValueError:
                    pass
            history.append((i, theta, doppler))
            if i and i % 2000 == 0:
                print("processed", i, "/", len(t), flush=True)
                np.savez_compressed(
                    args.output / "checkpoint.npz", last_index=i, prior=prior, corrected=corrected
                )
    known = np.isfinite(baseline).all(axis=1)
    has_prior = np.isfinite(prior).all(axis=1)
    has_fit = np.isfinite(corrected).all(axis=1)
    matched = known & has_prior & has_fit
    delta = np.linalg.norm(corrected[matched] - baseline[matched], axis=1)
    prior_delta = np.linalg.norm(prior[matched] - baseline[matched], axis=1)
    test = (t >= 213) & (t <= 250)
    stationary = (t >= 134) & (t <= 195)
    np.savez_compressed(
        args.output / "velocity.npz",
        time=t,
        timestamp_ns=ns,
        baseline=baseline,
        past_prior=prior,
        corrected=corrected,
        candidate_wraps=candidate_wraps,
        prior_inliers=prior_inliers,
        current_inliers=current_inliers,
        prior_scans=prior_scans,
        current_count=current_count,
    )
    methods = [
        ("Existing future-pooled estimate", future, "gray"),
        ("Past-only pooled prior", prior, "blue"),
        ("Current scan, prior-assigned aliases", corrected, "red"),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True, sharey=True, layout="constrained")
    for ax, (label, vel, color) in zip(axes, methods, strict=True):
        ax.scatter(t, np.linalg.norm(vel, axis=1), s=2, color=color)
        ax.set(title=label, ylabel="Speed (m/s)", ylim=(0, 45))
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Time from first radar frame (s)")
    fig.savefig(args.output / "velocity_magnitude.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True, layout="constrained")
    axes[0].scatter(t, candidate_wraps, s=2)
    axes[0].set_ylabel("Assigned alias count")
    axes[1].scatter(t, current_inliers, s=2)
    axes[1].set(ylabel="Current-scan inliers", xlabel="Time from first radar frame (s)")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.savefig(args.output / "alias_support.png", dpi=160)
    plt.close(fig)
    result = {
        "protocol": (
            "At each scan fit RANSAC to detections from strictly preceding 0.20 s, "
            "gyro-rotate into current frame, >=8 pooled inliers. Assign each current "
            "radial Doppler its nearest 30.7253 m/s alias predicted by that prior. "
            "Seed current-frame Cauchy using past-only prior, require >=8 current inliers "
            "and condition <=20. Prior excludes current and future radar scans; "
            "retrospective gyro bias and right-bracket gyro interpolation used."
        ),
        "baseline_accepted": int(known.sum()),
        "past_prior_accepted": int(has_prior.sum()),
        "current_corrected_accepted": int(has_fit.sum()),
        "baseline_and_corrected_matched": int(matched.sum()),
        "prior_vs_baseline_delta_p50_p90_m_s": np.quantile(prior_delta, [0.5, 0.9]).tolist(),
        "corrected_vs_baseline_delta_p50_p90_m_s": np.quantile(delta, [0.5, 0.9]).tolist(),
        "matching_with_wrap_assignment": int((matched & (candidate_wraps > 0)).sum()),
        "frames_with_candidate_wrap": int((has_prior & (candidate_wraps > 0)).sum()),
        "detections_assigned_nonzero_wrap": int(candidate_wraps.sum()),
        "problem_interval": {
            "frames": int(test.sum()),
            "past_prior": int((test & has_prior).sum()),
            "current_fit": int((test & has_fit).sum()),
            "candidate_wrap_frames": int((test & has_prior & (candidate_wraps > 0)).sum()),
        },
        "stop_interval": {
            "frames": int(stationary.sum()),
            "past_prior": int((stationary & has_prior).sum()),
            "current_fit": int((stationary & has_fit).sum()),
            "corrected_speed_p90_m_s": float(
                np.quantile(np.linalg.norm(corrected[stationary & has_fit], axis=1), 0.9)
            )
            if (stationary & has_fit).any()
            else None,
        },
        "limitations": (
            "Prior and current Doppler estimates share scene objects and can share aliases. "
            "RANSAC inliers do not prove stationarity. Nearest alias can wrap moving "
            "reflectors and cannot resolve ambiguity without an independently correct prior. "
            "Nominal radar/gyro orientation and 0.2 s constant-velocity approximation "
            "are unverified. No ground truth."
        ),
        "source_sha256": {
            str(p): sha256(p)
            for p in [Path(__file__), old_path, future_path, imu_path, calibration, *files]
        },
        "revision": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        or None,
        "working_tree_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"])),
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
    }
    (args.output / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
