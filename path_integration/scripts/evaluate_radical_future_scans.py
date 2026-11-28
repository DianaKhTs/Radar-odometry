"""Pool current and future radar detections for rejected eight-inlier scans."""

import contextlib
import io
import json
import platform
import subprocess
from pathlib import Path
from zipfile import ZipFile

import matplotlib
import numpy as np
from reconstruct_radical_full import full_memory
from scipy.spatial.transform import Rotation, Slerp

from dsp_project.audit import sha256
from dsp_project.gyro_calibration import integrate_gyro
from dsp_project.planar_velocity import fit_planar_velocity
from dsp_project.velocity import fit_robust_velocity

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

MAX_FUTURE_S = 0.20


def main():
    previous = Path("results/20261128-radical-three-trajectories-01/trajectories.npz")
    stop = Path("results/20261128-radical-stops-01")
    imu_path = Path("results/20261117-radical-planar-02/imu.npz")
    output = Path("results/20261128-radical-future-scans-01")
    output.mkdir(parents=True, exist_ok=False)
    with np.load(previous) as z:
        time, ns, baseline = z["time"], z["timestamp_ns"], z["native_velocity"].copy()
    bias = np.array(json.loads((stop / "calibration.json").read_text())["gyro_bias_optical_rad_s"])
    with np.load(imu_path) as z:
        gt = (z["gyro_ns"] - ns[0]) * 1e-9
        gyro = z["gyro"]
    lo = np.searchsorted(gt, time[0], side="right") - 1
    hi = np.searchsorted(gt, time[-1], side="left") + 1
    if lo < 0 or hi > len(gt) or np.diff(gt[lo:hi]).max() > 0.03:
        raise ValueError("Unsupported gyro clock")
    optical = Rotation.from_matrix([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
    q = Slerp(gt[lo:hi], integrate_gyro(gt[lo:hi], gyro[lo:hi], bias))(time)
    q = optical.inv() * q[0].inv() * q * optical
    files = sorted(Path(".").glob("in_car_all_hann-*.zip"))
    entries = {}
    for file in files:
        with ZipFile(file) as archive:
            for name in archive.namelist():
                if "/points_capon/frame_" in name and name.endswith(".npz") and "(" not in name:
                    index = int(Path(name).stem[6:])
                    if index in entries:
                        raise ValueError("Duplicate scan")
                    entries[index] = file, name
    if set(entries) != set(range(len(time))):
        raise ValueError("Incomplete radar scans")
    results = {key: baseline.copy() for key in ("sparse_only", "all_rejected")}
    recovered = {key: np.zeros(len(time), bool) for key in results}
    scan_counts = np.zeros(len(time), int)
    eligible_counts = np.zeros(len(time), int)
    pooled_inliers = np.zeros(len(time), int)
    duration = np.zeros(len(time))
    rejected = ~np.isfinite(baseline).all(axis=1)
    with contextlib.ExitStack() as stack:
        archives = {f: stack.enter_context(ZipFile(f)) for f in files}

        def scan(index):
            file, name = entries[index]
            with np.load(io.BytesIO(archives[file].read(name))) as z:
                if int(z["timestamp_ns"]) != ns[index]:
                    raise ValueError("Radar timestamps changed")
                mask = (z["range_m"] >= 1.0) & ~z["angle_at_search_edge"]
                return np.deg2rad(z["azimuth_deg"][mask]), z["radial_velocity_m_s"][mask]

        for i in np.flatnonzero(rejected):
            theta, d = scan(i)
            eligible_counts[i] = len(d)
            right = np.searchsorted(time, time[i] + MAX_FUTURE_S, side="right")
            pooled_angles, pooled_d = [], []
            used = []
            for j in range(i, right):
                angles, doppler = (theta, d) if j == i else scan(j)
                rays = np.c_[np.cos(angles), np.sin(angles), np.zeros(len(angles))]
                relative = q[i].inv() * q[j]
                transformed = relative.apply(rays)
                # The gyro-derived relative rotation maps future rays into the
                # current radar frame. The fitted velocity is held constant in world axes.
                pooled_angles.append(np.arctan2(transformed[:, 1], transformed[:, 0]))
                pooled_d.append(doppler)
                used.append(j)
            angles = np.concatenate(pooled_angles)
            doppler = np.concatenate(pooled_d)
            if len(doppler) < 8:
                continue
            # The planar fit uses the horizontal bearing of each rotated ray.
            scan_counts[i] = len(used)
            duration[i] = time[used[-1]] - time[i]
            try:
                fit = fit_planar_velocity(
                    angles,
                    doppler,
                    method="ransac",
                    scale=0.6001041411563194,
                    trials=48,
                    rng=np.random.default_rng(1729 + i),
                )
            except ValueError:
                continue
            mask = abs(fit.residuals) <= 0.6001041411563194
            pooled_inliers[i] = int(mask.sum())
            if fit.condition > 20 or mask.sum() < 8:
                continue
            rays = np.column_stack([np.cos(angles), np.sin(angles)])
            try:
                cauchy, ok, _ = fit_robust_velocity(
                    rays,
                    doppler,
                    loss_scale=0.4800833129250555,
                    max_iterations=1000,
                    tolerance=1e-7,
                    initial_velocity=fit.velocity,
                )
            except ValueError:
                ok = False
            v = fit.velocity
            if (
                ok
                and cauchy.condition <= 20
                and (abs(cauchy.residuals) <= 0.6001041411563194).sum() >= 8
            ):
                v = cauchy.velocity
            results["all_rejected"][i] = v
            recovered["all_rejected"][i] = True
            if len(d) < 8:
                results["sparse_only"][i] = v
                recovered["sparse_only"][i] = True
    output_arrays = {
        "time": time,
        "timestamp_ns": ns,
        "current_eligible": eligible_counts,
        "pooled_scans": scan_counts,
        "pooled_inliers": pooled_inliers,
        "future_duration_s": duration,
    }
    summary = {}
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True, sharey=True, layout="constrained")
    for ax, (label, values, color) in zip(
        axes,
        [
            ("Baseline", baseline, "gray"),
            ("Fewer than 8 detections", results["sparse_only"], "blue"),
            ("All rejected scans", results["all_rejected"], "red"),
        ],
        strict=True,
    ):
        world = q.apply(np.c_[values, np.zeros(len(time))])
        smooth = full_memory(time, world, 0.25)
        speed = np.linalg.norm(smooth, axis=1)
        ax.plot(time, speed, color=color, linewidth=0.8)
        ax.set(title=label, ylabel="Speed (m/s)", ylim=(0, 20))
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Time from first radar frame (s)")
    fig.suptitle("Full-memory velocity with current and future detections")
    fig.savefig(output / "velocity_magnitude.png", dpi=160)
    plt.close(fig)
    for key, values in results.items():
        ok = np.isfinite(values).all(axis=1)
        speed = np.linalg.norm(values[recovered[key]], axis=1)
        ids = np.flatnonzero(ok)
        output_arrays[key + "_velocity"] = values
        output_arrays[key + "_recovered"] = recovered[key]
        summary[key] = {
            "accepted_frames": int(ok.sum()),
            "newly_recovered": int(recovered[key].sum()),
            "gaps_over_0_25_s": int((np.diff(time[ids]) > 0.25).sum()),
            "recovered_speed_p50_p90_max_m_s": np.quantile(speed, [0.5, 0.9, 1]).tolist()
            if len(speed)
            else [],
            "recovered_speeds_above_20_m_s": int((speed > 20).sum()),
        }
    np.savez_compressed(output / "velocity.npz", **output_arrays)
    report = {
        "protocol": (
            "Existing accepted velocities frozen. Rejected scans use current and up to "
            "0.20 s future scans. Gyro rotates bearing rays into current nominal radar "
            "axes. Constant world velocity assumed. At least 8 pooled inliers, "
            "0.600104 m/s residual, condition <=20, 48 trials. The sparse-only case "
            "triggers strictly below 8 current eligible detections. Additional "
            "all-rejected diagnostic also includes failed consensus."
        ),
        "baseline_accepted": int((~rejected).sum()),
        "sparse_rejected": int((rejected & (eligible_counts < 8)).sum()),
        "results": summary,
        "limitations": (
            "Future samples are correlated and may include moving reflections. Timing and "
            "gyro mapping are nominal. Temporal acceleration is not modeled. Rotated rays "
            "are projected onto the radar plane. Quantities are not ground-truth errors."
        ),
        "source_sha256": {
            str(p): sha256(p)
            for p in [Path(__file__), previous, stop / "calibration.json", imu_path, *files]
        },
        "revision": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        or None,
        "working_tree_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"])),
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
