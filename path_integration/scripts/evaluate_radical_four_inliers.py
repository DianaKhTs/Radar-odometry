"""Compare four-inlier Capon velocity admission with the saved eight-inlier replay."""

import contextlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib
import numpy as np
from reconstruct_radical_full import full_memory, rolling
from scipy.spatial.transform import Rotation, Slerp

from dsp_project.audit import sha256
from dsp_project.gyro_calibration import integrate_gyro
from dsp_project.planar_velocity import fit_planar_velocity
from dsp_project.velocity import fit_robust_velocity

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def main():
    root = Path("results/20261128-radical-three-trajectories-01")
    source = Path("results/20261128-radical-stops-01")
    output = Path("results/20261128-radical-four-inliers-01")
    output.mkdir(parents=True, exist_ok=False)
    with np.load(root / "trajectories.npz") as z:
        t, ns, velocity = z["time"], z["timestamp_ns"], z["native_velocity"].copy()
    with np.load(source / "radar.npz") as z:
        seed = z["velocity"].copy()
    old = np.isfinite(seed).all(axis=1)
    files = sorted(Path(".").glob("in_car_all_hann-*.zip"))
    entries = {}
    for file in files:
        with ZipFile(file) as archive:
            for name in archive.namelist():
                if "/points_capon/frame_" in name and name.endswith(".npz") and "(" not in name:
                    entries[int(Path(name).stem[6:])] = (file, name)
    if set(entries) != set(range(len(t))):
        raise ValueError("Incomplete cloud archive")
    recovered = np.zeros(len(t), bool)
    inlier_counts = np.zeros(len(t), int)
    with contextlib.ExitStack() as stack:
        archives = {p: stack.enter_context(ZipFile(p)) for p in files}
        for i in np.flatnonzero(~old):
            file, name = entries[i]
            with np.load(io.BytesIO(archives[file].read(name))) as z:
                if z["timestamp_ns"] != ns[i]:
                    raise ValueError("Timestamp mismatch")
                mask = (z["range_m"] >= 1) & ~z["angle_at_search_edge"]
                theta = np.deg2rad(z["azimuth_deg"][mask])
                doppler = z["radial_velocity_m_s"][mask]
                if len(doppler) < 8:
                    continue
                try:
                    fit = fit_planar_velocity(
                        theta,
                        doppler,
                        method="ransac",
                        scale=0.6001041411563194,
                        trials=48,
                        rng=np.random.default_rng(1729 + i),
                    )
                except ValueError:
                    continue
                n = int((abs(fit.residuals) <= 0.6001041411563194).sum())
                if n < 4 or fit.condition > 20:
                    continue
                rays = np.column_stack([np.cos(theta), np.sin(theta)])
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
                if (
                    ok
                    and cauchy.condition <= 20
                    and (abs(cauchy.residuals) <= 0.6001041411563194).sum() >= 4
                ):
                    velocity[i] = cauchy.velocity
                else:
                    velocity[i] = fit.velocity
                recovered[i] = True
                inlier_counts[i] = n
    bias = np.array(
        json.loads((source / "calibration.json").read_text())["gyro_bias_optical_rad_s"]
    )
    with np.load("results/20261117-radical-planar-02/imu.npz") as z:
        gt = (z["gyro_ns"] - ns[0]) * 1e-9
        gyro = z["gyro"]
        at = (z["accel_ns"] - ns[0]) * 1e-9
        force = z["accel"][(at >= 134) & (at < 195)].mean(axis=0)
    lo = np.searchsorted(gt, t[0], side="right") - 1
    hi = np.searchsorted(gt, t[-1], side="left") + 1
    optical = Rotation.from_matrix([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
    q = Slerp(gt[lo:hi], integrate_gyro(gt[lo:hi], gyro[lo:hi], bias))(t)
    q = optical.inv() * q[0].inv() * q * optical
    radar_force = optical.inv().apply(force)
    tilt = Rotation.align_vectors([[0, 0, 1]], [radar_force / np.linalg.norm(radar_force)])[0]
    raw = q.apply(np.c_[velocity, np.zeros(len(t))])
    tilted = (tilt * q).apply(np.c_[velocity, np.zeros(len(t))])
    methods = [
        ("full", "Upright + full-memory smoothing", "purple", full_memory(t, raw, 0.25)),
        ("gravity", "Gravity initialization + rolling", "blue", rolling(t, tilted, 0.25)),
        ("rolling", "Upright + rolling", "red", rolling(t, raw, 0.25)),
        ("raw", "Upright + seeded velocity", "green", raw),
    ]
    fig, axes = plt.subplots(4, 1, figsize=(12, 11), sharex=True, sharey=True, layout="constrained")
    arrays = {}
    for ax, (name, label, color, world) in zip(axes, methods, strict=True):
        speed = np.linalg.norm(world, axis=1)
        arrays[name + "_speed"] = speed
        ax.plot(t, speed, linewidth=0.8, color=color)
        ax.set(title=label, ylabel="Speed (m/s)", ylim=(0, 20))
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Time from first radar frame (s)")
    fig.suptitle("Estimated velocity magnitude — minimum four Doppler inliers")
    fig.savefig(output / "velocity_magnitude.png", dpi=160)
    plt.close(fig)
    np.savez_compressed(
        output / "velocity.npz",
        time=t,
        timestamp_ns=ns,
        native_velocity=velocity,
        recovered=recovered,
        inlier_counts=inlier_counts,
        **arrays,
    )
    admitted = np.isfinite(velocity).all(axis=1)
    good = np.flatnonzero(admitted)
    raw_speed = np.linalg.norm(velocity, axis=1)
    report = {
        "total_frames": len(t),
        "baseline_admitted": int(old.sum()),
        "newly_admitted": int(recovered.sum()),
        "admitted": int(admitted.sum()),
        "remaining_gaps_over_0_25_s": int((np.diff(t[good]) > 0.25).sum()),
        "newly_admitted_inlier_counts": {
            str(i): int(np.sum(inlier_counts[recovered] == i))
            for i in np.unique(inlier_counts[recovered])
        },
        "newly_admitted_speed_quantiles_m_s": np.quantile(
            raw_speed[recovered], [0.5, 0.9, 0.99, 1]
        ).tolist(),
        "newly_admitted_over_20_m_s": int(np.sum(raw_speed[recovered] > 20)),
        "protocol": (
            "Minimum 4 inliers, minimum 8 eligible points, unchanged 0.6001 m/s residual "
            "threshold, 48 RANSAC trials, seed 1729+frame, condition <=20, "
            "unchanged saved baseline velocities."
        ),
        "source_sha256": {
            str(p): sha256(p)
            for p in [Path(__file__), root / "trajectories.npz", source / "radar.npz", *files]
        },
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
