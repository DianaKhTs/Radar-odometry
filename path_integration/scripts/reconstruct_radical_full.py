"""Reconstruct three full-drive RaDICaL radar/gyro variants."""

import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from dsp_project.gyro_calibration import integrate_gyro
from dsp_project.offline_velocity import smooth_velocity, timestamp_weights
from dsp_project.velocity import fit_robust_velocity

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def rolling(t, velocity, max_gap):
    """Commit a bounded-memory quadratic estimate with one second lookahead."""
    n = len(t)
    out = np.full_like(velocity, np.nan)
    for i in range(n):
        if not np.isfinite(velocity[i]).all():
            continue
        lo = np.searchsorted(t, t[i] - 8)
        hi = np.searchsorted(t, t[i] + 1, side="right")
        good = np.flatnonzero(np.isfinite(velocity[lo:hi]).all(axis=1)) + lo
        breaks = np.flatnonzero(np.diff(t[good]) > max_gap)
        left = good[np.r_[0, breaks + 1]]
        right = good[np.r_[breaks, len(good) - 1]]
        which = np.flatnonzero((left <= i) & (right >= i))
        if not len(which):
            continue
        selected = good[(good >= left[which[0]]) & (good <= right[which[0]])]
        if len(selected) < 2:
            out[i] = velocity[i]
            continue
        values, _ = smooth_velocity(
            t[selected],
            velocity[selected],
            timestamp_weights(t)[selected],
            tau_s=0.3,
            order=1,
            loss="quadratic",
        )
        out[i] = values[np.searchsorted(selected, i)]
    return out


def integrate(t, v, max_gap):
    p = np.full_like(v, np.nan)
    good = np.flatnonzero(np.isfinite(v).all(axis=1))
    runs = np.split(good, np.flatnonzero(np.diff(t[good]) > max_gap) + 1)
    for idx in runs:
        if not len(idx):
            continue
        p[idx[0]] = 0
        dt = np.diff(t[idx])
        p[idx[1:]] = np.cumsum((v[idx[:-1]] + v[idx[1:]]) * dt[:, None] / 2, axis=0)
    return p, runs


def full_memory(t, velocity, max_gap):
    """Smooth every supported segment with all its radar velocity observations."""
    out = np.full_like(velocity, np.nan)
    good = np.flatnonzero(np.isfinite(velocity).all(axis=1))
    for segment in np.split(good, np.flatnonzero(np.diff(t[good]) > max_gap) + 1):
        if len(segment) < 2:
            out[segment] = velocity[segment]
            continue
        out[segment], _ = smooth_velocity(
            t[segment],
            velocity[segment],
            timestamp_weights(t)[segment],
            tau_s=0.3,
            order=1,
            loss="quadratic",
        )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = Path("results/20261128-radical-stops-01")
    with np.load(root / "radar.npz") as z:
        ns, seed = z["time_ns"], z["velocity"]
    t = (ns - ns[0]) * 1e-9
    bias = np.array(json.loads((root / "calibration.json").read_text())["gyro_bias_optical_rad_s"])
    with np.load("results/20261117-radical-planar-02/imu.npz") as z:
        gt = (z["gyro_ns"] - ns[0]) * 1e-9
        gyro = z["gyro"].copy()
        at = (z["accel_ns"] - ns[0]) * 1e-9
        accel = z["accel"].copy()
    lo = np.searchsorted(gt, t[0], side="right") - 1
    hi = np.searchsorted(gt, t[-1], side="left") + 1
    if lo < 0 or hi > len(gt) or np.diff(gt[lo:hi]).max() > 0.03:
        raise ValueError("Gyro clock does not support full drive")
    optical = Rotation.from_matrix([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
    q = Slerp(gt[lo:hi], integrate_gyro(gt[lo:hi], gyro[lo:hi], bias))(t)
    q = optical.inv() * q[0].inv() * q * optical
    force = accel[(at >= 134) & (at < 195)].mean(axis=0)
    # The frame relationship is nominal and force also includes unknown bias.
    radar_force = optical.inv().apply(force)
    tilt = Rotation.align_vectors([[0, 0, 1]], [radar_force / np.linalg.norm(radar_force)])[0]
    cloud_files = sorted(Path(".").glob("in_car_all_hann-*.zip"))
    entries = {}
    for path in cloud_files:
        with ZipFile(path) as z:
            for name in z.namelist():
                if "/points_capon/frame_" in name and name.endswith(".npz") and "(" not in name:
                    entries[int(Path(name).stem[6:])] = (path, name)
    if set(entries) != set(range(len(t))):
        raise ValueError("Incomplete point cloud coverage")
    v = np.full((len(t), 2), np.nan)
    valid = np.isfinite(seed).all(axis=1)
    selected = 0
    import contextlib

    with contextlib.ExitStack() as stack:
        archives = {p: stack.enter_context(ZipFile(p)) for p in cloud_files}
        for i in np.flatnonzero(valid):
            path, name = entries[i]
            with np.load(io.BytesIO(archives[path].read(name))) as z:
                if z["timestamp_ns"] != ns[i]:
                    raise ValueError("Timestamp mismatch")
                mask = (z["range_m"] >= 1) & ~z["angle_at_search_edge"]
                theta = np.deg2rad(z["azimuth_deg"][mask])
                d = z["radial_velocity_m_s"][mask]
                points = np.column_stack([np.cos(theta), np.sin(theta)])
                try:
                    fit, ok, _ = fit_robust_velocity(
                        points,
                        d,
                        loss_scale=0.4800833129250555,
                        max_iterations=1000,
                        tolerance=1e-7,
                        initial_velocity=seed[i],
                    )
                except ValueError:
                    continue
                if (
                    ok
                    and fit.condition <= 20
                    and (np.abs(fit.residuals) <= 0.6001041411563194).sum() >= 8
                ):
                    v[i] = fit.velocity
                    selected += 1
                else:
                    v[i] = seed[i]
    rotations = {
        "upright_full": q,
        "gravity_rolling": tilt * q,
        "upright_rolling": q,
        "upright_raw": q,
    }
    paths, speeds, counts = {}, {}, {}
    for name, rot in rotations.items():
        world = rot.apply(np.c_[v, np.zeros(len(t))])
        if name.endswith("rolling"):
            world = rolling(t, world, 0.25)
        elif name == "upright_full":
            world = full_memory(t, world, 0.25)
        position, runs = integrate(t, world, 0.25)
        paths[name] = position
        speeds[name] = np.linalg.norm(world, axis=1)
        counts[name] = [
            {"start_s": float(t[x[0]]), "end_s": float(t[x[-1]]), "frames": len(x)}
            for x in runs
            if len(x)
        ]
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        args.output / "trajectories.npz",
        time=t,
        timestamp_ns=ns,
        native_velocity=v,
        **{f"{k}_position": x for k, x in paths.items()},
        **{f"{k}_speed": x for k, x in speeds.items()},
    )
    labels = {
        "upright_full": "Upright + full-memory smoothing",
        "gravity_rolling": "Gravity initialization + rolling",
        "upright_rolling": "Upright + rolling",
        "upright_raw": "Upright + seeded velocity",
    }
    colors = {
        "upright_full": "purple",
        "gravity_rolling": "blue",
        "upright_rolling": "red",
        "upright_raw": "green",
    }
    fig, axes = plt.subplots(1, 4, figsize=(20, 6), sharex=True, sharey=True, layout="constrained")
    for ax, (name, p) in zip(axes, paths.items(), strict=True):
        good = np.flatnonzero(np.isfinite(p).all(axis=1))
        segments = np.split(good, np.flatnonzero(np.diff(t[good]) > 0.25) + 1)
        for segment in segments:
            if not len(segment):
                continue
            ax.plot(p[segment, 0], p[segment, 1], linewidth=1, color=colors[name])
            ax.scatter(*p[segment[0], :2], marker="o", s=18, color=colors[name], zorder=3)
            ax.scatter(*p[segment[-1], :2], marker="x", s=25, color=colors[name], zorder=3)
        ax.set(title=labels[name], xlabel="Local x (m)")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Local y (m)")
    axes[0].scatter([], [], marker="o", color="black", label="Segment start")
    axes[0].scatter([], [], marker="x", color="black", label="Segment end")
    axes[0].legend()
    fig.suptitle("RaDICaL trajectories — each segment starts at zero")
    fig.savefig(args.output / "trajectories.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(4, 1, figsize=(12, 11), sharex=True, sharey=True, layout="constrained")
    for ax, (name, speed) in zip(axes, speeds.items(), strict=True):
        ax.plot(t, speed, linewidth=0.8, color=colors[name])
        ax.set(title=labels[name], ylabel="Speed (m/s)", ylim=(0, 20))
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Time from first radar frame (s)")
    fig.suptitle("Estimated velocity magnitude")
    fig.savefig(args.output / "velocity_magnitude.png", dpi=160)
    plt.close(fig)
    report = {
        "gyro_bias_rad_s": bias.tolist(),
        "gravity_force_raw_accel_m_s2": force.tolist(),
        "gravity_tilt_deg": float(np.rad2deg(tilt.magnitude())),
        "calibration_interval_s": [134, 195],
        "seed": "Capon RANSAC seeded Cauchy; fallback to admitted RANSAC",
        "seeded_cauchy_converged": selected,
        "admitted_ransac": int(valid.sum()),
        "rolling": {
            "history_s": 8,
            "lookahead_s": 1,
            "tau_s": 0.3,
            "update": "each radar scan",
            "method": "bounded local quadratic fit without condensed history",
        },
        "gap_limit_s": 0.25,
        "segments": counts,
        "assumptions": (
            "Retrospective stop calibration applied from start. Gravity attitude uses nominal "
            "accel/gyro optical axes and fixed initial tilt, which may differ between moving "
            "and stopped intervals. Radar-origin 2D velocities, no lever arm. "
            "Local segments restart at zero. No ground truth."
        ),
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
