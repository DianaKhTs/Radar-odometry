"""Test candidate Doppler aliases against the RaDICaL pooled velocity prior."""

import contextlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

from dsp_project.audit import sha256
from dsp_project.gyro_calibration import integrate_gyro

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

PERIOD = 2 * 15.362666013601776


def wrap(x):
    return (x + PERIOD / 2) % PERIOD - PERIOD / 2


def main():
    root = Path("results/20261128-radical-future-scans-01")
    output = Path("results/20261128-radical-wrap-01")
    output.mkdir(parents=True, exist_ok=False)
    with np.load(root / "velocity.npz") as z:
        t, ns, prior = z["time"], z["timestamp_ns"], z["all_rejected_velocity"]
    bias_path = Path("results/20261128-radical-stops-01/calibration.json")
    bias = json.loads(bias_path.read_text())["gyro_bias_optical_rad_s"]
    imu_path = Path("results/20261117-radical-planar-02/imu.npz")
    with np.load(imu_path) as z:
        gt = (z["gyro_ns"] - ns[0]) * 1e-9
        gyro = z["gyro"]
    lo = np.searchsorted(gt, t[0], side="right") - 1
    hi = np.searchsorted(gt, t[-1]) + 1
    optical = Rotation.from_matrix([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
    q = Slerp(gt[lo:hi], integrate_gyro(gt[lo:hi], gyro[lo:hi], np.array(bias)))(t)
    q = optical.inv() * q[0].inv() * q * optical
    files = sorted(Path(".").glob("in_car_all_hann-*.zip"))
    entries = {}
    for file in files:
        with ZipFile(file) as z:
            for name in z.namelist():
                if "/points_capon/frame_" in name and name.endswith(".npz") and "(" not in name:
                    entries[int(Path(name).stem[6:])] = file, name
    # Analyze a contiguous high-speed section and evenly spaced control scans.
    targets = np.unique(
        np.r_[
            np.flatnonzero((t >= 213) & (t <= 250))[::5], np.linspace(0, len(t) - 1, 150, dtype=int)
        ]
    )
    rows = []
    saved = np.full_like(prior, np.nan)
    with contextlib.ExitStack() as stack:
        archives = {f: stack.enter_context(ZipFile(f)) for f in files}
        for i in targets:
            if not np.isfinite(prior[i]).all():
                continue
            angles, dopplers = [], []
            for j in range(i, np.searchsorted(t, t[i] + 0.2, side="right")):
                file, name = entries[j]
                with np.load(io.BytesIO(archives[file].read(name))) as z:
                    if int(z["timestamp_ns"]) != ns[j]:
                        raise ValueError("Changed radar clock")
                    mask = (z["range_m"] >= 1) & ~z["angle_at_search_edge"]
                    a, d = np.deg2rad(z["azimuth_deg"][mask]), z["radial_velocity_m_s"][mask]
                rays = (q[i].inv() * q[j]).apply(np.c_[np.cos(a), np.sin(a), np.zeros(len(a))])
                angles.extend(np.arctan2(rays[:, 1], rays[:, 0]))
                dopplers.extend(d)
            a, d = np.asarray(angles), np.asarray(dopplers)
            if len(d) < 8:
                continue
            rays = np.c_[np.cos(a), np.sin(a)]
            start = prior[i]
            # A bounded local prior limits spurious alias changes. Loss and
            # trust radius are diagnostic assumptions, not learned noise.
            result = least_squares(
                lambda v, d=d, rays=rays, start=start: np.r_[wrap(d + rays @ v), (v - start) / 2.0],
                start,
                loss="soft_l1",
                f_scale=0.6,
                max_nfev=100,
            )
            v = result.x
            n = np.rint((-rays @ v - d) / PERIOD).astype(int)
            unwrapped_residual = d + PERIOD * n + rays @ v
            inliers = abs(unwrapped_residual) <= 0.6001041411563194
            singular = np.linalg.svd(rays[inliers], compute_uv=False)
            condition = singular[0] / singular[-1] if len(singular) == 2 and singular[-1] else 1e12
            if not result.success or inliers.sum() < 8 or condition > 20:
                continue
            saved[i] = v
            rows.append(
                {
                    "frame": int(i),
                    "time_s": float(t[i]),
                    "detections": len(d),
                    "wrapped_detections": int(np.count_nonzero(n)),
                    "inliers": int(inliers.sum()),
                    "speed_before_m_s": float(np.linalg.norm(start)),
                    "speed_after_m_s": float(np.linalg.norm(v)),
                    "velocity_change_m_s": float(np.linalg.norm(v - start)),
                }
            )
    np.savez_compressed(output / "diagnostics.npz", time=t, original_velocity=prior, velocity=saved)
    subset = [r for r in rows if 213 <= r["time_s"] <= 250]
    changed = [r for r in subset if r["wrapped_detections"]]
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, layout="constrained")
    axes[0].plot(
        t,
        np.linalg.norm(prior, axis=1),
        color="gray",
        linewidth=0.7,
        label="Existing pooled velocity",
    )
    axes[0].scatter(
        t, np.linalg.norm(saved, axis=1), color="red", s=8, label="Wrapped-residual fit"
    )
    axes[0].set(ylabel="Speed (m/s)", ylim=(0, 35))
    axes[0].legend()
    axes[1].scatter([r["time_s"] for r in rows], [r["wrapped_detections"] for r in rows], s=8)
    axes[1].set(xlabel="Time from first radar frame (s)", ylabel="Assigned wrapped returns")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.savefig(output / "doppler_wrap.png", dpi=160)
    plt.close(fig)
    result = {
        "period_m_s": PERIOD,
        "ambiguous_interval_m_s": [-PERIOD / 2, PERIOD / 2],
        "protocol": (
            "Current plus 0.2 s future pooled detections, nominal gyro-compensated planar "
            "rays. Soft-L1 periodic residual, initialized and regularized around existing "
            "pooled estimate. Every fifth frame in 213–250 s plus 150 evenly spaced "
            "controls. No external truth."
        ),
        "total_fits": len(rows),
        "target_213_250_fits": len(subset),
        "target_frames_with_assigned_wraps": len(changed),
        "target_median_velocity_change_m_s": float(
            np.median([r["velocity_change_m_s"] for r in subset])
        )
        if subset
        else None,
        "target_p90_velocity_change_m_s": float(
            np.quantile([r["velocity_change_m_s"] for r in subset], 0.9)
        )
        if subset
        else None,
        "target_median_speed_before_after_m_s": [
            float(np.median([r[k] for r in subset]))
            for k in ("speed_before_m_s", "speed_after_m_s")
        ]
        if subset
        else [],
        "interpretation": (
            "Locally prior-regularized hypotheses, not uniquely identifiable aliases. "
            "Shared radar prior means baseline agreement does not establish physical accuracy."
        ),
        "frames": rows,
        "source_sha256": {
            str(p): sha256(p)
            for p in [Path(__file__), root / "velocity.npz", bias_path, imu_path, *files]
        },
    }
    (output / "report.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
