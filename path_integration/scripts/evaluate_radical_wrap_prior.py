"""Compare modular Doppler fits with a bounded-age last-accepted velocity prior."""

import contextlib
import io
import json
import platform
import subprocess
from pathlib import Path
from zipfile import ZipFile

import matplotlib
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

from dsp_project.audit import sha256
from dsp_project.gyro_calibration import integrate_gyro
from dsp_project.velocity import fit_robust_velocity

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

PERIOD = 64 * 0.4800833129250555
SCALE = 0.6001041411563194
MAX_AGE = 2.0
MAX_LOOKAHEAD = 0.2


def residual(v, rays, doppler):
    return (doppler + rays @ v + PERIOD / 2) % PERIOD - PERIOD / 2


def candidate(rays, doppler, seed):
    result = least_squares(
        lambda v: residual(v, rays, doppler),
        seed,
        bounds=(-45, 45),
        loss="soft_l1",
        f_scale=SCALE,
        max_nfev=80,
    )
    e = residual(result.x, rays, doppler)
    inside = abs(e) <= SCALE
    singular = np.linalg.svd(rays[inside], compute_uv=False)
    if (
        not result.success
        or inside.sum() < 8
        or len(singular) != 2
        or singular[-1] <= 0
        or singular[0] / singular[-1] > 20
    ):
        return None
    return result.x, int(inside.sum()), float(np.mean(np.minimum((e / SCALE) ** 2, 1)))


def main():
    ref = Path("results/20261128-radical-three-trajectories-01/trajectories.npz")
    pooled_path = Path("results/20261128-radical-future-scans-01/velocity.npz")
    calibration = Path("results/20261128-radical-stops-01/calibration.json")
    imu_path = Path("results/20261117-radical-planar-02/imu.npz")
    out = Path("results/20261128-radical-wrap-full-01")
    out.mkdir(parents=True, exist_ok=False)
    with np.load(ref) as z:
        t, ns, baseline = z["time"], z["timestamp_ns"], z["native_velocity"]
    with np.load(pooled_path) as z:
        pooled = z["all_rejected_velocity"]
    bias = np.array(json.loads(calibration.read_text())["gyro_bias_optical_rad_s"])
    with np.load(imu_path) as z:
        gt, gyro = (z["gyro_ns"] - ns[0]) * 1e-9, z["gyro"]
    lo = np.searchsorted(gt, t[0], side="right") - 1
    hi = np.searchsorted(gt, t[-1]) + 1
    if lo < 0 or hi > len(gt) or np.diff(gt[lo:hi]).max() > 0.03:
        raise ValueError("Unsupported gyro timestamps")
    optical = Rotation.from_matrix([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
    q = Slerp(gt[lo:hi], integrate_gyro(gt[lo:hi], gyro[lo:hi], bias))(t)
    q = optical.inv() * q[0].inv() * q * optical
    files = sorted(Path(".").glob("in_car_all_hann-*.zip"))
    entries = {}
    for p in files:
        with ZipFile(p) as z:
            for n in z.namelist():
                if "/points_capon/frame_" in n and n.endswith(".npz") and "(" not in n:
                    entries[int(Path(n).stem[6:])] = p, n
    if set(entries) != set(range(len(t))):
        raise ValueError("Incomplete radar scans")
    test = np.arange(len(t))
    good = np.isfinite(baseline).all(axis=1)
    anchor_ids = np.flatnonzero(good)
    brute = np.full_like(baseline, np.nan)
    informed = np.full_like(baseline, np.nan)
    converged = np.full_like(baseline, np.nan)
    age = np.full(len(t), np.nan)
    support = np.zeros((len(t), 2), int)
    prior_distance = np.full((len(t), 2), np.nan)
    frame_consensus = np.zeros((len(t), 2), int)
    with contextlib.ExitStack() as stack:
        archives = {p: stack.enter_context(ZipFile(p)) for p in files}
        for i in test:
            file, name = entries[i]
            with np.load(io.BytesIO(archives[file].read(name))) as z:
                if int(z["timestamp_ns"]) != ns[i]:
                    raise ValueError("Radar timestamp mismatch")
                mask = (z["range_m"] >= 1) & ~z["angle_at_search_edge"]
                angle = np.deg2rad(z["azimuth_deg"][mask])
                doppler = z["radial_velocity_m_s"][mask]
            if len(doppler) >= 2:
                try:
                    fit, ok, _ = fit_robust_velocity(
                        np.c_[np.cos(angle), np.sin(angle)],
                        doppler,
                        loss_scale=0.4800833129250555,
                        max_iterations=1000,
                        tolerance=1e-7,
                    )
                    if ok:
                        converged[i] = fit.velocity
                except ValueError:
                    pass
            if i % 1000 == 0:
                print("processed", i, "of", len(t), flush=True)
                np.savez_compressed(
                    out / "checkpoint.npz",
                    time=t,
                    converged=converged,
                    brute=brute,
                    informed=informed,
                    last_processed=i,
                )
            if not np.isfinite(pooled[i]).all():
                continue
            previous = np.searchsorted(anchor_ids, i, side="left") - 1
            if previous < 0:
                continue
            anchor = anchor_ids[previous]
            age[i] = t[i] - t[anchor]
            angles, ds, frame_ids = [], [], []
            for j in range(i, np.searchsorted(t, t[i] + MAX_LOOKAHEAD, side="right")):
                file, name = entries[j]
                with np.load(io.BytesIO(archives[file].read(name))) as z:
                    if int(z["timestamp_ns"]) != ns[j]:
                        raise ValueError("Radar timestamp mismatch")
                    mask = (z["range_m"] >= 1) & ~z["angle_at_search_edge"]
                    angle = np.deg2rad(z["azimuth_deg"][mask])
                    d = z["radial_velocity_m_s"][mask]
                rr = (q[i].inv() * q[j]).apply(
                    np.c_[np.cos(angle), np.sin(angle), np.zeros(len(angle))]
                )
                angles.extend(np.arctan2(rr[:, 1], rr[:, 0]))
                ds.extend(d)
                frame_ids.extend([j] * len(d))
            if len(ds) < 8:
                continue
            angles, ds, frame_ids = np.asarray(angles), np.asarray(ds), np.asarray(frame_ids)
            rays = np.c_[np.cos(angles), np.sin(angles)]
            prev_world = q[anchor].apply(np.r_[baseline[anchor], 0.0])
            prev = q[i].inv().apply(prev_world)[:2]
            seeds = [pooled[i], prev, np.zeros(2)]
            for shift in ([PERIOD, 0], [-PERIOD, 0], [0, PERIOD], [0, -PERIOD]):
                seeds.append(np.clip(pooled[i] + shift, -44.9, 44.9))
            options = []
            for seed in seeds:
                result = candidate(rays, ds, np.clip(seed, -44.9, 44.9))
                if result and not any(np.linalg.norm(result[0] - x[0]) < 0.05 for x in options):
                    options.append(result)
            if not options:
                continue
            # The brute fit chooses the highest pooled consensus. The
            # continuity fit favors current-frame agreement and a fresh prior.
            b = min(options, key=lambda x: (-x[1], x[2]))
            current = frame_ids == i

            def score(item, current=current, rays=rays, ds=ds, prev=prev):
                v, _, cost = item
                current_cost = (
                    np.mean(np.minimum((residual(v, rays[current], ds[current]) / SCALE) ** 2, 1))
                    if current.any()
                    else cost
                )
                return (
                    current_cost + 0.25 * cost + 0.25 * min((np.linalg.norm(v - prev) / 3) ** 2, 16)
                )

            c = min(options, key=score) if age[i] <= MAX_AGE else None
            for col, item, target in [(0, b, brute), (1, c, informed)]:
                if item is None:
                    continue
                v, n, _ = item
                target[i] = v
                support[i, col] = n
                prior_distance[i, col] = np.linalg.norm(v - prev)
                frame_consensus[i, col] = int(
                    (abs(residual(v, rays[current], ds[current])) <= SCALE).sum()
                )
    np.savez_compressed(
        out / "velocity.npz",
        time=t,
        brute_velocity=brute,
        prior_velocity=informed,
        converged_velocity=converged,
        baseline_velocity=baseline,
        pooled_velocity=pooled,
        prior_age_s=age,
        pooled_inliers=support,
        current_inliers=frame_consensus,
        distance_to_prior=prior_distance,
    )
    fig, axes = plt.subplots(4, 1, figsize=(12, 11), sharex=True, sharey=True, layout="constrained")
    for ax, v, label, color in zip(
        axes,
        (converged, pooled, brute, informed),
        (
            "Converged Cauchy fits",
            "Pooled estimate",
            "Brute alias consensus",
            "Prior + current-frame consensus",
        ),
        ("green", "gray", "purple", "blue"),
        strict=True,
    ):
        ax.scatter(t, np.linalg.norm(v, axis=1), color=color, s=7, label=label)
        ax.set(ylabel="Speed (m/s)", ylim=(0, 65))
        ax.grid(alpha=0.3)
        ax.legend()
    axes[-1].set_xlabel("Time from first radar frame (s)")
    fig.suptitle("Full-recording velocity estimates")
    fig.savefig(out / "velocity_magnitude.png", dpi=160)
    plt.close(fig)
    bs, cs = np.isfinite(brute).all(axis=1), np.isfinite(informed).all(axis=1)
    both = bs & cs
    summary = {
        "time_window_s": [float(t[0]), float(t[-1])],
        "frame_stride": 1,
        "tested_frames": len(test),
        "brute_accepted": int(bs.sum()),
        "prior_accepted": int(cs.sum()),
        "maximum_prior_age_s": MAX_AGE,
        "current_plus_future_window_s": MAX_LOOKAHEAD,
        "prior_is_last_accepted_baseline_frame": True,
        "brute_speed_p50_p90_m_s": np.quantile(
            np.linalg.norm(brute[bs], axis=1), [0.5, 0.9]
        ).tolist(),
        "prior_speed_p50_p90_m_s": np.quantile(
            np.linalg.norm(informed[cs], axis=1), [0.5, 0.9]
        ).tolist()
        if cs.any()
        else [],
        "prior_distance_median_brute_vs_prior_m_s": [
            float(np.median(prior_distance[both, i])) for i in (0, 1)
        ]
        if both.any()
        else [],
        "current_inlier_median_brute_vs_prior": [
            float(np.median(frame_consensus[both, i])) for i in (0, 1)
        ]
        if both.any()
        else [],
        "both_count": int(both.sum()),
        "limitations": (
            "Last accepted radar is not ground truth, its age and speed uncertainty grow "
            "during dropout. This bounded-age prior is an engineering choice. Future "
            "detections share scene correlations. Modular residual may support multiple "
            "aliases and moving reflections. Prior and confidence are not calibrated probabilities."
        ),
        "source_sha256": {
            str(p): sha256(p)
            for p in [Path(__file__), ref, pooled_path, calibration, imu_path, *files]
        },
        "revision": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        or None,
        "working_tree_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"])),
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
    }
    (out / "report.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
