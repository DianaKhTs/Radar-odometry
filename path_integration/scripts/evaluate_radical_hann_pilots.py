"""Matched planar odometry replay on the original and Hann RaDICaL pilot exports."""

import argparse
import io
import json
import subprocess
import time
from pathlib import Path
from zipfile import ZipFile

import matplotlib
import numpy as np
from scipy.integrate import cumulative_trapezoid

from dsp_project.audit import sha256
from dsp_project.planar_velocity import fit_planar_velocity, integrate_planar_segments

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def members(archive, method):
    return {
        int(Path(n).stem.removeprefix("frame_")): n
        for n in archive.namelist()
        if f"points_{method}/frame_" in n and n.endswith(".npz")
    }


def load_frame(archive, name):
    with np.load(io.BytesIO(archive.read(name)), allow_pickle=False) as z:
        t = int(z["timestamp_ns"])
        az, d, r, edge = (
            z[k] for k in ("azimuth_deg", "radial_velocity_m_s", "range_m", "angle_at_search_edge")
        )
        theta = np.deg2rad(az)
        np.testing.assert_allclose(z["x_m"], r * np.cos(theta), atol=1e-8, rtol=1e-7)
        np.testing.assert_allclose(z["y_m"], r * np.sin(theta), atol=1e-8, rtol=1e-7)
        if not np.isfinite(np.c_[az, d, r]).all() or not np.array_equal(
            d == 0, z["doppler_bin"] == 32
        ):
            raise ValueError(f"Corrupt radar coordinates or Doppler bins in {name}")
        return t, (theta, d, r, edge)


def regress(observations, indices, cfg, support, method):
    velocity = np.full((len(observations), 2), np.nan)
    valid = np.zeros(len(observations), bool)
    inlier_fraction = np.full(len(observations), np.nan)
    for i, ((theta, d, r, edge), frame) in enumerate(zip(observations, indices, strict=True)):
        keep = (r >= cfg["minimum_range_m"]) & ~edge
        if support == "nonzero":
            keep &= d != 0
        if keep.sum() < cfg["minimum_points"]:
            continue
        a, b = theta[keep], d[keep]
        try:
            fit = fit_planar_velocity(
                a,
                b,
                method=method,
                scale=cfg["consensus_threshold_m_s"]
                if method == "ransac"
                else cfg["cauchy_scale_m_s"],
                max_iterations=cfg["maximum_iterations"],
                trials=cfg["ransac_trials"],
                rng=np.random.default_rng(cfg["seed"] + frame),
            )
        except ValueError:
            continue
        inside = abs(fit.residuals) <= cfg["consensus_threshold_m_s"]
        velocity[i] = fit.velocity
        inlier_fraction[i] = inside.mean()
        valid[i] = (
            fit.converged
            and fit.condition <= cfg["maximum_condition"]
            and inside.sum() >= cfg["minimum_points"]
        )
    return velocity, valid, inlier_fraction


def path_summary(t, p, seg):
    ids = np.unique(seg[seg >= 0])
    if not len(ids):
        return {"segments": 0}, np.zeros(len(t), bool)
    mask = seg == max(ids, key=lambda j: np.ptp(t[seg == j]))
    p = p[mask]
    return {
        "segments": len(ids),
        "longest_frames": int(mask.sum()),
        "duration_s": float(np.ptp(t[mask])),
        "endpoint_xy_m": p[-1].tolist(),
        "endpoint_norm_m": float(np.linalg.norm(p[-1])),
        "distance_m": float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()),
    }, mask


def bridge_short_bracket(time, velocity, valid, gyro_supported):
    """Fill at most two rejected scans in a bracket of at most 0.10 s."""
    assumed = velocity.copy()
    filled = np.zeros(len(time), bool)
    valid_indices = np.flatnonzero(valid)
    for left, right in zip(valid_indices[:-1], valid_indices[1:], strict=True):
        if (
            2 <= right - left <= 3
            and time[right] - time[left] <= 0.10
            and gyro_supported[left : right + 1].all()
        ):
            i = slice(left + 1, right)
            alpha = (time[i] - time[left]) / (time[right] - time[left])
            assumed[i] = velocity[left] + alpha[:, None] * (velocity[right] - velocity[left])
            filled[i] = True
    return assumed, filled


def scan_pilot(label, new_file, old_paths, imu, cfg, output, max_frames):
    all_cases = {}
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    t = None
    metadata = {}
    with ZipFile(new_file) as new:
        manifest = json.loads(new.read(f"pilot_{label}_hann/run_manifest.json"))
        rd = json.loads(new.read(f"pilot_{label}_hann/range_doppler/metadata.json"))
        if Path(manifest["bag"]).name != Path(cfg["bag"]).name or rd["velocity_sign"] != 1:
            raise ValueError("Archive does not match the declared source or nominal Doppler sign")
        for axis, angle in enumerate(("bartlett", "capon")):
            new_names = members(new, angle)
            idx = sorted(new_names)
            if len(idx) != manifest["selected_frames"] or idx[0] != manifest["start_frame"]:
                raise ValueError("Archive frame manifest mismatch")
            if max_frames:
                idx = idx[:max_frames]
            with ZipFile(old_paths[angle]) as old:
                names = members(old, angle)
                fresh = [load_frame(new, new_names[i]) for i in idx]
                old_rows = [load_frame(old, names[i]) for i in idx]
            ns = np.array([x[0] for x in fresh], dtype=np.int64)
            np.testing.assert_array_equal(ns, [x[0] for x in old_rows])
            if t is None:
                t = (ns - ns[0]) * 1e-9
                gt = (imu["gyro_ns"] - ns[0]) * 1e-9
                omega = cfg["assumed_yaw_sign"] * imu["gyro"][:, cfg["assumed_vertical_gyro_axis"]]
                gy = cumulative_trapezoid(omega, gt, initial=0)
                support = (t >= gt[0]) & (t <= gt[-1])
                g0 = max(0, int(np.searchsorted(gt, t[0])) - 1)
                g1 = min(len(gt) - 1, int(np.searchsorted(gt, t[-1])))
                if np.diff(gt[g0 : g1 + 1]).max(initial=0) > cfg["maximum_gyro_gap_s"]:
                    raise ValueError("Pilot contains an unsupported gyro gap")
                yaw = np.interp(t, gt, gy)
                yaw -= yaw[0]
                arrays = dict(
                    time_s=t, timestamp_ns=ns, nominal_yaw_rad=yaw, gyro_supported=support
                )
                yaw_deg = float(np.rad2deg(yaw[-1]))
            else:
                np.testing.assert_array_equal(ns, arrays["timestamp_ns"])
            for version, data in [("earlier", old_rows), ("hann", fresh)]:
                obs = [x[1] for x in data]
                counts = np.array([len(x[1]) for x in obs])
                zeros = np.array([int(np.count_nonzero(x[1] == 0)) for x in obs])
                metadata[f"{version}_{angle}"] = {
                    "detections": int(counts.sum()),
                    "zero_doppler": int(zeros.sum()),
                    "zero_fraction": float(zeros.sum() / counts.sum()),
                }
                for selection in ["all", "nonzero"]:
                    for method in ["cauchy", "ransac"]:
                        name = f"{version}_{angle}_{selection}_{method}"
                        v, valid, fraction = regress(obs, idx, cfg, selection, method)
                        valid &= support
                        p, seg = integrate_planar_segments(
                            t, v, yaw, valid, max_gap=cfg["maximum_radar_gap_s"]
                        )
                        speed = np.linalg.norm(v, axis=1)
                        path, longest = path_summary(t, p, seg)
                        all_cases[name] = {
                            "accepted": int(valid.sum()),
                            "speed_p05_p50_p95_m_s": np.percentile(
                                speed[valid], [5, 50, 95]
                            ).tolist()
                            if valid.any()
                            else [],
                            "accepted_above_10_m_s": int(np.count_nonzero(valid & (speed > 10))),
                            "median_forward_lateral_m_s": np.median(v[valid], axis=0).tolist()
                            if valid.any()
                            else [],
                            "median_inlier_fraction": float(np.median(fraction[valid]))
                            if valid.any()
                            else None,
                            "longest_path": path,
                        }
                        if path["segments"]:
                            q0, s0 = integrate_planar_segments(
                                t, v, np.zeros(len(t)), valid, max_gap=cfg["maximum_radar_gap_s"]
                            )
                            q1, s1 = integrate_planar_segments(
                                t, v, -yaw, valid, max_gap=cfg["maximum_radar_gap_s"]
                            )
                            np.testing.assert_array_equal(seg, s0)
                            np.testing.assert_array_equal(seg, s1)
                            all_cases[name]["endpoint_xy_no_gyro_m"] = q0[longest][-1].tolist()
                            all_cases[name]["endpoint_xy_reversed_yaw_m"] = q1[longest][-1].tolist()
                        arrays.update(
                            {
                                f"{name}_velocity": v,
                                f"{name}_valid": valid,
                                f"{name}_segment": seg,
                                f"{name}_position": p,
                            }
                        )
                        if selection == "all" and method == "ransac":
                            axes[axis, 0].plot(
                                t, np.where(valid, speed, np.nan), label=version, lw=0.9
                            )
                            if longest.any():
                                axes[axis, 1].plot(*p[longest].T, label=version, lw=1.0)
                            if version == "hann":
                                interpolated, filled = bridge_short_bracket(t, v, valid, support)
                                qp, qs = integrate_planar_segments(
                                    t,
                                    interpolated,
                                    yaw,
                                    valid | filled,
                                    max_gap=cfg["maximum_radar_gap_s"],
                                )
                                summary, window = path_summary(t, qp, qs)
                                all_cases[name]["short_bracket_probe"] = {
                                    "interpolated_frame_indices": [
                                        idx[i] for i in np.flatnonzero(filled)
                                    ],
                                    "longest_path": summary,
                                }
                                arrays[f"{name}_interpolated"] = filled
                                arrays[f"{name}_interpolated_velocity"] = interpolated
                                arrays[f"{name}_interpolated_position"] = qp
                                if filled.any() and window.any():
                                    axes[axis, 1].plot(
                                        *qp[window].T, linestyle="--", label="Hann + short bracket"
                                    )
            # Compare new and old velocities only where both are admitted.
            for selection in ["all", "nonzero"]:
                for method in ["cauchy", "ransac"]:
                    tail = f"{angle}_{selection}_{method}"
                    paired = arrays[f"earlier_{tail}_valid"] & arrays[f"hann_{tail}_valid"]
                    delta = (
                        arrays[f"hann_{tail}_velocity"][paired]
                        - arrays[f"earlier_{tail}_velocity"][paired]
                    )
                    all_cases[f"hann_{tail}"]["matched_old_valid_frames"] = int(paired.sum())
                    all_cases[f"hann_{tail}"]["matched_old_velocity_rms_delta_m_s"] = (
                        float(np.sqrt(np.mean(np.sum(delta**2, axis=1)))) if paired.any() else None
                    )
            axes[axis, 0].set(
                title=f"{angle.title()} all-return RANSAC",
                xlabel="Pilot time (s)",
                ylabel="Speed (m/s)",
            )
            axes[axis, 1].set(
                title="Longest supported segment",
                xlabel="Forward (m)",
                ylabel="Lateral (m)",
                aspect="equal",
            )
            for ax in axes[axis]:
                if ax.lines:
                    ax.legend()
    fig.suptitle(f"{label.title()} pilot, radar origin, nominal gyro yaw")
    fig.savefig(output / f"{label}.png", dpi=145)
    plt.close(fig)
    np.savez_compressed(output / f"{label}.npz", **arrays)
    return {
        "frame_count": len(ns),
        "duration_s": float(np.ptp(t)),
        "frames": [idx[0], idx[-1]],
        "nominal_heading_change_deg": yaw_deg,
        "gyro_supported_frames": int(support.sum()),
        "detections": metadata,
        "cases": all_cases,
        "velocity_bin_m_s": rd["velocity_bin_spacing_m_s"],
        "doppler_alias_handling": rd["alias_resolution"],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--input", type=Path, default=Path("some_new_dataset"))
    ap.add_argument("--max-frames", type=int)
    args = ap.parse_args()
    started = time.perf_counter()
    cfg_path = Path("configs/radical_planar_feasibility.json")
    cfg = json.loads(cfg_path.read_text())
    imu_path = Path("results/20261117-radical-planar-02/imu.npz")
    old_paths = {
        key: next(Path(cfg["cloud_directory"]).glob(f"points_{key}-*.zip"))
        for key in ("bartlett", "capon")
    }
    files = {key: args.input / f"pilot_{key}_hann.zip" for key in ("moving", "stopped")}
    args.output.mkdir(parents=True, exist_ok=False)
    with np.load(imu_path) as z:
        imu = {k: z[k] for k in ("gyro_ns", "gyro")}
    report = {
        "protocol": cfg,
        "partial": args.max_frames is not None,
        "role": "Radar-origin planar replay with nominal gyro -y, zero bias/lag, no ground truth.",
        "scenes": {
            k: scan_pilot(k, p, old_paths, imu, cfg, args.output, args.max_frames)
            for k, p in files.items()
        },
        "source_sha256": {
            str(p): sha256(p)
            for p in [
                cfg_path,
                Path(__file__),
                imu_path,
                args.input / "README.md",
                *old_paths.values(),
                *files.values(),
            ]
        },
        "revision": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        or None,
        "working_tree_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"])),
        "runtime_s": time.perf_counter() - started,
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (args.output / Path(__file__).name).write_text(Path(__file__).read_text())


if __name__ == "__main__":
    main()
