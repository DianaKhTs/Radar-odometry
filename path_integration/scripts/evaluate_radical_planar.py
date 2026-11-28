"""Bounded RaDICaL feasibility: planar fits, raw IMU, conditional paths and RGB-D audit.

No reference poses, calibration fitting, raw ADC reprocessing or new dependency.
Run with uv run --locked python scripts/evaluate_radical_planar.py --output ... .
"""

import argparse
import hashlib
import io
import json
import platform
import re
import runpy
import shutil
import struct
import subprocess
import time
import zipfile
from pathlib import Path

import matplotlib
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.ndimage import gaussian_filter1d

from dsp_project.planar_velocity import fit_planar_velocity, integrate_planar_segments

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def indexed_payload(stream, row, api):
    """Read one indexed, uncompressed ROS1 message, never an entire camera chunk."""
    stamp, chunk, offset = row
    stream.seek(chunk)
    _, header, _ = api["record"](stream)
    if header["compression"] != b"none":
        raise ValueError("This bounded reader requires uncompressed ROS chunks")
    stream.seek(stream.tell() + offset)
    _, header, size = api["record"](stream)
    if header["op"] != b"\x02" or api["stamp"](header["time"]) != stamp or size > 8 * 1024**2:
        raise ValueError("Invalid indexed payload")
    payload = stream.read(size)
    if len(payload) != size:
        raise ValueError("Truncated payload")
    return payload


def ros_header(payload):
    _, sec, ns, length = struct.unpack_from("<IIII", payload)
    return sec * 10**9 + ns, payload[16 : 16 + length].decode(), 16 + length


def read_imu(bag, output):
    api = runpy.run_path("scripts/audit_radical_local.py")
    info, _, times = api["bag_index"](bag)
    arrays, summary = {}, {}
    with bag.open("rb") as stream:
        for channel, offset in [("gyro", 13), ("accel", 25)]:
            rows = times[f"/camera/{channel}/sample"]
            stamps, values, frames = [], [], set()
            for row in rows:
                payload = indexed_payload(stream, row, api)
                stamp, frame, pos = ros_header(payload)
                val = struct.unpack_from("<37d", payload, pos)
                stamps.append(stamp)
                values.append(val[offset : offset + 3])
                frames.add(frame)
            timestamps = np.asarray(stamps, np.int64)
            values = np.asarray(values)
            if not np.isfinite(values).all() or np.any(np.diff(timestamps) <= 0):
                raise ValueError("Invalid raw IMU channel")
            arrays[f"{channel}_ns"] = timestamps
            arrays[channel] = values
            arrays[f"{channel}_record_ns"] = np.asarray([r[0] for r in rows], np.int64)
            summary[channel] = {
                "count": len(rows),
                "frame_ids": sorted(frames),
                "dt_percentiles_s": np.percentile(
                    np.diff(timestamps) * 1e-9, [0, 50, 95, 100]
                ).tolist(),
                "record_minus_header_percentiles_s": np.percentile(
                    (arrays[f"{channel}_record_ns"] - timestamps) * 1e-9, [0, 50, 95, 100]
                ).tolist(),
                "component_mean": values.mean(axis=0).tolist(),
                "component_std": values.std(axis=0).tolist(),
            }
    np.savez_compressed(output / "imu.npz", **arrays)
    return arrays, summary, times, api, info


def cloud_fits(path, config, output, stride, max_frames=None):
    rows = []
    digest = hashlib.sha256()
    failures = {}
    with zipfile.ZipFile(path) as archive:
        names = sorted(n for n in archive.namelist() if re.search(r"/frame_\d+\.npz$", n))
        selected = list(range(0, len(names), stride))
        if max_frames is not None:
            selected = selected[:max_frames]
        for index in selected:
            with np.load(io.BytesIO(archive.read(names[index])), allow_pickle=False) as a:
                ts = int(a["timestamp_ns"])
                theta = np.deg2rad(a["azimuth_deg"])
                doppler, ranges = a["radial_velocity_m_s"], a["range_m"]
                edge = a["angle_at_search_edge"]
                for key in ["range_bin", "doppler_bin", "radial_velocity_m_s"]:
                    digest.update(a[key].tobytes())
                digest.update(np.int64(ts).tobytes())
                for support_index, support in enumerate(config["supports"]):
                    mask = (ranges >= config["minimum_range_m"]) & ~edge
                    if support == "far":
                        mask &= ranges >= config["far_range_m"]
                    elif support == "nonzero_diagnostic":
                        mask &= doppler != 0
                    elif support in config.get("coherence_supports", {}):
                        threshold = config["coherence_supports"][support]
                        if not 0 <= threshold <= 1:
                            raise ValueError("Coherence threshold must lie in [0,1]")
                        mask &= np.isfinite(a["coherence"]) & (a["coherence"] >= threshold)
                    elif support != "all":
                        raise ValueError(f"Unknown detection support {support}")
                    for method_index, method in enumerate(config["methods"]):
                        row = [ts, index, support_index, method_index, mask.sum()]
                        if mask.sum() < config["minimum_points"]:
                            rows.append(row + [np.nan] * 7 + [0, 0])
                            continue
                        try:
                            fit = fit_planar_velocity(
                                theta[mask],
                                doppler[mask],
                                method=method,
                                scale=config["consensus_threshold_m_s"]
                                if method == "ransac"
                                else config["cauchy_scale_m_s"],
                                max_iterations=config["maximum_iterations"],
                                trials=config["ransac_trials"],
                                rng=np.random.default_rng(config["seed"] + index),
                            )
                            consensus = abs(fit.residuals) <= config["consensus_threshold_m_s"]
                            accepted = (
                                fit.converged and fit.condition <= config["maximum_condition"]
                            )
                            accepted &= consensus.sum() >= config["minimum_points"]
                            rows.append(
                                row
                                + [
                                    *fit.velocity,
                                    fit.condition,
                                    np.sqrt(np.mean(fit.residuals**2)),
                                    np.mean(consensus),
                                    np.mean(doppler[mask] == 0),
                                    np.mean(abs(doppler[mask]) >= 14.4),
                                    int(fit.converged),
                                    int(accepted),
                                ]
                            )
                        except ValueError as error:
                            failures[str(error)] = failures.get(str(error), 0) + 1
                            rows.append(row + [np.nan] * 7 + [0, 0])
            if index % (stride * 200) == 0:
                print(f"{path.name}: {index}/{len(names)}", flush=True)
    data = np.asarray(rows)
    columns = [
        "timestamp_ns",
        "frame",
        "support",
        "method",
        "points",
        "vx",
        "vy",
        "condition",
        "residual_rms",
        "consensus_fraction",
        "zero_fraction",
        "near_wrap_fraction",
        "converged",
        "accepted",
    ]
    # Float timestamps lose nanoseconds; retain original exact int64 separately.
    timestamps = np.asarray([int(row[0]) for row in rows], np.int64)
    np.savez_compressed(output, rows=data, timestamp_ns=timestamps, columns=columns)
    return data, timestamps, {"rd_timestamp_sha256": digest.hexdigest(), "failures": failures}


def fit_summaries(data, config):
    summary = {}
    for si, support in enumerate(config["supports"]):
        for mi, method in enumerate(config["methods"]):
            rows = data[(data[:, 2] == si) & (data[:, 3] == mi)]
            ok = rows[:, -1] == 1
            v = rows[ok, 5:7]
            summary[f"{support}/{method}"] = {
                "frames": len(rows),
                "accepted": int(ok.sum()),
                "nonconverged_or_unfitted": int(np.sum(rows[:, -2] == 0)),
                "speed_percentiles_m_s": np.percentile(
                    np.linalg.norm(v, axis=1), [5, 50, 95]
                ).tolist()
                if len(v)
                else [],
                "speed_over_1m_s_fraction": float(np.mean(np.linalg.norm(v, axis=1) > 1))
                if len(v)
                else None,
                "median_consensus_fraction": float(np.nanmedian(rows[ok, 9])) if ok.any() else None,
                "median_zero_fraction": float(np.nanmedian(rows[ok, 10])) if ok.any() else None,
                "median_residual_rms_m_s": float(np.nanmedian(rows[ok, 8])) if ok.any() else None,
                "median_near_wrap_fraction": float(np.nanmedian(rows[ok, 11]))
                if ok.any()
                else None,
            }
    return summary


def conditional_trajectories(data, stamps, imu, config, output):
    """Assumed upright optical gyro-y; save segment paths and sensitivity, no GT."""
    t0 = min(stamps)
    gt = (imu["gyro_ns"] - t0) * 1e-9
    axis = config["assumed_vertical_gyro_axis"]
    omega = config["assumed_yaw_sign"] * imu["gyro"][:, axis]
    yaw = cumulative_trapezoid(omega, gt, initial=0)
    dt = np.diff(gt)
    bad_prefix = np.r_[0, np.cumsum(dt > config["maximum_gyro_gap_s"])]
    arrays, summary = {}, {}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for si, support in enumerate(config["supports"]):
        key = (data[:, 2] == si) & (data[:, 3] == 1)  # Cauchy exploratory paths.
        rows, ns = data[key], stamps[key]
        t = (ns - t0) * 1e-9
        indices = np.clip(np.searchsorted(gt, t), 1, len(gt) - 1)
        # Stop orientation support permanently at the first gyro gap. No reset guess.
        valid = (rows[:, -1] == 1) & (t >= gt[0]) & (t <= gt[-1])
        valid &= bad_prefix[indices] == 0
        psi = np.interp(t, gt, yaw)
        psi -= psi[0]
        velocity = rows[:, 5:7]
        p, seg = integrate_planar_segments(
            t, velocity, psi, valid, max_gap=config["maximum_radar_gap_s"]
        )
        arrays[f"{support}_time"] = t
        arrays[f"{support}_velocity"] = velocity
        arrays[f"{support}_yaw"] = psi
        arrays[f"{support}_positions"] = p
        arrays[f"{support}_segment"] = seg
        ids, counts = np.unique(seg[seg >= 0], return_counts=True)
        if not len(ids):
            summary[support] = {"segments": 0}
            continue
        longest = ids[np.argmax(counts)]
        common = seg == longest
        axes[si].plot(p[common, 0], p[common, 1], label="nominal -gyro_y")
        axes[si].set(title=f"{support}: longest segment", xlabel="x (m)", ylabel="y (m)")
        axes[si].axis("equal")
        sensitivity = []
        # Same interval for every sign/time/lever variant of this path.
        indices_valid = np.flatnonzero(common)
        a, b = indices_valid[0], indices_valid[-1] + 1
        for sign in [1, -1]:
            for lag in config["timing_offsets_s"]:
                shifted_t = t[a:b] - lag
                if shifted_t[0] < gt[0] or shifted_t[-1] > gt[-1]:
                    continue
                angle = sign * np.interp(shifted_t, gt, yaw)
                angle -= angle[0]
                rate = sign * np.interp(shifted_t, gt, omega)
                for lever in config["lever_arm_sensitivity_m"]:
                    # r_I_R=(lever,0): v_I = v_R - omega cross r_I_R.
                    v = velocity[a:b].copy()
                    v[:, 1] -= rate * lever
                    pos, _ = integrate_planar_segments(
                        t[a:b],
                        v,
                        angle,
                        np.ones(b - a, bool),
                        max_gap=config["maximum_radar_gap_s"],
                    )
                    sensitivity.append(
                        {
                            "yaw_sign_multiplier": sign,
                            "lag_s": lag,
                            "assumed_forward_lever_m": lever,
                            "endpoint_xy_m": pos[-1].tolist(),
                        }
                    )
        summary[support] = {
            "segments": len(ids),
            "longest_frames": int(common.sum()),
            "longest_interval_s": [float(t[a]), float(t[b - 1])],
            "longest_duration_s": float(t[b - 1] - t[a]),
            "nominal_endpoint_xy_m": p[b - 1].tolist(),
            "longest_path_length_m": float(np.sum(np.linalg.norm(np.diff(p[a:b], axis=0), axis=1))),
            "sensitivity": sensitivity,
        }
    fig.suptitle("Conditional radar-origin paths: calibration unverified, no ground truth")
    fig.tight_layout()
    fig.savefig(output.with_suffix(".png"), dpi=150)
    plt.close(fig)
    np.savez_compressed(output.with_suffix(".npz"), **arrays)
    return summary


def image_audit(bag, times, api, count, output):
    rgb_rows = times["/camera/color/image_raw"]
    depth_rows = times["/camera/aligned_depth_to_color/image_raw"]

    def nearest(rows, stamp):
        ts = np.asarray([row[0] for row in rows], np.int64)
        return rows[np.argmin(abs(ts - stamp))]

    def image(stream, row):
        payload = indexed_payload(stream, row, api)
        stamp, frame, pos = ros_header(payload)
        h, w, n = struct.unpack_from("<III", payload, pos)
        pos += 12
        encoding = payload[pos : pos + n].decode()
        pos += n
        endian, step, size = struct.unpack_from("<BII", payload, pos)
        pos += 9
        if size != h * step or pos + size != len(payload):
            raise ValueError("Invalid image dimensions")
        dtype = ">u2" if endian else "<u2"
        if encoding in {"rgb8", "bgr8"}:
            a = np.frombuffer(payload[pos:], np.uint8).reshape(h, step)[:, : w * 3].reshape(h, w, 3)
            if encoding == "bgr8":
                a = a[:, :, ::-1]
        elif encoding == "16UC1":
            a = np.frombuffer(payload[pos:], dtype).reshape(h, step // 2)[:, :w]
        else:
            raise ValueError(f"Unsupported image encoding {encoding}")
        return a, {
            "header_ns": stamp,
            "frame": frame,
            "encoding": encoding,
            "width": w,
            "height": h,
        }

    result = []
    with bag.open("rb") as stream:
        for index in np.linspace(0, len(rgb_rows) - 40, count, dtype=int):
            row = rgb_rows[index]
            second = nearest(rgb_rows, row[0] + 10**9)
            first, meta = image(stream, row)
            later, _ = image(stream, second)
            depth, dmeta = image(stream, nearest(depth_rows, row[0]))
            # An image-change diagnostic, not optical flow or metric visual odometry.
            roi = np.s_[80:560:4, 80:1200:4]
            delta = abs(first[roi].astype(float) - later[roi].astype(float))
            valid_depth = depth > 0
            result.append(
                {
                    "record_ns": row[0],
                    "pair_dt_s": (second[0] - row[0]) * 1e-9,
                    "rgb": meta,
                    "depth": dmeta,
                    "mean_absolute_rgb_change_0_255": float(delta.mean()),
                    "depth_nonzero_fraction": float(valid_depth.mean()),
                    "depth_max_uint16_fraction": float(np.mean(depth == 65535)),
                    "depth_raw_p50_p95": np.percentile(depth[valid_depth], [50, 95]).tolist()
                    if valid_depth.any()
                    else [],
                }
            )
            if len(result) in [1, count // 2, count]:
                plt.imsave(
                    output / f"rgb_pair_{len(result):02d}.jpg",
                    np.concatenate([first[::2, ::2], later[::2, ::2]], axis=1),
                )
    return result


def consistency_diagnostic(data, stamps, imu, config):
    """Hypothesis check only: nominal optical axes, no unique sync/calibration fit.

    a_body=dot(v_body)+omega cross v_body. Compare de-meaned forward/lateral
    accelerometer channels. Gravity, bias, mounting and Doppler aliases confound it.
    Lag/sign selection uses first half only; report second-half discrepancy.
    """
    t0 = stamps.min()
    at = (imu["accel_ns"] - t0) * 1e-9
    gt = (imu["gyro_ns"] - t0) * 1e-9
    result = {}
    for si, support in enumerate(config["supports"]):
        key = (data[:, 2] == si) & (data[:, 3] == 1)
        rows = data[key]
        t = (stamps[key] - t0) * 1e-9
        step = float(np.median(np.diff(t)))
        v = rows[:, 5:7]
        good = (rows[:, -1] == 1) & np.isfinite(v).all(axis=1)
        # Smoothing may use only fully valid +/-1.5s neighborhoods, never bridge gaps.
        radius = int(np.ceil(1.5 / step)) + 1  # Include derivative neighbors.
        complete = np.convolve(good.astype(int), np.ones(2 * radius + 1, int), mode="same")
        complete = complete == 2 * radius + 1
        invalid_step = np.r_[False, np.diff(t) > config["maximum_radar_gap_s"]]
        complete &= np.convolve(invalid_step.astype(int), np.ones(2 * radius + 1), mode="same") == 0
        complete &= (t >= max(at[0], gt[0]) + 0.3) & (t <= min(at[-1], gt[-1]) - 0.3)
        if complete.sum() < 30:
            result[support] = {"status": "insufficient complete windows"}
            continue
        smooth = gaussian_filter1d(np.nan_to_num(v), 0.5 / step, axis=0, truncate=3)
        derivative = np.gradient(smooth, t, axis=0)
        midpoint = (t[0] + t[-1]) / 2
        # Keep the complete smoothing stencil on its own temporal split.
        split_guard = 1.5 + step + max(abs(x) for x in config["timing_offsets_s"])
        train = complete & (t < midpoint - split_guard)
        test = complete & (t > midpoint + split_guard)
        if min(train.sum(), test.sum()) < 10:
            result[support] = {"status": "insufficient contiguous split coverage"}
            continue
        hypotheses = []
        for lag in config["timing_offsets_s"]:
            # A common IMU clock offset shifts BOTH acceleration and gyro.
            accel = np.column_stack(
                [
                    np.interp(t - lag, at, imu["accel"][:, 2]),
                    -np.interp(t - lag, at, imu["accel"][:, 0]),
                ]
            )
            accel = gaussian_filter1d(accel, 0.5 / step, axis=0, truncate=3)
            for ds in [-1, 1]:
                for mirror in [-1, 1]:
                    vv = smooth * [ds, ds * mirror]
                    dv = derivative * [ds, ds * mirror]
                    omega = -np.interp(t - lag, gt, imu["gyro"][:, 1])
                    predicted = dv + omega[:, None] * np.column_stack([-vv[:, 1], vv[:, 0]])
                    bias = np.median((accel - predicted)[train], axis=0)
                    residual = accel - predicted - bias
                    hypotheses.append(
                        {
                            "lag_s": lag,
                            "doppler_sign_multiplier": ds,
                            "lateral_mirror": mirror,
                            "training_offset_m_s2": bias.tolist(),
                            "train_rms_m_s2": float(np.sqrt(np.mean(residual[train] ** 2))),
                            "test_rms_m_s2": float(np.sqrt(np.mean(residual[test] ** 2))),
                        }
                    )
        best = min(hypotheses, key=lambda h: h["train_rms_m_s2"])
        accel = np.column_stack(
            [np.interp(t, at, imu["accel"][:, 2]), -np.interp(t, at, imu["accel"][:, 0])]
        )
        accel = gaussian_filter1d(accel, 0.5 / step, axis=0, truncate=3)
        centered = accel - np.median(accel[train], axis=0)
        result[support] = {
            "status": "diagnostic_only",
            "train_count": int(train.sum()),
            "test_count": int(test.sum()),
            "best_training_hypothesis": best,
            "zero_dynamic_accel_test_rms_m_s2": float(np.sqrt(np.mean(centered[test] ** 2))),
            "hypotheses": hypotheses,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/radical_planar_feasibility.json")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-frames", type=int, help="Bounded smoke-test frame count per cloud")
    parser.add_argument(
        "--stride", type=int, help="Override for a small smoke run; saved explicitly"
    )
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Refusing to overwrite experiment")
    config = json.loads(args.config.read_text())
    stride = args.stride or config["frame_stride"]
    if stride < 1:
        raise ValueError("Positive frame stride required")
    args.output.mkdir(parents=True)
    started = time.perf_counter()
    shutil.copyfile(args.config, args.output / "config.json")
    shutil.copyfile(Path(__file__), args.output / "runner.py")
    shutil.copyfile(
        Path("src/dsp_project/planar_velocity.py"), args.output / "planar_velocity_source.py"
    )
    imu, imu_summary, times, api, bag_info = read_imu(Path(config["bag"]), args.output)
    report = {
        "config": config,
        "actual_stride": stride,
        "actual_max_frames": args.max_frames,
        "hardware": platform.platform(),
        "free_disk_bytes": shutil.disk_usage(args.output).free,
        "imu": imu_summary,
        "bag_edge_sha256": bag_info["edge_sha256"],
        "models": {},
        "code_state": subprocess.run(
            ["git", "status", "--short"], capture_output=True, text=True
        ).stdout,
        "scope": "exploratory, uncalibrated planar paths, no ground truth or accuracy metrics",
    }
    paired = {}
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    for path in sorted(Path(config["cloud_directory"]).glob("*.zip")):
        label = "bartlett" if "bartlett" in path.name else "capon"
        data, stamps, source = cloud_fits(
            path, config, args.output / f"{label}_fits.npz", stride, args.max_frames
        )
        paired[label] = (data, stamps)
        report["models"][label] = {
            "source": str(path),
            **source,
            "fits": fit_summaries(data, config),
            "conditional_paths": conditional_trajectories(
                data, stamps, imu, config, args.output / f"{label}_paths"
            ),
            "imu_consistency": consistency_diagnostic(data, stamps, imu, config),
        }
        for si, support in enumerate(config["supports"]):
            rows = data[(data[:, 2] == si) & (data[:, 3] == 1)]
            t = (stamps[(data[:, 2] == si) & (data[:, 3] == 1)] - stamps.min()) * 1e-9
            speed = np.linalg.norm(rows[:, 5:7], axis=1)
            speed[rows[:, -1] != 1] = np.nan
            axes[si].plot(t, speed, label=label, linewidth=0.8)
            axes[si].set(ylabel="speed (m/s)", title=support)
            axes[si].legend()
    if set(paired) != {"bartlett", "capon"}:
        raise ValueError("Expected exactly Bartlett/Capon archives")
    b, bt = paired["bartlett"]
    c, ct = paired["capon"]
    if not np.array_equal(bt, ct) or not np.array_equal(b[:, :4], c[:, :4]):
        raise ValueError("Unmatched frame/support inputs")
    hashes = [v["rd_timestamp_sha256"] for v in report["models"].values()]
    if hashes[0] != hashes[1]:
        raise ValueError("Bartlett/Capon RD source differs")
    report["matched_rd_and_timestamps"] = True
    report["paired_velocity_difference"] = {}
    for si, support in enumerate(config["supports"]):
        mask = (b[:, 2] == si) & (b[:, 3] == 1) & (b[:, -1] == 1) & (c[:, -1] == 1)
        delta = b[mask, 5:7] - c[mask, 5:7]
        report["paired_velocity_difference"][support] = {
            "matched_accepted_frames": int(mask.sum()),
            "rms_vector_difference_m_s": float(np.sqrt(np.mean(np.sum(delta**2, axis=1))))
            if len(delta)
            else None,
        }
    axes[-1].set_xlabel("Time from first radar frame (s)")
    fig.suptitle("Cauchy planar fits: internal consistency, not velocity accuracy")
    fig.tight_layout()
    fig.savefig(args.output / "velocity_comparison.png", dpi=150)
    plt.close(fig)
    report["rgb_depth_audit"] = image_audit(
        Path(config["bag"]), times, api, config["visual_pair_count"], args.output
    )
    report["runtime_s"] = time.perf_counter() - started
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"runtime_s": report["runtime_s"], "output": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()
