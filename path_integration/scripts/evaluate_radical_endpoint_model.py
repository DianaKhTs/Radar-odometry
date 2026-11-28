"""Transfer the MSC endpoint recipe to the July RaDICaL Hann pilot clouds."""

import argparse
import json
import platform
import subprocess
import time
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from evaluate_radical_hann_pilots import load_frame, members, plt
from scipy.spatial.transform import Rotation, Slerp

from dsp_project.audit import sha256
from dsp_project.doppler_hypotheses import hypothesis_evidence
from dsp_project.gyro_calibration import integrate_gyro
from dsp_project.offline_velocity import integrate_linear, smooth_velocity, timestamp_weights
from dsp_project.velocity import fit_robust_velocity, fit_velocity
from dsp_project.velocity_bridge import radar_confidence
from dsp_project.velocity_recovery import choose_recovery, recover_velocity, recovery_support

ANGLES = ("bartlett", "capon")
# Nominal optical gyro axes x right, y down, z forward.
IMU_FROM_RADAR = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
TAU_S = 0.3
STOP_TRAIN_S = 5.0


def read_pilot(path, clock, radar):
    with ZipFile(path) as archive:
        observations = {}
        for angle in ANGLES:
            names = members(archive, angle)
            rows = [load_frame(archive, names[i]) for i in sorted(names)]
            np.testing.assert_array_equal([row[0] for row in rows], clock)
            scans = []
            for _, (theta, doppler, ranges, edge) in rows:
                keep = (ranges >= radar["minimum_range_m"]) & ~edge
                theta, ranges = theta[keep], ranges[keep]
                points = ranges[:, None] * np.column_stack([np.cos(theta), np.sin(theta)])
                scans.append((points, doppler[keep]))
            observations[angle] = scans
        return observations


def calibrate_stop(imu, stop):
    origin = stop["timestamp_ns"][0]
    training = {}
    checking = {}
    for axis in ("gyro", "accel"):
        t = (imu[axis + "_ns"] - origin) * 1e-9
        data = imu[axis]
        training[axis] = data[(t >= 0) & (t < STOP_TRAIN_S)]
        checking[axis] = data[(t >= STOP_TRAIN_S) & (t <= stop["time_s"][-1])]
        if min(len(training[axis]), len(checking[axis])) < 100:
            raise ValueError("Insufficient stop IMU support")
    gyro_blocks = [x.mean(axis=0) for x in np.array_split(training["gyro"], int(STOP_TRAIN_S))]
    accel_blocks = [x.mean(axis=0) for x in np.array_split(training["accel"], int(STOP_TRAIN_S))]
    # Use one-second averages to avoid interpreting strong high-frequency
    # vibration as a net turn. A sustained yaw or nonzero Capon speed vetoes calibration.
    capon_speed = np.linalg.norm(stop["hann_capon_all_ransac_velocity"], axis=1)
    train = stop["time_s"] < STOP_TRAIN_S
    supported = stop["hann_capon_all_ransac_valid"][train]
    train_speed = capon_speed[train][supported]
    if (
        supported.mean() < 0.9
        or np.quantile(train_speed, 0.9) > 0.24
        or np.max(np.linalg.norm(gyro_blocks, axis=1)) > 0.015
        or np.any(np.linalg.norm(accel_blocks, axis=1) < 9)
        or np.any(np.linalg.norm(accel_blocks, axis=1) > 11)
    ):
        raise ValueError("Stop did not support low-frequency gyro/gravity initialization")
    bias = training["gyro"].mean(axis=0)
    force = training["accel"].mean(axis=0)
    force_radar = IMU_FROM_RADAR.T @ force
    tilt = Rotation.align_vectors([[0.0, 0.0, 1.0]], [force_radar / np.linalg.norm(force)])[0]
    return (
        bias,
        tilt,
        {
            "fit_interval_s": [0, STOP_TRAIN_S],
            "fit_gyro_samples": len(training["gyro"]),
            "fit_accel_samples": len(training["accel"]),
            "fit_capon_speed_p90_m_s": float(np.quantile(train_speed, 0.9)),
            "gyro_bias_optical_rad_s": bias.tolist(),
            "gyro_block_means_optical_rad_s": np.asarray(gyro_blocks).tolist(),
            "gyro_sample_std_optical_rad_s": training["gyro"].std(axis=0).tolist(),
            "holdout_gyro_mean_optical_rad_s": checking["gyro"].mean(axis=0).tolist(),
            "specific_force_optical_m_s2": force.tolist(),
            "holdout_specific_force_optical_m_s2": checking["accel"].mean(axis=0).tolist(),
            "initial_tilt_deg": float(np.rad2deg(tilt.magnitude())),
            "moving_start_precedes_calibration_s": float((origin - stop["moving_origin"]) * 1e-9),
        },
    )


def attitude(imu, clock, bias, tilt, max_gap):
    t = (clock - clock[0]) * 1e-9
    tg = (imu["gyro_ns"] - clock[0]) * 1e-9
    lo = max(0, np.searchsorted(tg, 0, side="right") - 1)
    hi = min(len(tg), np.searchsorted(tg, t[-1], side="left") + 1)
    gt, gyro = tg[lo:hi], imu["gyro"][lo:hi]
    if gt[0] > 0 or gt[-1] < t[-1] or np.diff(gt).max() > max_gap:
        raise ValueError("Unsupported radar/gyro bracket")
    nominal = Rotation.from_matrix(IMU_FROM_RADAR)
    relative = Slerp(gt, integrate_gyro(gt, gyro, bias))(t)
    return tilt * nominal.inv() * relative[0].inv() * relative * nominal


def fit_scan(points, doppler, cfg):
    if len(points) < cfg["support"]["minimum_points"]:
        return None, "too_few_points"
    try:
        fit_velocity(points, doppler)
    except ValueError:
        return None, "rank_deficient"
    fit, ok, _ = fit_robust_velocity(
        points,
        doppler,
        loss_scale=cfg["cauchy_scale_m_s"],
        max_iterations=cfg["initial_iterations"],
        tolerance=cfg["cauchy_tolerance"],
    )
    if ok:
        return fit, "original"
    candidates = recover_velocity(points, doppler, fit, cfg, mode="cascade")
    chosen = choose_recovery(candidates)
    return (candidates[chosen].fit, chosen) if chosen else (None, "rejected")


def path(t, native, rotation, weights, max_gap, *, smooth):
    good = np.isfinite(native).all(axis=1)
    indices = np.flatnonzero(good)
    position, world = np.full((len(t), 3), np.nan), np.full((len(t), 3), np.nan)
    segment = np.full(len(t), -1, int)
    for number, knots in enumerate(
        np.split(indices, np.flatnonzero(np.diff(t[indices]) > max_gap) + 1)
    ):
        if len(knots) < 2:
            continue
        k = t[knots]
        velocity = rotation[knots].apply(np.c_[native[knots], np.zeros(len(knots))])
        if smooth:
            velocity, _ = smooth_velocity(
                k, velocity, weights[knots], tau_s=TAU_S, order=1, loss="quadratic"
            )
        out = np.arange(knots[0], knots[-1] + 1)
        world[out] = np.column_stack([np.interp(t[out], k, v) for v in velocity.T])
        position[out] = integrate_linear(k, velocity, t[out])
        segment[out] = number
    return position, world, segment


def replay(t, scans, rotations, recovery, bridge, hypotheses, max_gap):
    fitted = [fit_scan(*scan, recovery) for scan in scans]
    labels = np.array([label for _, label in fitted])
    valid = np.array([fit is not None for fit, _ in fitted])
    native = np.full((len(t), 2), np.nan)
    fraction, condition = np.zeros(len(t)), np.full(len(t), 1e12)
    indices = np.flatnonzero(valid)
    for i in indices:
        fit = fitted[i][0]
        native[i] = fit.velocity
        quality = recovery_support(scans[i][0], fit, recovery["support"])
        fraction[i] = quality["fraction"]
        if quality["condition"] is not None:
            condition[i] = quality["condition"]
    nominal = timestamp_weights(t)
    confidence = np.full(len(t), np.nan)
    selected = native.copy()
    changes = np.zeros(len(t), bool)
    targets = np.zeros(len(t), bool)
    rotation = rotations["endpoint"]
    for knots in np.split(indices, np.flatnonzero(np.diff(t[indices]) > max_gap) + 1):
        if len(knots) < 2:
            continue
        k = t[knots]
        c, _ = radar_confidence(
            k,
            fraction[knots],
            condition[knots],
            labels[knots] != "original",
            bridge["quality"],
            t[0],
        )
        confidence[knots] = c
        world = rotation[knots].apply(np.c_[native[knots], np.zeros(len(knots))])
        prior, _ = smooth_velocity(
            k,
            world,
            nominal[knots] * c,
            tau_s=TAU_S,
            order=1,
            loss="huber",
            derivative_scale=((TAU_S + 0.7 * (1 - (c[:-1] + c[1:]) / 2)) / TAU_S) ** 2,
            **bridge["smoothing"],
        )
        seeds = rotation[knots].inv().apply(prior)[:, :2]
        for i, seed in zip(knots, seeds, strict=True):
            if not np.any(abs(k[c < 1] - t[i]) <= hypotheses["neighborhood_pad_s"]):
                continue
            targets[i] = True
            points, doppler = scans[i]
            candidate, ok, _ = fit_robust_velocity(
                points,
                doppler,
                loss_scale=hypotheses["cauchy_scale_m_s"],
                max_iterations=hypotheses["maximum_iterations"],
                tolerance=hypotheses["tolerance"],
                initial_velocity=seed,
            )
            evidence = hypothesis_evidence(points, doppler, candidate.velocity, hypotheses)
            baseline = hypothesis_evidence(points, doppler, native[i], hypotheses)
            if (
                ok
                and evidence["admissible"]
                and np.linalg.norm(candidate.velocity - native[i])
                >= hypotheses["minimum_candidate_separation_m_s"]
                and evidence["balanced_fraction"] > baseline["balanced_fraction"]
            ):
                selected[i] = candidate.velocity
                changes[i] = True
    arrays = {
        "recovery_label": labels,
        "cascade_native": native,
        "selected_native": selected,
        "confidence": confidence,
        "reseed_target": targets,
        "reseed_selected": changes,
    }
    for name, rot in rotations.items():
        p, v, segment = path(t, selected, rot, nominal * confidence, max_gap, smooth=True)
        arrays.update({name + "_position": p, name + "_velocity": v, name + "_segment": segment})
    p, v, segment = path(t, selected, rotation, nominal * confidence, max_gap, smooth=False)
    arrays.update(raw_position=p, raw_velocity=v, raw_segment=segment)
    p, v, segment = path(t, native, rotation, nominal * confidence, max_gap, smooth=True)
    arrays.update(cascade_position=p, cascade_velocity=v, cascade_segment=segment)
    arrays.update(cascade_static_fraction=fraction, cascade_condition=condition)
    counts = Counter(labels.tolist())
    return arrays, {
        "fit_counts": dict(counts),
        "reseed_targets": int(targets.sum()),
        "reseed_selections": int(changes.sum()),
        "median_native_speed_m_s": float(np.median(np.linalg.norm(selected[valid], axis=1))),
    }


def summarize(t, position, segment):
    result = []
    for j in np.unique(segment[segment >= 0]):
        idx = np.flatnonzero(segment == j)
        xy = position[idx, :2] - position[idx[0], :2]
        result.append(
            {
                "start_s": float(t[idx[0]]),
                "end_s": float(t[idx[-1]]),
                "endpoint_xy_m": xy[-1].tolist(),
                "endpoint_displacement_m": float(np.linalg.norm(xy[-1])),
                "distance_m": float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()),
            }
        )
    return result


def replay_pilot(label, control, scans, imu, bias, tilt, configs, output):
    radar, rec, bridge, hyp = configs
    t = control["time_s"]
    ns = control["timestamp_ns"]
    rotations = {
        "endpoint": attitude(imu, ns, bias, tilt, radar["maximum_gyro_gap_s"]),
        "no_bias": attitude(imu, ns, np.zeros(3), tilt, radar["maximum_gyro_gap_s"]),
        "upright": attitude(imu, ns, bias, Rotation.identity(), radar["maximum_gyro_gap_s"]),
    }
    report, arrays = {}, {"time_s": t, "timestamp_ns": ns}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for angle, ax in zip(ANGLES, axes, strict=True):
        values, counts = replay(
            t, scans[angle], rotations, rec, bridge, hyp, radar["maximum_radar_gap_s"]
        )
        prefix = f"hann_{angle}_all_ransac_interpolated_"
        base = control[prefix + "position"]
        assert np.isfinite(base).all()
        values["ransac_control_position"] = base
        arrays.update({f"{angle}_{key}": value for key, value in values.items()})
        stats = {
            key: summarize(t, values[key + "_position"], values[key + "_segment"])
            for key in (*rotations, "raw", "cascade")
        }
        stats["ransac_control"] = summarize(t, base, np.zeros(len(t), int))
        if label == "stopped":
            start = np.searchsorted(t, STOP_TRAIN_S)
            # Replay the held-out samples alone so offline smoothing cannot
            # use radar from the calibration interval.
            held_out, holdout_counts = replay(
                t[start:] - t[start],
                scans[angle][start:],
                {name: rot[start:] for name, rot in rotations.items()},
                rec,
                bridge,
                hyp,
                radar["maximum_radar_gap_s"],
            )
            arrays.update({f"{angle}_holdout_{key}": v for key, v in held_out.items()})
            stats["holdout_counts"] = holdout_counts
            for key in ("endpoint", "cascade", "raw"):
                stats[key + "_holdout"] = summarize(
                    t[start:], held_out[key + "_position"], held_out[key + "_segment"]
                )
            stats["ransac_control_holdout"] = summarize(
                t[start:], base[start:], np.zeros(len(t) - start, int)
            )
        report[angle] = counts | stats
        ax.plot(base[:, 0], base[:, 1], label="Earlier planar RANSAC")
        for key, title in [("raw", "Before final smoother"), ("endpoint", "Endpoint recipe")]:
            p = values[key + "_position"]
            segment = values[key + "_segment"]
            for j in np.unique(segment[segment >= 0]):
                pos = p[segment == j]
                ax.plot(pos[:, 0], pos[:, 1], label=title if j == 0 else None)
        ax.set(title=angle.capitalize(), xlabel="Local x (m)", ylabel="Local y (m)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.legend()
    for key in ("endpoint", "no_bias", "upright", "raw", "cascade", "ransac_control"):
        a, b = (arrays[f"{angle}_{key}_position"][:, :2] for angle in ANGLES)
        if np.isfinite(a).all() and np.isfinite(b).all():
            delta = np.linalg.norm(a - b, axis=1)
            report[key + "_between_exports"] = {
                "rms_m": float(np.sqrt(np.mean(delta**2))),
                "endpoint_m": float(delta[-1]),
            }
    arrays["attitude_xyzw"] = rotations["endpoint"].as_quat()
    np.savez_compressed(output / f"{label}.npz", **arrays)
    fig.savefig(output / f"{label}.png", dpi=150)
    plt.close(fig)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("some_new_dataset"))
    parser.add_argument(
        "--control", type=Path, default=Path("results/20261119-radical-hann-pilots-02")
    )
    parser.add_argument(
        "--imu", type=Path, default=Path("results/20261117-radical-planar-02/imu.npz")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tick = time.perf_counter()
    paths = [
        Path("configs") / name
        for name in (
            "radical_planar_feasibility.json",
            "msc_velocity_recovery.json",
            "msc_velocity_bridge.json",
            "msc_doppler_hypotheses.json",
        )
    ]
    radar, recovery, bridge, hypotheses = [json.loads(p.read_text()) for p in paths]
    # Sparse azimuth-only scans and wider Doppler bins require a rank-2,
    # lower-count analogue. Preserve the MSC fitting and smoothing schedule.
    scale = radar["cauchy_scale_m_s"]
    recovery["cauchy_scale_m_s"] = hypotheses["cauchy_scale_m_s"] = scale
    recovery["support"].update(
        minimum_points=radar["minimum_points"], doppler_std_m_s=scale / np.sqrt(12)
    )
    hypotheses.update(minimum_tile_points=2, support_band_m_s=radar["consensus_threshold_m_s"])
    bridge["quality"]["startup_guard_s"] = 0.0
    sources = [
        *paths,
        args.imu,
        Path(__file__),
        Path(__file__).with_name("evaluate_radical_hann_pilots.py"),
    ]
    sources.extend(
        Path("src/dsp_project") / f"{name}.py"
        for name in (
            "velocity",
            "velocity_recovery",
            "doppler_hypotheses",
            "gyro_calibration",
            "offline_velocity",
            "velocity_bridge",
        )
    )
    with np.load(args.imu) as data:
        imu = {k: data[k] for k in ("gyro_ns", "gyro", "accel_ns", "accel")}
    pilots = {}
    scans = {}
    for label in ("moving", "stopped"):
        control_path = args.control / f"{label}.npz"
        archive_path = args.input / f"pilot_{label}_hann.zip"
        sources.extend((control_path, archive_path))
        with np.load(control_path) as data:
            pilots[label] = dict(data)
        scans[label] = read_pilot(archive_path, pilots[label]["timestamp_ns"], radar)
    pilots["stopped"]["moving_origin"] = pilots["moving"]["timestamp_ns"][0]
    bias, tilt, calibration = calibrate_stop(imu, pilots["stopped"])
    args.output.mkdir(parents=True)
    cfg = radar, recovery, bridge, hypotheses
    report = {
        "role": (
            "Offline transfer using a later stop as prior calibration; nominal optical axes; "
            "radar origin; no trajectory reference."
        ),
        "configuration": dict(
            zip(("radical", "cascade", "confidence_and_seed", "hypotheses"), cfg, strict=True)
        ),
        "processing": {"final_tau_s": TAU_S, "imu_from_radar_nominal": IMU_FROM_RADAR.tolist()},
        "calibration": calibration,
        "pilots": {
            label: replay_pilot(label, control, scans[label], imu, bias, tilt, cfg, args.output)
            for label, control in pilots.items()
        },
        "source_sha256": {str(p): sha256(p) for p in sources},
        "revision": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        or None,
        "working_tree_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"])),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "cpu": platform.machine(),
        },
        "runtime_s": time.perf_counter() - tick,
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (args.output / Path(__file__).name).write_text(Path(__file__).read_text())


if __name__ == "__main__":
    main()
