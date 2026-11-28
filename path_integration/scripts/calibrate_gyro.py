"""Pilot-only gyro/frame calibration, followed by frozen cross-recording diagnostics."""

import argparse
import csv
import json
import time
import tomllib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from dsp_project.audit import sha256
from dsp_project.cli import environment_report
from dsp_project.evaluation import evaluate_trajectory
from dsp_project.gyro_calibration import (
    fit_frame_rotation,
    increment_score,
    integrate_gyro,
    relative_vectors,
    supported_intervals,
)
from dsp_project.reference import Reference
from dsp_project.snail import load_imu, load_transforms
from dsp_project.trajectory import reconstruct

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def load_recording(run: Path, sensor: str, config: dict) -> dict:
    saved = json.loads((run / "report.json").read_text())
    sequence = Path(saved["environment"]["storage"]["path"])
    sources = [Path(p) for p in saved["input_sha256"]]
    reference_path = next(p for p in sources if p.name == "ref_tls_T_xt32.csv")
    velocity_path = next(p for p in sources if p.name == "velocity.csv")
    ref = Reference.load(reference_path)
    tf = load_transforms(sequence / "tf_static.launch")
    sensor_key = "base_link_T_mti3dk" if sensor == "mti3dk" else "base_link_T_zed2i_imu_link"
    ls = np.linalg.solve(tf["base_link_T_PandarXT-32"], tf[sensor_key])
    ti, accel, gyro = load_imu(sequence / sensor / "imu.txt")
    init_end = saved["initialization"]["end_unix_s"]
    init_window = saved["initialization"]["window_s"]
    warm = (ti > init_end - init_window) & (ti <= init_end)
    bias = gyro[warm].mean(axis=0)
    with np.load(run / "radar_gyro.npz") as baseline:
        eval_time = baseline["time"].copy()
        baseline_position = baseline["position"].copy()
        initial = Rotation.from_quat(baseline["quaternion_xyzw"][0])
        baseline_rotation = Rotation.from_quat(baseline["quaternion_xyzw"])
    starts = np.arange(
        eval_time[0] + 1, eval_time[-1] - config["interval_s"], config["interval_stride_s"]
    )
    ends = starts + config["interval_s"]
    lag_margin = max(abs(config["lag_min_s"]), abs(config["lag_max_s"]))
    support = supported_intervals(ti, starts, ends, lag_margin, config["max_imu_gap_s"])
    support &= supported_intervals(ref.time, starts, ends, 0, config["max_reference_gap_s"])
    starts, ends = starts[support], ends[support]
    q = integrate_gyro(ti, gyro, bias)
    reference = relative_vectors(ref.time, ref.rotation, starts, ends)
    return dict(
        run=run,
        saved=saved,
        sequence=sequence,
        sensor=sensor,
        sensor_key=sensor_key,
        ref=ref,
        tf=tf,
        ls=ls,
        time=ti,
        gyro=gyro,
        accel=accel,
        bias=bias,
        rotation=q,
        interpolator=Slerp(ti - ti[0], q),
        starts=starts,
        ends=ends,
        reference=reference,
        eval_time=eval_time,
        baseline_position=baseline_position,
        initial=initial,
        baseline_rotation=baseline_rotation,
        velocity_path=velocity_path,
        reference_path=reference_path,
        support_total=len(support),
        support_rejected=int((~support).sum()),
    )


def quiet_gravity_check(record: dict, config: dict) -> dict:
    """Evaluation-only relative-gravity comparison on input-defined quiet windows.

    Radar velocity slope + |omega|*|v| bounds a simple body acceleration proxy.
    A 0.15 m/s² guard still permits ~0.9 degree gravity-direction error; it is not
    an identified noise covariance. No accelerometer correction is deployed.
    """
    if record["sensor"] != "mti3dk":
        return {"status": "primary_sensor_only"}
    t, ref = record["eval_time"], record["ref"]
    ti, accel, gyro = record["time"], record["accel"], record["gyro"]
    tf = record["tf"]
    ir = np.linalg.solve(tf["base_link_T_mti3dk"], tf["base_link_T_ars548"])
    with record["velocity_path"].open() as stream:
        rows = [row for row in csv.DictReader(stream) if row["method"] == "cauchy"]
    rt = np.array([float(row["time"]) for row in rows])
    rv = np.array([[float(row["v" + a]) for a in "xyz"] for row in rows])
    omega_radar = np.column_stack([np.interp(rt, ti, c) for c in gyro.T]) - record["bias"]
    body_velocity = rv @ ir[:3, :3].T - np.cross(omega_radar, ir[:3, 3])
    ref_interp = Slerp(ref.time - ref.time[0], ref.rotation)
    gr0 = ref_interp(t[0] - ref.time[0]) * Rotation.from_matrix(record["ls"][:3, :3])
    gravity_world = gr0.apply(record["initial"].inv().apply([0, 0, 1.0]))
    baseline_interp = Slerp(t - t[0], record["baseline_rotation"])
    align = gr0 * record["initial"].inv()
    records = []
    for end in np.arange(t[0] + config["quiet_window_s"], t[-1], config["quiet_stride_s"]):
        start = end - config["quiet_window_s"]
        im = (ti > start) & (ti <= end)
        rm = (rt > start) & (rt <= end)
        if im.sum() < 20 or rm.sum() < 10 or np.ptp(rt[rm]) < 0.8 * config["quiet_window_s"]:
            continue
        omega = gyro[im].mean(axis=0) - record["bias"]
        design = np.column_stack([np.ones(rm.sum()), rt[rm] - rt[rm].mean()])
        coefficient = np.linalg.lstsq(design, body_velocity[rm], rcond=None)[0]
        acceleration_proxy = np.linalg.norm(coefficient[1]) + np.linalg.norm(
            omega
        ) * np.linalg.norm(coefficient[0])
        bins = np.floor((ti[im] - start) / 0.2).astype(int)
        blocks = np.array(
            [accel[im][bins == b].mean(axis=0) for b in np.unique(bins) if (bins == b).sum() >= 5]
        )
        if len(blocks) < 3:
            continue
        force = accel[im].mean(axis=0)
        if (
            acceleration_proxy > config["quiet_max_acceleration_m_s2"]
            or np.linalg.norm(omega) > config["quiet_max_angular_rate_rad_s"]
            or np.linalg.norm(blocks.std(axis=0)) > config["quiet_accel_block_std_m_s2"]
            or abs(np.linalg.norm(force) - 9.80665) > config["quiet_accel_magnitude_tolerance_m_s2"]
        ):
            continue
        mid = (start + end) / 2
        gr = ref_interp(mid - ref.time[0]) * Rotation.from_matrix(record["ls"][:3, :3])
        reference_direction = gr.inv().apply(gravity_world)
        gyro_direction = (align * baseline_interp(mid - t[0])).inv().apply(gravity_world)
        accel_direction = force / np.linalg.norm(force)

        def angle(direction: np.ndarray, target: np.ndarray = reference_direction) -> float:
            return float(np.rad2deg(np.arccos(np.clip(direction @ target, -1, 1))))

        records.append(
            {
                "elapsed_mid_s": mid - t[0],
                "acceleration_proxy_m_s2": float(acceleration_proxy),
                "radar_speed_m_s": float(np.linalg.norm(coefficient[0])),
                "accel_gravity_error_deg": angle(accel_direction),
                "gyro_gravity_error_deg": angle(gyro_direction),
            }
        )
    return {
        "status": "diagnostic_only",
        "windows": records,
        "note": (
            "Gravity gauge set from original static initialization; raw acceleration "
            "used without new bias fit. Reference used only to score windows."
        ),
    }


def predicted_vectors(record: dict, lag: float) -> np.ndarray:
    interpolate = record["interpolator"]
    a = interpolate(record["starts"] - lag - record["time"][0])
    b = interpolate(record["ends"] - lag - record["time"][0])
    increment = (a.inv() * b).as_rotvec()
    return Rotation.from_matrix(record["ls"][:3, :3]).apply(increment)


def alignment_profile(record: dict, correction: Rotation, config: dict) -> dict:
    """Per-record alignment diagnosis only; minima are never deployed as new parameters."""
    lags = np.arange(
        config["lag_min_s"], config["lag_max_s"] + config["lag_step_s"] / 2, config["lag_step_s"]
    )
    profile = []
    for lag in lags:
        predicted = predicted_vectors(record, float(lag))
        target = record["reference"]
        profile.append(
            {
                "lag_s": float(lag),
                "nominal_cost": robust_cost(target, predicted, config["robust_scale_deg"]),
                "frozen_frame_cost": robust_cost(
                    target, correction.apply(predicted), config["robust_scale_deg"]
                ),
            }
        )
    summary = {}
    for key in ["nominal_cost", "frozen_frame_cost"]:
        best = min(profile, key=lambda p: p[key])
        near = [p["lag_s"] for p in profile if p[key] <= best[key] * 1.01]
        summary[key] = {
            "best_lag_s": best["lag_s"],
            "near_best_1percent_range_s": [min(near), max(near)],
            "note": "Grid sensitivity range, not a statistical confidence interval",
        }
    return {"summary": summary, "profile": profile}


def intergyro_timing(primary: dict, secondary: dict, config: dict) -> dict:
    """Raw-gyro magnitude alignment independent of reference angular increments."""
    common = np.intersect1d(primary["starts"], secondary["starts"])
    pmask = np.isin(primary["starts"], common)
    smask = np.isin(secondary["starts"], common)
    target = np.linalg.norm(predicted_vectors(primary, 0)[pmask], axis=1)
    lags = np.arange(
        config["lag_min_s"], config["lag_max_s"] + config["lag_step_s"] / 2, config["lag_step_s"]
    )
    profile = []
    for lag in lags:
        predicted = np.linalg.norm(predicted_vectors(secondary, float(lag))[smask], axis=1)
        profile.append(
            {
                "zed_to_mti_timestamp_correction_s": float(lag),
                "magnitude_rmse_deg": float(
                    np.rad2deg(np.sqrt(np.mean((predicted - target) ** 2)))
                ),
            }
        )
    best = min(profile, key=lambda p: p["magnitude_rmse_deg"])
    return {
        "common_intervals": len(common),
        "best": best,
        "profile": profile,
        "policy": (
            "Alignment diagnostic using raw gyro increments only; no new deployed clock correction"
        ),
    }


def robust_cost(reference: np.ndarray, predicted: np.ndarray, scale_deg: float) -> float:
    scale = np.deg2rad(scale_deg)
    return float(scale**2 * np.sum(np.sqrt(1 + ((predicted - reference) / scale) ** 2) - 1))


def fit_models(record: dict, config: dict) -> tuple[dict, dict]:
    split = record["eval_time"][0] + config["fit_fraction"] * np.ptp(record["eval_time"])
    excited = np.linalg.norm(record["reference"], axis=1) >= np.deg2rad(config["min_rotation_deg"])
    train = (record["ends"] <= split) & excited
    if train.sum() < 5:
        raise ValueError("Insufficient excited pilot training intervals")
    target = record["reference"][train]
    lag_grid = np.arange(
        config["lag_min_s"], config["lag_max_s"] + config["lag_step_s"] / 2, config["lag_step_s"]
    )
    lag_grid[np.argmin(abs(lag_grid))] = 0
    profile = []
    rotations = []
    for lag in lag_grid:
        predicted = predicted_vectors(record, float(lag))[train]
        correction, info = fit_frame_rotation(
            target,
            predicted,
            information_ratio=config["rotation_information_ratio"],
            max_angle_deg=config["max_rotation_correction_deg"],
            robust_scale_deg=config["robust_scale_deg"],
        )
        profile.append(
            {
                "lag_s": float(lag),
                "nominal_cost": robust_cost(target, predicted, config["robust_scale_deg"]),
                "frame_cost": info["robust_cost"],
                "fit": info,
            }
        )
        rotations.append(correction)
    zero = int(np.argmin(abs(lag_grid)))
    timing = min(range(len(profile)), key=lambda k: profile[k]["nominal_cost"])
    joint = min(range(len(profile)), key=lambda k: profile[k]["frame_cost"])
    models = {
        "nominal": {"lag_s": 0.0, "rotation": Rotation.identity()},
        "timing_only": {"lag_s": float(lag_grid[timing]), "rotation": Rotation.identity()},
        "frame_only": {"lag_s": 0.0, "rotation": rotations[zero]},
        "frame_and_timing": {"lag_s": float(lag_grid[joint]), "rotation": rotations[joint]},
    }
    for key, index in [("frame_only", zero), ("frame_and_timing", joint)]:
        if profile[index]["fit"]["limit_reached"] or not profile[index]["fit"]["success"]:
            raise ValueError("Frame correction fit failed or reached prior bound: " + key)
    return models, {
        "training_interval_count": int(train.sum()),
        "split_unix_s": float(split),
        "profile": profile,
        "training_mask": train.tolist(),
    }


def trajectory_case(record: dict, model: dict, config: dict) -> tuple[dict, dict | None]:
    """Apply frozen extrinsic/clock parameters consistently; evaluate at lidar origin.

    Raw sensor gyro is never rotated alone while keeping contradictory extrinsics.
    Calibration changes C_LS, its inverse radar lever arm and the output-to-lidar
    pose conversion together. Original translations remain fixed.
    """
    t = record["eval_time"]
    ti = record["time"]
    query = t - model["lag_s"]
    support = supported_intervals(ti, query[:-1], query[1:], 0, config["max_imu_gap_s"])
    if not support.all():
        return {
            "status": "unsupported_gyro_gap_or_boundary",
            "unsupported_intervals": int((~support).sum()),
        }, None
    tf, ref = record["tf"], record["ref"]
    ls = record["ls"].copy()
    ls[:3, :3] = model["rotation"].as_matrix() @ ls[:3, :3]
    bs = tf["base_link_T_PandarXT-32"] @ ls
    sr = np.linalg.solve(bs, tf["base_link_T_ars548"])
    # Position is always at the original MTi origin even for the ZED gyro control.
    if record["sensor"] == "zed2i":
        return {
            "status": "increment_diagnostic_only",
            "note": "ZED fits not deployed in trajectory study",
        }, None
    with record["velocity_path"].open() as stream:
        rows = [row for row in csv.DictReader(stream) if row["method"] == "cauchy"]
    rt = np.array([float(row["time"]) for row in rows])
    rv = np.array([[float(row["v" + a]) for a in "xyz"] for row in rows])
    gyro = np.column_stack([np.interp(query, ti, c) for c in record["gyro"].T])
    p, rotation, _ = reconstruct(
        t,
        np.zeros_like(gyro),
        gyro,
        record["initial"],
        record["bias"],
        np.zeros(3),
        radar_time=rt,
        radar_velocity=rv,
        imu_from_radar=sr,
        gyro_bias_history=model.get("bias_history"),
    )
    sensor_from_lidar = np.linalg.solve(ls, np.eye(4))
    lidar_rotation = rotation * Rotation.from_matrix(sensor_from_lidar[:3, :3])
    lidar_position = p + rotation.apply(sensor_from_lidar[:3, 3])
    gr = Slerp(ref.time - ref.time[0], ref.rotation)(t - ref.time[0])
    gt = np.column_stack([np.interp(t, ref.time, c) for c in ref.position.T])
    metrics, aligned = evaluate_trajectory(t, lidar_position, lidar_rotation, gt, gr)
    a = gr[0] * lidar_rotation[0].inv() * lidar_rotation
    up = np.tile([0, 0, 1.0], (len(t), 1))
    tilt = np.rad2deg(
        np.arccos(np.clip(np.einsum("ni,ni->n", a.inv().apply(up), gr.inv().apply(up)), -1, 1))
    )
    metrics["tilt_error_p50_p95_max_final_deg"] = np.r_[
        np.percentile(tilt, [50, 95, 100]), tilt[-1]
    ].tolist()
    return {
        "status": "ok",
        "metrics_lidar_origin": metrics,
        "control_imu_position_max_difference_m": float(
            np.max(abs(p - record["baseline_position"]))
        ),
    }, dict(
        time=t,
        position=lidar_position,
        quaternion_xyzw=lidar_rotation.as_quat(),
        reference_position=gt,
        initial_pose_error=aligned - gt,
        tilt_error_deg=tilt,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs=3, help="Pilot, January, post-test rain/night")
    parser.add_argument("--config", type=Path, default=Path("configs/gyro_calibration.toml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    paths = list(Path("src/dsp_project").glob("*.py")) + [
        Path(__file__),
        args.config,
        Path("uv.lock"),
        Path("pyproject.toml"),
    ]
    with ZipFile(args.output / "source_snapshot.zip", "x", compression=ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, str(path.resolve().relative_to(Path.cwd().resolve())))
    report = {
        "config": config,
        "source_sha256": {str(p): sha256(p) for p in paths},
        "environment": environment_report(Path(".")),
        "sensors": {},
        "policy": (
            "Reference-assisted offline calibration fits pilot first half only; frozen transfer. "
            "Common lidar-origin metrics for all variants; original runs unchanged."
        ),
    }
    loaded = {}
    for sensor in ["mti3dk", "zed2i"]:
        recordings = [load_recording(run, sensor, config) for run in args.runs]
        loaded[sensor] = recordings
        models, fit_info = fit_models(recordings[config["fit_recording"]], config)
        sensor_report = {
            "fit": fit_info,
            "models": {
                name: {
                    "lag_s": model["lag_s"],
                    "rotation_rotvec_lidar_deg": np.rad2deg(model["rotation"].as_rotvec()).tolist(),
                }
                for name, model in models.items()
            },
            "recordings": [],
        }
        # Freeze fitted parameters before computing any transfer scores.
        (args.output / f"{sensor}_frozen_models.json").write_text(
            json.dumps(sensor_report, indent=2) + "\n"
        )
        for index, record in enumerate(recordings):
            split = fit_info["split_unix_s"]
            masks = (
                {"first_half": record["ends"] <= split, "second_half": record["starts"] >= split}
                if index == config["fit_recording"]
                else {"whole_transfer": np.ones(len(record["starts"]), bool)}
            )
            info = {
                "sequence": str(record["sequence"]),
                "sensor": sensor,
                "models": {},
                "support_rejected": record["support_rejected"],
                "support_total": record["support_total"],
                "input_sha256": {
                    str(p): sha256(p)
                    for p in [
                        record["run"] / "report.json",
                        record["run"] / "radar_gyro.npz",
                        record["sequence"] / sensor / "imu.txt",
                        record["sequence"] / "tf_static.launch",
                        record["reference_path"],
                        record["velocity_path"],
                    ]
                },
            }
            for name, model in models.items():
                predicted = model["rotation"].apply(predicted_vectors(record, model["lag_s"]))
                scores = {
                    label: increment_score(record["reference"][use], predicted[use])
                    for label, use in masks.items()
                }
                trajectory, arrays = trajectory_case(record, model, config)
                info["models"][name] = {"increment_scores": scores, "trajectory": trajectory}
                if arrays is not None:
                    np.savez_compressed(
                        args.output / f"{record['sequence'].parent.name}_{sensor}_{name}.npz",
                        **arrays,
                    )
                if (
                    name == "nominal"
                    and arrays is not None
                    and trajectory["control_imu_position_max_difference_m"] > 1e-9
                ):
                    raise ValueError("Nominal trajectory does not reproduce saved control")
            # Motion-dependent residual means, evaluated without fitting a new bias.
            predicted = models["frame_and_timing"]["rotation"].apply(
                predicted_vectors(record, models["frame_and_timing"]["lag_s"])
            )
            residual = (predicted - record["reference"]) / config["interval_s"]
            block = np.floor(
                (record["starts"] - record["eval_time"][0]) / config["tilt_stability_window_s"]
            ).astype(int)
            info["residual_blocks"] = [
                {
                    "elapsed_start_s": int(b) * config["tilt_stability_window_s"],
                    "mean_rad_s": residual[block == b].mean(axis=0).tolist(),
                    "count": int((block == b).sum()),
                }
                for b in np.unique(block)
            ]
            info["initial_raw_bias_rad_s"] = record["bias"].tolist()
            info["alignment_diagnostic"] = alignment_profile(
                record, models["frame_only"]["rotation"], config
            )
            info["quiet_gravity_diagnostic"] = quiet_gravity_check(record, config)
            decisions = json.loads((record["run"] / "full_stop_decisions.json").read_text())
            stop_means = []
            last = -np.inf
            for decision in decisions:
                stamp = decision["time"]
                if not decision["stationary"] or stamp - last < 2:
                    continue
                use = (record["time"] > stamp - 2) & (record["time"] <= stamp)
                if use.sum() < 20:
                    continue
                last = stamp
                stop_means.append(
                    {
                        "elapsed_s": stamp - record["eval_time"][0],
                        "raw_bias_departure_rad_s": (
                            record["gyro"][use].mean(axis=0) - record["bias"]
                        ).tolist(),
                    }
                )
            info["detected_stop_bias_departures"] = stop_means
            if sensor == "mti3dk" and stop_means:
                # An explanatory offline control, explicitly using future stop samples.
                anchors = np.r_[
                    record["eval_time"][0],
                    [record["eval_time"][0] + p["elapsed_s"] for p in stop_means],
                ]
                biases = np.vstack(
                    [
                        record["bias"],
                        [record["bias"] + p["raw_bias_departure_rad_s"] for p in stop_means],
                    ]
                )

                def interpolate_bias(
                    query: np.ndarray, knots: np.ndarray = anchors, values: np.ndarray = biases
                ) -> np.ndarray:
                    return np.column_stack([np.interp(query, knots, c) for c in values.T])

                history = interpolate_bias(record["eval_time"])
                model = {"lag_s": 0.0, "rotation": Rotation.identity(), "bias_history": history}
                trajectory, arrays = trajectory_case(record, model, config)
                adjusted = dict(record)
                q = integrate_gyro(
                    record["time"], record["gyro"] - interpolate_bias(record["time"]), np.zeros(3)
                )
                adjusted["interpolator"] = Slerp(record["time"] - record["time"][0], q)
                predicted = predicted_vectors(adjusted, 0)
                info["models"]["OFFLINE_future_stop_bias"] = {
                    "increment_scores": {
                        label: increment_score(record["reference"][use], predicted[use])
                        for label, use in masks.items()
                    },
                    "trajectory": trajectory,
                    "policy": (
                        "Noncausal diagnostic: linearly interpolate raw means from future "
                        "detected stops; no reference fitting. Not a deployable causal baseline "
                        "or identified true bias history."
                    ),
                    "bias_anchor_times_unix_s": anchors.tolist(),
                    "bias_anchors_rad_s": biases.tolist(),
                }
                if arrays is not None:
                    arrays["bias_history_rad_s"] = history
                    np.savez_compressed(
                        args.output
                        / f"{record['sequence'].parent.name}_{sensor}_OFFLINE_future_stop_bias.npz",
                        **arrays,
                    )
            sensor_report["recordings"].append(info)
        report["sensors"][sensor] = sensor_report
    report["intergyro_timing"] = [
        dict(sequence=str(p["sequence"]), **intergyro_timing(p, s, config))
        for p, s in zip(loaded["mti3dk"], loaded["zed2i"], strict=True)
    ]
    report["runtime_s"] = time.perf_counter() - started
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    plot_results(args.output, report)
    plot_summary(args.output, report)
    print(
        json.dumps({sensor: data["models"] for sensor, data in report["sensors"].items()}, indent=2)
    )


def plot_results(output: Path, report: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for row, (sensor, data) in enumerate(report["sensors"].items()):
        profile = data["fit"]["profile"]
        for key in ["nominal_cost", "frame_cost"]:
            axes[row, 0].plot(
                [p["lag_s"] * 1000 for p in profile], [p[key] for p in profile], label=key
            )
        axes[row, 0].set(
            xlabel="Gyro timestamp correction [ms]", ylabel="Training robust cost", title=sensor
        )
        for info in data["recordings"]:
            blocks = info["residual_blocks"]
            axes[row, 1].plot(
                [p["elapsed_start_s"] for p in blocks],
                np.rad2deg(np.linalg.norm([p["mean_rad_s"] for p in blocks], axis=1)),
                label=Path(info["sequence"]).parent.name,
            )
        axes[row, 1].set(
            xlabel="Elapsed time [s]",
            ylabel="10 s block mean rate discrepancy [deg/s]",
            title="Frozen frame/time correction",
        )
    for ax in axes.flat:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    fig.savefig(output / "calibration_profiles.png", dpi=140)
    plt.close(fig)
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), layout="constrained")
    for row, info in enumerate(report["sensors"]["mti3dk"]["recordings"]):
        date = Path(info["sequence"]).parent.name
        for name in info["models"]:
            with np.load(output / f"{date}_mti3dk_{name}.npz") as saved:
                t = saved["time"] - saved["time"][0]
                axes[row, 0].plot(t, saved["initial_pose_error"][:, 2], label=name)
                axes[row, 1].plot(t, saved["tilt_error_deg"], label=name)
        axes[row, 0].set(ylabel="Vertical error [m]", title=date)
        axes[row, 1].set(ylabel="Relative tilt error [degrees]", title=date)
    for ax in axes.flat:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
        ax.set_xlabel("Elapsed time [s]")
    fig.suptitle("Offline pilot first-half fit; frozen transfer; common lidar-origin evaluation")
    fig.savefig(output / "trajectory_transfer.png", dpi=140)
    plt.close(fig)


def plot_summary(output: Path, report: dict) -> None:
    """Compact signed-height comparison; offline future information is explicit."""
    target = output / "vertical_endpoints.png"
    if target.exists():
        raise FileExistsError(target)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    names = {
        "nominal": "Original",
        "frame_and_timing": "Frozen frame + time",
        "OFFLINE_future_stop_bias": "Future-stop bias\n(offline diagnostic)",
    }
    for ax, info in zip(axes, report["sensors"]["mti3dk"]["recordings"], strict=True):
        values = [
            info["models"][k]["trajectory"]["metrics_lidar_origin"]["final_vertical_error_m"]
            for k in names
        ]
        bars = ax.bar(np.arange(3), values, color=["#0072b2", "#009e73", "#cc79a7"])
        ax.bar_label(bars, fmt="%.2f m", padding=4)
        ax.set_xticks(np.arange(3), names.values(), fontsize=8)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set(
            title=Path(info["sequence"]).parent.name,
            ylim=(-5, 4.2),
            ylabel="Signed vertical endpoint error [m]",
        )
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    fig.suptitle("Common lidar origin; initial-pose alignment; no height or scale fit")
    with target.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
