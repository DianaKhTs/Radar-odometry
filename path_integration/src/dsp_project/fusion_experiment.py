"""Current-pilot IMU/radar/ESKF comparison and labeled drift diagnostics."""

import csv
import json
import time
import tomllib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from dsp_project.audit import sha256
from dsp_project.cli import environment_report
from dsp_project.eskf import ESKF
from dsp_project.evaluation import evaluate_trajectory
from dsp_project.radar_odometry import radar_only_trajectory
from dsp_project.reference import Reference
from dsp_project.snail import load_imu, load_transforms
from dsp_project.trajectory import reconstruct, stationary_initialization


def filter_stream(
    t: np.ndarray,
    accel: np.ndarray,
    gyro: np.ndarray,
    radar_time: np.ndarray,
    radar_velocity: np.ndarray,
    covariance: np.ndarray,
    initial: Rotation,
    bg: np.ndarray,
    ba: np.ndarray,
    imu_from_radar: np.ndarray,
    noise: np.ndarray,
    gyro_cov: np.ndarray,
    gate: float,
    freeze_gyro_bias: bool = False,
    min_update_interval: float = 0.0,
    stop_flags: np.ndarray | None = None,
    stop_evidence: list[dict] | None = None,
    stop_config: dict | None = None,
    stop_mode: str = "none",
    initial_covariance: np.ndarray | None = None,
    initial_velocity: np.ndarray | None = None,
) -> tuple[np.ndarray, Rotation, dict]:
    """Split propagation at exact radar times; fresh updates only, no reference input."""
    if (
        len(t) < 2
        or not np.isfinite(t).all()
        or np.any(np.diff(t) > 0.03)
        or np.any(np.diff(t) <= 0)
    ):
        raise ValueError("Invalid IMU sampling/gaps")
    if (
        accel.shape != (len(t), 3)
        or gyro.shape != accel.shape
        or not np.isfinite(accel).all()
        or not np.isfinite(gyro).all()
        or len(radar_time) < 1
        or not np.isfinite(radar_time).all()
        or np.any(np.diff(radar_time) <= 0)
        or radar_velocity.shape != (len(radar_time), 3)
        or covariance.shape != (len(radar_time), 3, 3)
    ):
        raise ValueError("Invalid IMU/radar stream shapes or timestamps")
    state = ESKF(initial, bg.copy(), ba.copy(), noise)
    if initial_velocity is not None:
        if np.asarray(initial_velocity).shape != (3,) or not np.isfinite(initial_velocity).all():
            raise ValueError("Initial velocity must be finite world-frame (3,)")
        state.velocity = np.array(initial_velocity, float, copy=True)
    if initial_covariance is not None:
        if (
            initial_covariance.shape != (15, 15)
            or not np.isfinite(initial_covariance).all()
            or not np.allclose(initial_covariance, initial_covariance.T)
            or np.linalg.eigvalsh(initial_covariance).min() < -1e-12
        ):
            raise ValueError("Invalid initial state covariance")
        state.covariance = initial_covariance.copy()
    if stop_mode not in ("none", "zupt", "gyro", "both"):
        raise ValueError("Invalid stop update mode")
    if stop_mode != "none" and (
        stop_flags is None
        or stop_flags.shape != (len(radar_time),)
        or stop_evidence is None
        or len(stop_evidence) != len(radar_time)
        or stop_config is None
    ):
        raise ValueError("Aligned stop evidence and configuration required")
    if freeze_gyro_bias:
        state.noise = noise.copy()
        state.noise[6:9] = 0
        state.covariance[9:12, :] = 0
        state.covariance[:, 9:12] = 0
    prior = state.covariance.copy()
    events = np.unique(np.r_[t, radar_time[(radar_time >= t[0]) & (radar_time <= t[-1])]])
    ac = np.column_stack([np.interp(events, t, c) for c in accel.T])
    gy = np.column_stack([np.interp(events, t, c) for c in gyro.T])
    imu_indices = np.searchsorted(events, t)
    radar_indices = np.searchsorted(radar_time, events)
    positions = np.empty((len(events), 3))
    quats = np.empty((len(events), 4))
    from dsp_project.eskf import skew

    ell = imu_from_radar[:3, 3]
    rir = imu_from_radar[:3, :3]
    gyro_term = rir.T @ skew(ell) @ gyro_cov @ skew(ell).T @ rir
    updates = []
    last_update = -np.inf
    last_stop_update = -np.inf
    stop_updates = []
    min_eigenvalue = np.inf
    bias_history = []
    for k, stamp in enumerate(events):
        if k:
            state.propagate(
                0.5 * (ac[k - 1] + ac[k]), 0.5 * (gy[k - 1] + gy[k]), float(stamp - events[k - 1])
            )
        j = radar_indices[k]
        if (
            j < len(radar_time)
            and radar_time[j] == stamp
            and stamp - last_update >= min_update_interval
            and not (stop_mode in ("zupt", "both") and stop_flags[j])
        ):
            last_update = stamp
            info = state.update(
                radar_velocity[j], covariance[j] + gyro_term, gy[k], imu_from_radar, gate
            )
            updates.append(
                {
                    "time": float(stamp),
                    "nis": info["nis"],
                    "accepted": bool(info["accepted"]),
                    "innovation": info["innovation"].tolist(),
                    "innovation_std": np.sqrt(np.diag(info["innovation_covariance"])).tolist(),
                }
            )
            min_eigenvalue = min(min_eigenvalue, float(np.linalg.eigvalsh(state.covariance).min()))
            if min_eigenvalue < -1e-10 or not np.isfinite(state.covariance).all():
                raise ValueError("Filter covariance lost numerical validity")
        if (
            stop_mode != "none"
            and j < len(radar_time)
            and radar_time[j] == stamp
            and stop_flags[j]
            and stamp - last_stop_update >= stop_config["update_interval_s"]
        ):
            last_stop_update = stamp
            if stop_mode in ("zupt", "both"):
                info = state.zero_velocity_update(
                    np.diag(stop_config["zero_velocity_std_m_s"]) ** 2
                )
                stop_updates.append(
                    {
                        "time": float(stamp),
                        "kind": "zero_velocity",
                        "nis": info["nis"],
                        "accepted": bool(info["accepted"]),
                    }
                )
            if stop_mode in ("gyro", "both"):
                evidence = stop_evidence[j]
                info = state.zero_rate_update(
                    np.array(evidence["gyro_mean"]), np.array(evidence["gyro_covariance"])
                )
                stop_updates.append(
                    {
                        "time": float(stamp),
                        "kind": "zero_rate",
                        "nis": info["nis"],
                        "accepted": bool(info["accepted"]),
                    }
                )
            eigen = float(np.linalg.eigvalsh(state.covariance).min())
            min_eigenvalue = min(min_eigenvalue, eigen)
            if eigen < -1e-10:
                raise ValueError("Stop update lost covariance validity")
        positions[k] = state.position
        quats[k] = state.rotation.as_quat()
        bias_history.append(np.r_[state.gyro_bias, state.accel_bias])
    return (
        positions[imu_indices],
        Rotation.from_quat(quats[imu_indices]),
        {
            "updates": updates,
            "final_gyro_bias": state.gyro_bias.tolist(),
            "final_accel_bias": state.accel_bias.tolist(),
            "min_covariance_eigenvalue": min_eigenvalue,
            "bias_history": np.array(bias_history)[imu_indices],
            "final_state_covariance": state.covariance.tolist(),
            "initial_state_covariance": prior.tolist(),
            "noise_densities": state.noise.tolist(),
            "min_update_interval_s": min_update_interval,
            "freeze_gyro_bias": freeze_gyro_bias,
            "stop_mode": stop_mode,
            "stop_updates": stop_updates,
        },
    )


def run_fusion(
    sequence: Path,
    reference_path: Path,
    velocities: Path,
    covariance_path: Path,
    config_path: Path,
    output: Path,
    stationarity_config: Path | None = None,
) -> dict:
    """No held-out claims: covariance/calibration were developed on this pilot."""
    started = time.perf_counter()
    config = tomllib.loads(config_path.read_text())
    ti, acc, gyro = load_imu(sequence / "mti3dk/imu.txt")
    transforms = load_transforms(sequence / "tf_static.launch")
    b_i = transforms["base_link_T_mti3dk"]
    b_r = transforms["base_link_T_ars548"]
    ir = np.linalg.solve(b_i, b_r)
    with velocities.open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["method"] == "cauchy"]
    if any(r["status"] != "ok" for r in rows):
        raise ValueError("Invalid Cauchy frame estimates")
    stamps = [r["time"] for r in rows]
    rt = np.array(list(map(float, stamps)))
    rv = np.array([[float(r["v" + a]) for a in "xyz"] for r in rows])
    cov = np.load(covariance_path)
    if not np.array_equal(rt, cov["time"]):
        raise ValueError("Covariance timestamps differ")
    warm = ti < ti[0] + 10
    # The protocol specifies a stationary first 10 s, verified in the prior audit.
    # Initialization values depend on raw IMU only, preserving the pure-IMU control.
    stop_flags = None
    stop_evidence = None
    stop_cfg = None
    initial_evidence = None
    initial_covariance = None
    if stationarity_config is None:
        initial, bg, ba = stationary_initialization(acc[warm], gyro[warm])
    else:
        from dsp_project.stationarity import detect_stops, initialize_stationary

        stop_cfg = tomllib.loads(stationarity_config.read_text())
        initial, bg, ba, initial_evidence = initialize_stationary(
            ti, acc, gyro, rt, rv, cov["expanded_covariance"], stop_cfg
        )
        initial_covariance = np.array(initial_evidence["state_covariance"])
        stop_flags, stop_evidence = detect_stops(
            ti, acc, gyro, rt, rv, cov["expanded_covariance"], bg, stop_cfg
        )
    mask = (ti >= ti[0] + 10) & (ti >= rt[0]) & (ti <= rt[-1])
    t = ti[mask]
    accel = acc[mask]
    g = gyro[mask]
    noise = np.r_[
        np.full(3, config["accel_density"]),
        np.full(3, config["gyro_density"]),
        np.full(3, config["gyro_bias_rw"]),
        np.full(3, config["accel_bias_rw"]),
    ]
    output.mkdir(parents=True, exist_ok=False)
    paths = list(Path(__file__).parent.glob("*.py"))
    with ZipFile(output / "source_snapshot.zip", "x", compression=ZIP_DEFLATED) as z:
        for p in paths:
            z.write(p, "src/dsp_project/" + p.name)
        snapshot_configs = [config_path, Path("pyproject.toml"), Path("uv.lock")]
        if stationarity_config is not None:
            snapshot_configs.append(stationarity_config)
        for p in snapshot_configs:
            z.write(p, str(p))
    report = {
        "config": config,
        "config_path": str(config_path),
        "environment": environment_report(sequence),
        "source_sha256": {str(p): sha256(p) for p in paths},
        "input_sha256": {
            str(p): sha256(p)
            for p in (
                config_path,
                reference_path,
                velocities,
                covariance_path,
                sequence / "mti3dk/imu.txt",
                sequence / "tf_static.launch",
            )
        },
        "methods": {},
        "filter_diagnostics": {},
        "information_policy": (
            "IMU-only/radar-gyro/ESKF share raw-IMU stationary initialization. "
            "Radar-only uses planar geometry and no raw IMU. References are "
            "evaluation-only except named ORACLE case."
        ),
    }
    if stop_cfg is not None:
        report["revised_stationarity_protocol"] = {
            "config": stop_cfg,
            "initialization": initial_evidence,
            "interpretation": "Revised development protocol; no untouched-test claim",
            "radar_reuse_policy": "ZUPT replaces radar during stops; gyro-only mode retains radar",
        }
        report["input_sha256"][str(stationarity_config)] = sha256(stationarity_config)
        (output / "stop_decisions.json").write_text(json.dumps(stop_evidence, indent=2) + "\n")
    estimates = {}
    for name, kw in [
        ("imu_only", {}),
        ("radar_gyro", {"radar_time": rt, "radar_velocity": rv, "imu_from_radar": ir}),
    ]:
        p, r, age = reconstruct(t, accel, g, initial, bg, ba, **kw)
        estimates[name] = (p, r)
    p, r, icp = radar_only_trajectory(sequence / "ars548/points", stamps, rv, b_r, b_i, t)
    estimates["radar_only_planar_icp"] = (p, r)
    report["radar_only_diagnostics"] = {
        "scan_pairs": len(icp),
        "nonconverged": sum(not x["converged"] for x in icp),
        "details": icp,
    }
    for name, model, factor in [
        ("eskf", cov["expanded_covariance"], 1.0),
        ("eskf_physical_R", cov["covariance"], 1.0),
        ("eskf_process_noise_0p1", cov["expanded_covariance"], 0.1),
        ("eskf_process_noise_10", cov["expanded_covariance"], 10.0),
        ("eskf_fixed_gyro_bias", cov["expanded_covariance"], 1.0),
        ("eskf_2hz", cov["expanded_covariance"], 1.0),
        ("eskf_fixed_gyro_bias_2hz", cov["expanded_covariance"], 1.0),
    ]:
        p, r, diag = filter_stream(
            t,
            accel,
            g,
            rt,
            rv,
            model,
            initial,
            bg,
            ba,
            ir,
            noise * factor,
            np.cov(gyro[warm].T),
            config["nis_gate"],
            freeze_gyro_bias=name.startswith("eskf_fixed_gyro_bias"),
            min_update_interval=0.5 if name.endswith("2hz") else 0.0,
            initial_covariance=initial_covariance,
        )
        estimates[name] = (p, r)
        history = diag.pop("bias_history")
        np.savez_compressed(output / f"{name}_biases.npz", time=t, biases=history)
        report["filter_diagnostics"][name] = diag
    if stop_cfg is not None:
        for name, mode, factor in [
            ("eskf_zupt", "zupt", 1.0),
            ("eskf_zaru", "gyro", 1.0),
            ("eskf_stop_both", "both", 1.0),
            ("eskf_stop_both_noise10", "both", 10.0),
        ]:
            p, r, diag = filter_stream(
                t,
                accel,
                g,
                rt,
                rv,
                cov["expanded_covariance"],
                initial,
                bg,
                ba,
                ir,
                noise * factor,
                np.cov(gyro[warm].T),
                config["nis_gate"],
                stop_flags=stop_flags,
                stop_evidence=stop_evidence,
                stop_config=stop_cfg,
                stop_mode=mode,
                initial_covariance=initial_covariance,
            )
            estimates[name] = (p, r)
            history = diag.pop("bias_history")
            np.savez_compressed(output / f"{name}_biases.npz", time=t, biases=history)
            report["filter_diagnostics"][name] = diag
    # Persist all non-oracle estimates BEFORE loading reference poses.
    for name, (p, r) in estimates.items():
        np.savez_compressed(output / f"{name}.npz", time=t, position=p, quaternion_xyzw=r.as_quat())
    ref = Reference.load(reference_path)
    # Reference-assisted regression is a diagnostic only; never correct main estimates.
    gt_v = np.array([[float(row["ref_v" + a]) for a in "xyz"] for row in rows])
    error = rv - gt_v
    train = rt < (rt[0] + rt[-1]) / 2
    regression = {}
    for name, design in [
        ("constant", np.ones((len(rt), 1))),
        ("constant_forward_speed", np.column_stack([np.ones(len(rt)), gt_v[:, 0]])),
        ("constant_forward_lateral", np.column_stack([np.ones(len(rt)), gt_v[:, :2]])),
    ]:
        coefficients, _, rank, singular = np.linalg.lstsq(
            design[train], error[train, 2], rcond=None
        )
        residual = error[:, 2] - design @ coefficients
        regression[name] = {
            "coefficients": coefficients.tolist(),
            "rank": int(rank),
            "condition": float(singular[0] / singular[-1]),
            "first_half_vertical_rmse_m_s": float(np.sqrt(np.mean(residual[train] ** 2))),
            "second_half_vertical_rmse_m_s": float(np.sqrt(np.mean(residual[~train] ** 2))),
        }
    report["drift_diagnostics"] = {
        "reference_assisted_not_applied_to_estimators": True,
        "vertical_error_forward_speed_correlation": float(
            np.corrcoef(error[:, 2], gt_v[:, 0])[0, 1]
        ),
        "uncorrected_second_half_vertical_rmse_m_s": float(np.sqrt(np.mean(error[~train, 2] ** 2))),
        "first_half_fit_regressions": regression,
    }
    lir = np.linalg.solve(transforms["base_link_T_PandarXT-32"], b_r)
    oracle = ref.radar_velocity(rt, lir)
    if stop_flags is not None:
        speed = np.linalg.norm(oracle, axis=1)
        report["stop_reference_diagnostic"] = {
            "flagged_frames": int(stop_flags.sum()),
            "strong_motion_frames_above_0p2_m_s": int((speed > 0.2).sum()),
            "flagged_during_strong_motion": int(np.sum(stop_flags & (speed > 0.2))),
            "flagged_reference_speed_p50_p95_max_m_s": np.percentile(
                speed[stop_flags], [50, 95, 100]
            ).tolist()
            if stop_flags.any()
            else None,
            "note": "Reference used only after detector/estimator outputs are saved",
        }
    p, r, diag = filter_stream(
        t,
        accel,
        g,
        rt,
        oracle,
        cov["expanded_covariance"],
        initial,
        bg,
        ba,
        ir,
        noise,
        np.cov(gyro[warm].T),
        config["nis_gate"],
        initial_covariance=initial_covariance,
    )
    estimates["ORACLE_velocity_eskf"] = (p, r)
    diag.pop("bias_history")
    report["filter_diagnostics"]["ORACLE_velocity_eskf"] = diag
    p, r, diag = filter_stream(
        t,
        accel,
        g,
        rt,
        oracle,
        cov["expanded_covariance"],
        initial,
        bg,
        ba,
        ir,
        noise,
        np.cov(gyro[warm].T),
        config["nis_gate"],
        freeze_gyro_bias=True,
        initial_covariance=initial_covariance,
    )
    estimates["ORACLE_velocity_fixed_gyro_bias"] = (p, r)
    diag.pop("bias_history")
    report["filter_diagnostics"]["ORACLE_velocity_fixed_gyro_bias"] = diag
    rw = Slerp(ref.time - ref.time[0], ref.rotation)(t - ref.time[0])
    lii = np.linalg.solve(transforms["base_link_T_PandarXT-32"], b_i)
    gt_r = rw * Rotation.from_matrix(lii[:3, :3])
    gt_p = np.column_stack([np.interp(t, ref.time, c) for c in ref.position.T]) + rw.apply(
        lii[:3, 3]
    )
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    axes[0].plot(gt_p[:, 0], gt_p[:, 1], "k--", label="TLS")
    for name, (p, r) in estimates.items():
        metrics, aligned = evaluate_trajectory(t, p, r, gt_p, gt_r)
        report["methods"][name] = metrics
        if name in ("eskf", "radar_gyro", "radar_only_planar_icp"):
            axes[0].plot(aligned[:, 0], aligned[:, 1], label=name)
        axes[1].plot(t - t[0], aligned[:, 2] - gt_p[:, 2], label=name)
        axes[2].semilogy(
            t - t[0], np.maximum(np.linalg.norm(aligned - gt_p, axis=1), 1e-6), label=name
        )
    for a in axes:
        a.legend(fontsize=6)
    axes[0].set(xlabel="World x [m]", ylabel="World y [m]", title="Initial-pose alignment")
    axes[0].axis("equal")
    axes[1].set(xlabel="Elapsed time [s]", ylabel="Vertical error [m]")
    axes[2].set(xlabel="Elapsed time [s]", ylabel="Position error [m]")
    fig.tight_layout()
    fig.savefig(output / "comparison.png", dpi=140)
    plt.close(fig)
    for diag in report["filter_diagnostics"].values():
        updates = diag["updates"]
        innov = np.array([u["innovation"] for u in updates])
        diag["summary"] = {
            "accepted": sum(u["accepted"] for u in updates),
            "attempted": len(updates),
            "nis_p50_p95": np.percentile([u["nis"] for u in updates], [50, 95]).tolist(),
            "innovation_mean_m_s": innov.mean(axis=0).tolist(),
            "innovation_lag1_correlation": [
                float(np.corrcoef(e[:-1], e[1:])[0, 1]) for e in innov.T
            ],
        }
    report["runtime_s"] = time.perf_counter() - started
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
