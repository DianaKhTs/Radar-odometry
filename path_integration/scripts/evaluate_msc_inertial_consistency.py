"""MSC acceleration consistency and gap-adaptive offline smoothing development.

Saved cascades/attitudes are immutable controls. Reference enters scoring only.
"""

import argparse
import json
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import rankdata

from dsp_project.audit import sha256
from dsp_project.cli import environment_report
from dsp_project.evaluation import evaluate_positions, horizontal_metrics
from dsp_project.gyro_calibration import integrate_gyro
from dsp_project.inertial_velocity import (
    acceleration_integrals,
    gap_smoothing_profile,
    innovation_scale,
)
from dsp_project.mscrad4r import geodetic_enu, load_export, load_raw_imu
from dsp_project.offline_velocity import integrate_linear, smooth_velocity, timestamp_weights

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def auc(negative, positive):
    n = len(negative)
    m = len(positive)
    ranks = rankdata(np.r_[negative, positive])
    return float((ranks[n:].sum() - m * (m + 1) / 2) / (n * m))


def diagnostics(rt, velocity, accepted, ti, accel, rotation, cfg, output):
    # Work on accepted endpoints only; no rejected values read.
    ids = np.flatnonzero(accepted & (rt >= ti[0]) & (rt <= ti[-1]))
    t = rt[ids]
    v = velocity[ids]
    prefix, _ = acceleration_integrals(ti, accel, t)
    summary = {}
    saved = {}
    rng = np.random.default_rng(cfg["seed"])
    bad = np.r_[0, np.cumsum(np.diff(ti) > cfg["maximum_imu_gap_s"])]
    imu_idx = np.clip(np.searchsorted(ti, t), 1, len(ti) - 1)
    for horizon in cfg["diagnostic_horizons_s"]:
        left = np.arange(0, len(t) - 1, 5)
        right = np.searchsorted(t, t[left] + horizon)
        valid = right < len(t)
        left, right = left[valid], right[valid]
        valid = (t[right] - t[left] <= horizon + 0.1) & (
            bad[imu_idx[left] - 1] == bad[imu_idx[right]]
        )
        left, right = left[valid], right[valid]
        dt = t[right] - t[left]
        dv = v[right] - v[left]
        da = prefix[right] - prefix[left]
        residual = dv - da
        scale = innovation_scale(dt, dv, **cfg["score_uncertainty"])
        score = np.linalg.norm(residual[:, :2], axis=1) / scale
        mid = (t[0] + t[-1]) / 2
        train = t[right] < mid
        test = t[left] > mid
        threshold = float(np.quantile(score[train], 0.99))
        tilt = Rotation.from_rotvec([0, np.deg2rad(1), 0])
        gravity = np.array([0.0, 0.0, -9.80665])
        tilt_residual = tilt.apply(residual) + (tilt.apply(gravity) - gravity) * dt[:, None]
        bias_residual = residual - np.array([0.2, 0, 0]) * dt[:, None]
        confounds = {
            "common_tilt_1deg_flag_fraction": float(
                np.mean(np.linalg.norm(tilt_residual[test, :2], axis=1) / scale[test] > threshold)
            ),
            "world_acceleration_bias_0p2_flag_fraction": float(
                np.mean(np.linalg.norm(bias_residual[test, :2], axis=1) / scale[test] > threshold)
            ),
            "constant_world_radar_velocity_offset": "Unobservable: cancels in endpoint differences",
        }
        detail = {}
        for magnitude in cfg["injected_velocity_errors_m_s"]:
            direction = rng.normal(size=(len(score), 2))
            direction /= np.linalg.norm(direction, axis=1)[:, None]
            injected = np.column_stack([magnitude * direction, np.zeros(len(score))])
            corrupted_scale = innovation_scale(dt, dv + injected, **cfg["score_uncertainty"])
            contaminated = (
                np.linalg.norm(residual[:, :2] + magnitude * direction, axis=1) / corrupted_scale
            )
            detail[str(magnitude)] = {
                "auc": auc(score[test], contaminated[test]),
                "detection_fraction": float(np.mean(contaminated[test] > threshold)),
            }
        # Raw-IMU velocity prediction compared against causal held body velocity.
        # This is an endpoint diagnostic; true trajectory accuracy is scored later.
        held = rotation[right].apply(rotation[left].inv().apply(v[left]))
        summary[str(horizon)] = {
            "pairs": len(dt),
            "train_pairs": int(train.sum()),
            "test_pairs": int(test.sum()),
            "engineering_threshold_train_p99": threshold,
            "test_nominal_flag_fraction": float(np.mean(score[test] > threshold)),
            "innovation_xy_rms_m_s": float(
                np.sqrt(np.mean(np.sum(residual[test, :2] ** 2, axis=1)))
            ),
            "innovation_z_rms_m_s": float(np.sqrt(np.mean(residual[test, 2] ** 2))),
            "gyro_rotated_hold_endpoint_xy_rms_m_s": float(
                np.sqrt(np.mean(np.sum((v[right] - held)[test, :2] ** 2, axis=1)))
            ),
            "injected_error_detection": detail,
            "confounding_sensitivity": confounds,
            "common_bias_0p2_m_s2_equivalent_velocity_m_s": float(np.median(dt) * 0.2),
            "tilt_1deg_gravity_leakage_velocity_m_s": float(
                np.median(dt) * 9.80665 * np.deg2rad(1)
            ),
        }
        for name, a in [
            ("start", t[left]),
            ("end", t[right]),
            ("residual", residual),
            ("scale", scale),
            ("score", score),
            ("test", test),
        ]:
            saved[f"h{horizon}_{name}"] = a
    np.savez_compressed(output / "innovations.npz", **saved)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sequence", type=Path)
    p.add_argument("--cascade", type=Path, required=True)
    p.add_argument("--offline", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--config", type=Path, default=Path("configs/msc_inertial_consistency.json"))
    p.add_argument("--max-seconds", type=float)
    args = p.parse_args()
    tick = time.perf_counter()
    cfg = json.loads(args.config.read_text())
    env = environment_report(args.sequence)
    if env["storage"]["free_bytes"] < env["storage"]["minimum_free_bytes"]:
        raise ValueError("Disk reserve")
    args.output.mkdir(parents=True, exist_ok=False)
    old = json.loads((args.cascade / "report.json").read_text())
    previous = json.loads((args.offline / "report.json").read_text())
    for path, digest in old["input_sha256"].items():
        if sha256(Path(path)) != digest:
            raise ValueError(f"Changed source {path}")
    ti, a, g = load_raw_imu(args.sequence / "4_NAVIGATION/IMU.txt")
    with np.load(args.cascade / "cascade.npz") as z:
        tq = z["time"]
        control = z["position"]
        baseq = z["quaternion_xyzw"]
    with np.load(args.offline / "observations.npz") as z:
        rt = z["radar_time"]
        y = z["world_velocity"]
        accepted = z["accepted"]
    if args.max_seconds:
        mask = tq <= tq[0] + args.max_seconds
        tq, control, baseq = tq[mask], control[mask], baseq[mask]
        mask = rt <= tq[-1]
        rt, y, accepted = rt[mask], y[mask], accepted[mask]
    start = np.searchsorted(ti, tq[0])
    q = integrate_gyro(ti, g, np.zeros(3))
    q = (Rotation.from_quat(baseq[0]) * q[start].inv()) * q
    np.testing.assert_allclose(
        (q[np.searchsorted(ti, tq)].inv() * Rotation.from_quat(baseq)).magnitude(), 0, atol=5e-11
    )
    world_accel = q.apply(a) + [0, 0, -9.80665]
    from scipy.spatial.transform import Slerp

    diagnostic_mask = accepted & (rt >= tq[0]) & (rt <= tq[-1])
    qr = Slerp(ti - ti[0], q)(rt[diagnostic_mask] - ti[0])
    report = {
        "protocol": cfg,
        "environment": env,
        "partial": bool(args.max_seconds),
        "diagnostics": diagnostics(rt, y, diagnostic_mask, ti, world_accel, qr, cfg, args.output),
        "cases": {},
        "source_inputs": old["input_sha256"],
        "source_cascade_sha256": {
            str(args.cascade / n): sha256(args.cascade / n)
            for n in ["report.json", "cascade.npz", "scan_velocities.npz"]
        },
    }
    sources = [
        Path(__file__),
        args.config,
        Path("src/dsp_project/inertial_velocity.py"),
        Path("src/dsp_project/offline_velocity.py"),
    ]
    with ZipFile(args.output / "source_snapshot.zip", "x", compression=ZIP_DEFLATED) as z:
        for f in sources:
            z.write(f, str(f))
    report["source_sha256"] = {str(f): sha256(f) for f in sources}
    settings = previous["protocol"]
    cases = {"nominal": None}
    if not args.max_seconds:
        for c in previous["cases"].values():
            if c["outage"] is not None:
                cases[c["label"]] = c["outage"]
    for label, outage in cases.items():
        keep = accepted.copy()
        if outage:
            keep &= ~((rt >= outage["start"]) & (rt < outage["end"]))
        ids = np.flatnonzero(keep)
        obs = rt[ids]
        k = np.searchsorted(obs, tq[0], side="right") - 1
        if k < 0:
            raise ValueError("Missing initial bracket")
        ids = ids[k:]
        breaks = np.flatnonzero(np.diff(rt[ids]) > settings["maximum_bracket_s"])
        if len(breaks):
            ids = ids[: breaks[0] + 1]
        knots = rt[ids]
        values = y[ids]
        query = tq[tq <= knots[-1]]
        for method, tau in [("moderate", 0.3), ("strong", 1.0), ("gap_adaptive", 0.3)]:
            profile = (
                gap_smoothing_profile(knots, **cfg["gap_smoothing"])
                if method == "gap_adaptive"
                else np.full(len(knots) - 1, tau)
            )
            smoothed, evidence = smooth_velocity(
                knots,
                values,
                timestamp_weights(rt)[ids],
                tau_s=tau,
                order=1,
                loss="huber",
                sigma_m_s=settings["measurement_sigma_m_s"],
                huber_delta=settings["huber_delta"],
                maximum_iterations=settings["maximum_iterations"],
                tolerance_m_s=settings["tolerance_m_s"],
                derivative_scale=(profile / tau) ** 2 if method == "gap_adaptive" else None,
            )
            pos = integrate_linear(knots, smoothed, query)
            name = f"{label}__{method}"
            np.savez_compressed(
                args.output / f"{name}.npz",
                time=query,
                position=pos,
                knots=knots,
                velocity=smoothed,
                tau=profile,
            )
            report["cases"][name] = {
                "label": label,
                "method": method,
                "outage": outage,
                "end": float(query[-1]),
                "availability": len(query) / len(tq),
                "solver": evidence,
            }
            if label == "nominal" and not args.max_seconds and method != "gap_adaptive":
                oldname = "accel_huber_0p3" if method == "moderate" else "accel_huber_1"
                with np.load(args.offline / f"nominal__{oldname}.npz") as z:
                    np.testing.assert_array_equal(query, z["time"])
                    np.testing.assert_allclose(pos, z["position"], rtol=0, atol=1e-11)
        # Inference is saved before reference access. Masks cannot enter fit values.
    # Isolated local outage displacement tests, not a full-route coast/recovery claim.
    report["local_coasting"] = {}
    for label, outage in cases.items():
        if outage is None:
            continue
        ids = np.flatnonzero(accepted)
        left = ids[np.searchsorted(rt[ids], outage["start"]) - 1]
        right = ids[np.searchsorted(rt[ids], outage["end"])]
        clock = rt[[left, right]]
        dv, dp = acceleration_integrals(ti, world_accel, clock)
        dt = clock[1] - clock[0]
        delta = dp[1] - dp[0] - dv[0] * dt
        report["local_coasting"][label] = {
            "start": float(clock[0]),
            "end": float(clock[1]),
            "duration_s": float(dt),
            "inertial_displacement": (y[left] * dt + delta).tolist(),
            "world_velocity_hold_displacement": (y[left] * dt).tolist(),
            "offline_linear_displacement": ((y[left] + y[right]) * dt / 2).tolist(),
        }
    (args.output / "inference.json").write_text(json.dumps(report, indent=2) + "\n")
    tg, fix = load_export(args.sequence / "4_NAVIGATION/RTK_GPS.txt", 6)
    ref = geodetic_enu(fix)
    yaw = previous["fixed_scoring_yaw_rad"]
    ir = np.array(old["calibration"]["T_imu_radar"])
    for c in report["local_coasting"].values():
        clock = np.array([c["start"], c["end"]])
        if clock[0] < tg[0] or clock[-1] > tg[-1]:
            raise ValueError("Local coasting reference lacks support")
        rp = np.column_stack([np.interp(clock, tg, x) for x in ref.T])
        truth = rp[1] - rp[0]
        c["reference_displacement_m"] = truth.tolist()
        c["xy_displacement_error_m"] = {
            k: float(np.linalg.norm((Rotation.from_rotvec([0, 0, yaw]).apply(c[k]) - truth)[:2]))
            for k in [
                "inertial_displacement",
                "world_velocity_hold_displacement",
                "offline_linear_displacement",
            ]
        }
    for label in cases:
        names = [n for n, c in report["cases"].items() if c["label"] == label]
        end = min(report["cases"][n]["end"] for n in names)
        for name in names:
            with np.load(args.output / f"{name}.npz") as z:
                t = z["time"]
                pos = z["position"]
                mask = t <= end
                t = t[mask]
                pos = pos[mask]
            metrics, aligned = evaluate_positions(
                t,
                pos,
                Rotation.from_quat(baseq[: len(t)]),
                tg,
                ref,
                ir[:3, :3] @ [0, 0, 1],
                initial_yaw_rad=yaw,
            )
            metrics.update(horizontal_metrics(aligned))
            report["cases"][name]["metrics_common"] = metrics
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    with np.load(args.output / "innovations.npz") as z:
        for horizon in cfg["diagnostic_horizons_s"]:
            test = z[f"h{horizon}_test"]
            res = z[f"h{horizon}_residual"][test]
            axs[0].plot(
                z[f"h{horizon}_end"][test] - tq[0],
                np.linalg.norm(res[:, :2], axis=1),
                label=f"{horizon}s",
            )
            axs[1].plot(z[f"h{horizon}_end"][test] - tq[0], res[:, 2], label=f"{horizon}s")
    for ax, title in zip(
        axs, ["XY innovation magnitude (m/s)", "Vertical innovation (m/s)"], strict=True
    ):
        ax.set(title=title, xlabel="Seconds after initialization")
        ax.legend()
    fig.tight_layout()
    fig.savefig(args.output / "innovations.png", dpi=150)
    plt.close(fig)
    report["runtime_s"] = time.perf_counter() - tick
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(args.output, report["runtime_s"], flush=True)


if __name__ == "__main__":
    main()
