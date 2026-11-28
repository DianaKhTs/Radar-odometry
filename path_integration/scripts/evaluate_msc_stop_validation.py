"""Causal first-stop gyro/tilt validation and matched radar/accelerometer height study."""

import argparse
import json
import subprocess
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from dsp_project.audit import sha256
from dsp_project.cli import environment_report
from dsp_project.evaluation import evaluate_positions, horizontal_metrics
from dsp_project.gyro_calibration import integrate_gyro
from dsp_project.inertial_velocity import acceleration_integrals
from dsp_project.mscrad4r import geodetic_enu, load_export, load_raw_imu
from dsp_project.offline_velocity import integrate_linear, smooth_velocity, timestamp_weights
from dsp_project.stop_validation import correct_after_stop, first_stop_estimate, stop_windows

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def gravity_windows(ti, accel, q, windows, estimate):
    out = []
    for w in windows:
        if not w["candidate"]:
            continue
        mask = (ti > w["start"]) & (ti <= w["end"])
        force = q[mask].apply(accel[mask]).mean(axis=0)
        norm = np.linalg.norm(force)
        phase = (
            "no_training"
            if estimate is None
            else ("training_or_earlier" if w["end"] <= estimate["end"] else "held_out")
        )
        out.append(
            {
                "start": w["start"],
                "end": w["end"],
                "phase": phase,
                "force_world": force.tolist(),
                "tilt_error_deg": float(np.rad2deg(np.arccos(np.clip(force[2] / norm, -1, 1)))),
            }
        )
    return out


def summarize_stops(records, ti, accel, gyro, estimate, bias, minimum_duration):
    groups = []
    for item in records:
        if not groups or item["start"] - groups[-1][-1]["end"] > 0.01:
            groups.append([])
        groups[-1].append(item)
    result = []
    for group in groups:
        held = [x for x in group if x["phase"] == "held_out"]
        if not held or held[-1]["end"] - held[0]["start"] < minimum_duration:
            continue
        first, last = held[0], held[-1]
        u = np.array(first["force_world"])
        v = np.array(last["force_world"])
        angle = float(
            np.rad2deg(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1)))
        )
        mask = (ti > first["start"]) & (ti <= last["end"])
        g = gyro[mask].mean(axis=0)
        direction = accel[mask].mean(axis=0)
        direction /= np.linalg.norm(direction)
        residual = g - bias
        perp = residual - (residual @ direction) * direction
        result.append(
            {
                "start": first["start"],
                "end": last["end"],
                "windows": len(held),
                "kind": "later_stop"
                if first["start"] > estimate["end"] + 2.1
                else "first_stop_holdout",
                "tilt_error_median_deg": float(np.median([x["tilt_error_deg"] for x in held])),
                "gravity_direction_drift_deg": angle,
                "gyro_mean_residual_rad_s": residual.tolist(),
                "transverse_mean_residual_rad_s": float(np.linalg.norm(perp)),
            }
        )
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sequence", type=Path)
    ap.add_argument("--cascade", type=Path, required=True)
    ap.add_argument("--hypotheses", type=Path, required=True)
    ap.add_argument("--bridge", type=Path, required=True)
    ap.add_argument("--offline", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=Path("configs/msc_stop_validation.json"))
    ap.add_argument("--max-seconds", type=float)
    args = ap.parse_args()
    tick = time.perf_counter()
    cfg = json.loads(args.config.read_text())
    env = environment_report(args.sequence)
    if env["storage"]["free_bytes"] < env["storage"]["minimum_free_bytes"]:
        raise ValueError("Disk reserve")
    args.output.mkdir(parents=True, exist_ok=False)
    old = json.loads((args.cascade / "report.json").read_text())
    previous = json.loads((args.bridge / "report.json").read_text())
    for p, digest in old["input_sha256"].items():
        if sha256(Path(p)) != digest:
            raise ValueError(f"Changed source {p}")
    ti, accel, gyro = load_raw_imu(args.sequence / "4_NAVIGATION/IMU.txt")
    if np.diff(ti).max() > 0.03:
        raise ValueError("IMU gaps require explicit segment propagation")
    with np.load(args.cascade / "cascade.npz") as z:
        tq, baseq = z["time"], z["quaternion_xyzw"]
    with np.load(args.cascade / "scan_velocities.npz") as z:
        rt, rv, accepted = z["radar_time"], z["cascade_velocity"], z["cascade_accepted"]
    with np.load(args.hypotheses / "candidates.npz") as z:
        knots, native = z["time"], z["native"]
    with np.load(args.hypotheses / "spatial_support.npz") as z:
        choice = z["choice"]
        oldp = z["position"]
        selected_world = z["selected_world_velocity"]
    native = native[np.arange(len(knots)), choice]
    with np.load(args.bridge / "observations.npz") as z:
        confidence = z["confidence"]
    if args.max_seconds:
        mask = tq <= tq[0] + args.max_seconds
        tq, baseq, oldp = tq[mask], baseq[mask], oldp[mask]
        im = ti <= tq[-1]
        ti, accel, gyro = ti[im], accel[im], gyro[im]
        km = knots <= tq[-1]
        knots, native, confidence, selected_world = (
            knots[km],
            native[km],
            confidence[km],
            selected_world[km],
        )
        tq = tq[tq <= knots[-1]]
        baseq = baseq[: len(tq)]
        oldp = oldp[: len(tq)]
    q0 = integrate_gyro(ti, gyro, np.zeros(3))
    start = np.searchsorted(ti, tq[0])
    q0 = (Rotation.from_quat(baseq[0]) * q0[start].inv()) * q0
    np.testing.assert_allclose(
        (q0[np.searchsorted(ti, tq)].inv() * Rotation.from_quat(baseq)).magnitude(), 0, atol=5e-11
    )
    ir = np.array(old["calibration"]["T_imu_radar"])
    rmask = accepted & (rt >= ti[0]) & (rt <= ti[-1])
    rr = rt[rmask]
    omega = np.column_stack([np.interp(rr, ti, x) for x in gyro.T])
    body = rv[rmask] @ ir[:3, :3].T - np.cross(omega, ir[:3, 3])
    windows = stop_windows(ti, accel, gyro, rr, body, tq[0], cfg["detection"])
    estimate = first_stop_estimate(ti, accel, gyro, windows, cfg)
    activation = ti[int(np.searchsorted(ti, estimate["end"]))] if estimate else tq[0]
    qt = tq[tq >= activation]
    qt = qt[qt <= knots[-1]]
    if len(qt) < 2:
        raise ValueError("No post-calibration height interval")
    report = {
        "protocol": cfg,
        "environment": env,
        "source_input_sha256": old["input_sha256"],
        "estimate": estimate,
        "detector_windows": windows,
        "cases": {},
        "partial": bool(args.max_seconds),
        "calibration": old["calibration"],
        "activation": float(activation),
        "height_comparison_start": float(qt[0]),
        "height_primary_v0": "stationary_zero" if estimate else "original_radar_bootstrap",
        "revision": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        or None,
        "working_tree_dirty": bool(
            subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout
        ),
    }
    sources = [
        Path(__file__),
        args.config,
        Path("src/dsp_project/stop_validation.py"),
        Path("src/dsp_project/stationarity.py"),
        Path("src/dsp_project/inertial_velocity.py"),
        Path("src/dsp_project/offline_velocity.py"),
    ]
    with ZipFile(args.output / "source_snapshot.zip", "x", compression=ZIP_DEFLATED) as z:
        for p in sources:
            z.write(p, str(p))
    report["source_sha256"] = {str(p): sha256(p) for p in sources}
    report["saved_sources_sha256"] = {
        str(p): sha256(p)
        for p in [
            args.cascade / "cascade.npz",
            args.cascade / "scan_velocities.npz",
            args.hypotheses / "candidates.npz",
            args.hypotheses / "spatial_support.npz",
            args.bridge / "observations.npz",
            args.bridge / "report.json",
        ]
    }
    indices = np.searchsorted(rt, knots)
    weights = timestamp_weights(rt)[indices] * confidence
    profile = 0.3 + 0.7 * (1 - (confidence[:-1] + confidence[1:]) / 2)
    smoothing = previous["protocol"]["smoothing"]
    for method in cfg["methods"]:
        q, bghistory, evidence = correct_after_stop(ti, gyro, q0, estimate, method, cfg)
        qq = Slerp(ti - ti[0], q)(knots - ti[0])
        if evidence["applied"]:
            early = knots < evidence["activation_time"]
            quat = qq.as_quat()
            quat[early] = Slerp(ti - ti[0], q0)(knots[early] - ti[0]).as_quat()
            qq = Rotation.from_quat(quat)
            bias = np.array(evidence["bias_rad_s"])
            bg = np.where((knots >= evidence["activation_time"])[:, None], bias, 0)
            np.testing.assert_array_equal(
                q.as_quat()[: evidence["activation_index"]],
                q0.as_quat()[: evidence["activation_index"]],
            )
        else:
            bias = np.zeros(3)
            bg = np.zeros_like(native)
        omega = np.column_stack([np.interp(knots, ti, x) for x in gyro.T]) - bg
        raw_world = qq.apply(native @ ir[:3, :3].T - np.cross(omega, ir[:3, 3]))
        velocity, solver = smooth_velocity(
            knots,
            raw_world,
            weights,
            tau_s=0.3,
            order=1,
            loss="huber",
            derivative_scale=(profile / 0.3) ** 2,
            **smoothing,
        )
        position = integrate_linear(knots, velocity, tq)
        if method == "control":
            np.testing.assert_allclose(raw_world, selected_world, atol=1e-11, rtol=0)
            if not args.max_seconds:
                np.testing.assert_allclose(position, oldp, atol=1e-10, rtol=0)
        qout = q[np.searchsorted(ti, tq)]
        records = gravity_windows(ti, accel, q, windows, estimate)
        stop_summary = (
            summarize_stops(
                records, ti, accel, gyro, estimate, bias, cfg["detection"]["confirmation_s"]
            )
            if estimate
            else []
        )
        force = q.apply(accel) + [0, 0, -cfg["gravity_m_s2"]]
        radial = np.zeros_like(accel)
        if estimate:
            radial[ti >= activation] = np.array(estimate["effective_radial_accel_offset_m_s2"])
        corrected_force = q.apply(accel - radial) + [0, 0, -cfg["gravity_m_s2"]]
        if estimate:
            v0 = 0.0
            left = np.searchsorted(knots, activation, side="right") - 1
            k = int(np.searchsorted(ti, activation))
            vr0 = q[k].apply(
                ir[:3, :3] @ native[left] - np.cross(gyro[k] - bghistory[k], ir[:3, 3])
            )[2]
        else:
            v0 = float(old["initialization"]["initial_velocity_world_m_s"][2])
            vr0 = v0
        height = {
            "radar": integrate_linear(knots, velocity, qt)[:, 2],
            "radar_unsmoothed": integrate_linear(knots, raw_world, qt)[:, 2],
        }
        vv = {}
        for label, a, initial in [
            ("accel_raw", force, v0),
            ("accel_radial", corrected_force, v0),
            ("accel_radial_radar_v0", corrected_force, vr0),
            ("accel_radial_zero_v0", corrected_force, 0.0),
        ]:
            dv, dp = acceleration_integrals(ti, a, qt)
            height[label] = initial * (qt - qt[0]) + dp[:, 2] - dp[0, 2] - dv[0, 2] * (qt - qt[0])
            vv[label] = initial + dv[:, 2] - dv[0, 2]
        np.savez_compressed(
            args.output / f"{method}.npz",
            time=tq,
            position=position,
            quaternion_xyzw=qout.as_quat(),
            radar_time=knots,
            radar_world_raw=raw_world,
            velocity=velocity,
            height_time=qt,
            **{"height_" + k: v for k, v in height.items()},
            **{"vz_" + k: v for k, v in vv.items()},
        )
        report["cases"][method] = {
            "correction": evidence,
            "solver": solver,
            "stationary_gravity": records,
            "heldout_stop_checks": stop_summary,
            "primary_initial_vertical_velocity_m_s": v0,
            "causal_radar_initial_vertical_velocity_m_s": float(vr0),
        }
    (args.output / "inference.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    # Validation references enter only after correction parameters and all paths are saved.
    tg, fix = load_export(args.sequence / "4_NAVIGATION/RTK_GPS.txt", 6)
    ref = geodetic_enu(fix)
    yaw = json.loads((args.offline / "report.json").read_text())["fixed_scoring_yaw_rad"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for method, c in report["cases"].items():
        with np.load(args.output / f"{method}.npz") as z:
            p = z["position"]
            q = Rotation.from_quat(z["quaternion_xyzw"])
            hclock = z["height_time"]
            hz = {k: z[k].copy() for k in z.files if k.startswith("height_") and k != "height_time"}
            vertical = {k[3:]: z[k].copy() for k in z.files if k.startswith("vz_")}
            vertical["radar"] = np.interp(hclock, z["radar_time"], z["velocity"][:, 2])
            vertical["radar_unsmoothed"] = np.interp(
                hclock, z["radar_time"], z["radar_world_raw"][:, 2]
            )
        metrics, aligned = evaluate_positions(
            tq, p, q, tg, ref, ir[:3, :3] @ [0, 0, 1], initial_yaw_rad=yaw
        )
        metrics.update(horizontal_metrics(aligned))
        metrics["height_rms_m"] = float(
            np.sqrt(np.mean((aligned["initial_aligned"][:, 2] - aligned["reference"][:, 2]) ** 2))
        )
        c["full_radar_metrics"] = metrics
        use = (hclock >= tg[0] + 0.5) & (hclock <= tg[-1] - 0.5)
        ht = hclock[use]
        truth = np.interp(ht, tg, ref[:, 2])
        truth -= truth[0]
        c["height_comparison"] = {}
        # One-second RTK height chords are an evaluation proxy, not velocity truth.
        chord = np.interp(ht + 0.5, tg, ref[:, 2]) - np.interp(ht - 0.5, tg, ref[:, 2])
        c["vertical_velocity_comparison"] = {
            label: {
                "rmse_m_s": float(np.sqrt(np.mean((v[use] - chord) ** 2))),
                "mean_error_m_s": float(np.mean(v[use] - chord)),
            }
            for label, v in vertical.items()
        }
        for label, values in hz.items():
            values = values[use] - values[use][0]
            error = values - truth
            c["height_comparison"][label] = {
                "duration_s": float(ht[-1] - ht[0]),
                "rmse_m": float(np.sqrt(np.mean(error**2))),
                "endpoint_error_m": float(error[-1]),
                "peak_abs_error_m": float(abs(error).max()),
                "horizons": {},
            }
            for duration in cfg["height_horizons_s"]:
                if ht[0] + duration > ht[-1]:
                    continue
                c["height_comparison"][label]["horizons"][str(duration)] = {
                    "endpoint_error_m": float(np.interp(ht[0] + duration, ht, error))
                }
        for w in c["heldout_stop_checks"]:
            clock = np.array([w["start"], w["end"]])
            rp = np.column_stack([np.interp(clock, tg, x) for x in ref.T])
            w["reference_chord_speed_xy_m_s"] = float(
                np.linalg.norm((rp[1] - rp[0])[:2]) / np.ptp(clock)
            )
        if method in ["control", "perp_bias", "perp_bias_tilt", "full_bias_tilt"]:
            axes[0, 0].plot(
                aligned["time"] - tq[0],
                aligned["initial_aligned"][:, 2] - aligned["reference"][:, 2],
                label=method,
            )
            checks = c["stationary_gravity"]
            axes[0, 1].plot(
                [(w["start"] + w["end"]) / 2 - tq[0] for w in checks],
                [w["tilt_error_deg"] for w in checks],
                marker=".",
                linestyle="none",
                label=method,
            )
            axes[1, 0].plot(
                ht - tq[0],
                hz["height_accel_radial"][use] - hz["height_accel_radial"][use][0] - truth,
                label=method,
            )
        if method == "perp_bias_tilt":
            for label in [
                "height_radar",
                "height_accel_raw",
                "height_accel_radial",
                "height_accel_radial_radar_v0",
            ]:
                values = hz[label][use]
                axes[1, 1].plot(ht - tq[0], values - values[0] - truth, label=label)
    for ax, title in zip(
        axes.ravel(),
        [
            "Full radar height error",
            "Stopped gravity-angle disagreement",
            "Accelerometer radial-corrected height error",
            "Matched post-stop height comparison",
        ],
        strict=True,
    ):
        ax.set(
            title=title,
            xlabel="Seconds after original startup",
            ylabel="deg" if "angle" in title else "m",
        )
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(args.output / "comparison.png", dpi=150)
    plt.close(fig)
    control = report["cases"]["control"]
    limits = cfg["validation"]
    for case in report["cases"].values():
        m, base = case["full_radar_metrics"], control["full_radar_metrics"]
        xy_key = "horizontal_rmse_m"
        local_key = "horizontal_increment_rmse_m"
        guard = (
            m[xy_key] <= limits["maximum_xy_rms_ratio"] * base[xy_key]
            and m[local_key]["1"] <= limits["maximum_1s_xy_ratio"] * base[local_key]["1"]
        )
        later = [w for w in case["heldout_stop_checks"] if w["kind"] == "later_stop"]
        old_later = [w for w in control["heldout_stop_checks"] if w["kind"] == "later_stop"]
        drift_pass = (
            all(
                w["gravity_direction_drift_deg"] <= limits["maximum_later_stop_tilt_drift_deg"]
                and w["gravity_direction_drift_deg"]
                <= limits["maximum_later_stop_drift_ratio"] * b["gravity_direction_drift_deg"]
                for w, b in zip(later, old_later, strict=True)
            )
            if later
            else None
        )
        case["validation"] = {
            "horizontal_guard_pass": bool(guard),
            "later_stop_drift_pass": drift_pass,
            "later_stop_count": len(later),
        }
    report["runtime_s"] = time.perf_counter() - tick
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        "Completed",
        args.output,
        "stop",
        estimate["end"] - tq[0] if estimate else None,
        "runtime",
        report["runtime_s"],
        flush=True,
    )


if __name__ == "__main__":
    main()
