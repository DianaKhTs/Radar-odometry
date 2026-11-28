"""Read-only estimator review: normalized errors, historical gauges and kinematic attribution.

Reference is used explicitly for evaluation and decomposition, never estimator fitting.
"""

import argparse
import json
import shutil
from pathlib import Path

import matplotlib
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from dsp_project.audit import sha256
from dsp_project.evaluation import evaluate_positions, horizontal_metrics
from dsp_project.gyro_calibration import integrate_gyro
from dsp_project.mscrad4r import geodetic_enu, load_export, load_raw_imu
from dsp_project.offline_velocity import integrate_linear

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def error_summary(aligned):
    gt = aligned["reference"]
    initial = aligned["initial_aligned"]
    e = initial - gt
    distance_xy = float(np.linalg.norm(np.diff(gt[:, :2], axis=0), axis=1).sum())
    distance3 = float(np.linalg.norm(np.diff(gt, axis=0), axis=1).sum())
    endpoint_xy = float(np.linalg.norm(e[-1, :2]))
    rms = float(np.sqrt(np.mean(np.sum(e[:, :2] ** 2, axis=1))))
    return {
        "duration_s": float(np.ptp(aligned["time"])),
        "reference_distance_xy_m": distance_xy,
        "reference_distance_3d_m": distance3,
        "endpoint_enu_m": e[-1].tolist(),
        "endpoint_xy_m": endpoint_xy,
        "endpoint_xy_percent_of_xy_length": 100 * endpoint_xy / distance_xy,
        "horizontal_rms_m": rms,
        "horizontal_rms_percent_of_xy_length": 100 * rms / distance_xy,
        "endpoint_3d_percent_of_3d_length": 100 * float(np.linalg.norm(e[-1])) / distance3,
        "endpoint_bearing_deg_from_east_ccw": float(np.rad2deg(np.arctan2(e[-1, 1], e[-1, 0]))),
        "whole_yaw_fit_endpoint_enu_m": (aligned["yaw_aligned"][-1] - gt[-1]).tolist(),
        "max_xy_error_m": float(np.linalg.norm(e[:, :2], axis=1).max()),
    }


def kinematic_decomposition(knots, velocity, start, end, tg, gt, yaw):
    """Exact endpoint decomposition for piecewise-linear estimator/reference paths.

    Moving RTK segment tangent defines along/cross components; slow segments are
    separate. These are kinematic error categories, NOT sensor-fault attribution.
    """
    # Relative clocks preserve exact midpoint interpolation at Unix-epoch times.
    knots = knots - start
    tg = tg - start
    end = end - start
    start = 0.0
    grid = np.unique(
        np.r_[start, end, knots[(knots > start) & (knots < end)], tg[(tg > start) & (tg < end)]]
    )
    mid = (grid[:-1] + grid[1:]) / 2
    dt = np.diff(grid)
    p = np.column_stack([np.interp(grid, tg, c) for c in gt.T])
    true_v = np.diff(p, axis=0) / dt[:, None]
    v = np.column_stack([np.interp(mid, knots, c) for c in velocity.T])
    v = Rotation.from_rotvec([0, 0, yaw]).apply(v)
    delta = v - true_v
    speed = np.linalg.norm(true_v[:, :2], axis=1)
    moving = speed > 3
    tangent = np.zeros((len(mid), 2))
    tangent[moving] = true_v[moving, :2] / speed[moving, None]
    along = np.sum(delta[:, :2] * tangent, axis=1)[:, None] * tangent
    cross = np.where(moving[:, None], delta[:, :2] - along, 0)
    slow = np.where(~moving[:, None], delta[:, :2], 0)
    contribution = {
        k: np.sum(x * dt[:, None], axis=0).tolist()
        for k, x in [("along_track", along), ("cross_track", cross), ("slow_or_stopped", slow)]
    }
    result = {
        "endpoint_xy_error_contributions_m": contribution,
        "sum_xy_error_m": np.sum(delta[:, :2] * dt[:, None], axis=0).tolist(),
        "moving_along_velocity_mean_m_s": float(
            np.sum(np.sum(delta[:, :2] * tangent, axis=1) * dt) / dt[moving].sum()
        ),
        "moving_cross_velocity_rms_m_s": float(
            np.sqrt(np.sum(np.sum(cross**2, axis=1) * dt) / dt[moving].sum())
        ),
        "vertical_integrated_error_m": float(np.sum(delta[:, 2] * dt)),
    }
    return result


def vertical_components(sequence, knots, velocity, clock, quaternion, ir, start, end):
    """Effective native-axis contributions after smoothing, not sensor-fault labels."""
    ti, accel, gyro = load_raw_imu(sequence / "4_NAVIGATION/IMU.txt")
    q = integrate_gyro(ti, gyro, np.zeros(3))
    first = np.searchsorted(ti, clock[0])
    q = (Rotation.from_quat(quaternion[0]) * q[first].inv()) * q
    qr = Slerp(ti - ti[0], q)(knots - ti[0])
    omega = np.column_stack([np.interp(knots, ti, x) for x in gyro.T])
    lever = np.cross(omega, ir[:3, 3])
    native = np.linalg.solve(ir[:3, :3], (qr.inv().apply(velocity) + lever).T).T
    native_y = native[:, 1, None] * ir[:3, 1]
    horizontal = native @ ir[:3, :3].T - native_y
    components = np.column_stack(
        [qr.apply(native_y)[:, 2], qr.apply(horizontal)[:, 2], -qr.apply(lever)[:, 2]]
    )
    np.testing.assert_allclose(components.sum(axis=1), velocity[:, 2], atol=1e-12)
    integral = integrate_linear(knots, components, np.array([start, end]))[-1]
    contributions = dict(
        zip(
            [
                "effective_radar_y_height_m",
                "radar_xz_orientation_projection_height_m",
                "rotational_lever_height_m",
            ],
            integral.tolist(),
            strict=True,
        )
    )

    stationary = []
    for begin in np.arange(start, end - 2, 2.0):
        mask = (ti >= begin) & (ti < begin + 2)
        if mask.sum() < 100:
            continue
        v = np.column_stack([np.interp(ti[mask], knots, x) for x in velocity.T])
        if (
            np.percentile(np.linalg.norm(v, axis=1), 95) > 0.2
            or np.linalg.norm(gyro[mask].mean(axis=0)) > 0.03
            or np.linalg.norm(gyro[mask].std(axis=0)) > 0.01
            or np.linalg.norm(accel[mask].std(axis=0)) > 0.2
        ):
            continue
        force = q[mask].apply(accel[mask]).mean(axis=0)
        norm = np.linalg.norm(force)
        if not 9 < norm < 11:
            continue
        stationary.append(
            {
                "start": float(begin),
                "end": float(begin + 2),
                "tilt_disagreement_deg": float(
                    np.rad2deg(np.arccos(np.clip(force[2] / norm, -1, 1)))
                ),
                "mean_world_specific_force_m_s2": force.tolist(),
                "role": "Stationary candidate from radar/IMU; bias and tilt remain confounded",
            }
        )
    return contributions, stationary


def stopped_direction_drift(sequence, windows, origin):
    """Compare raw gravity-direction stability with gyro-propagated world direction."""
    if not windows:
        return []
    ti, accel, gyro = load_raw_imu(sequence / "4_NAVIGATION/IMU.txt")
    groups = []
    for item in windows:
        if not groups or item["start"] - groups[-1][-1]["end"] > 0.01:
            groups.append([])
        groups[-1].append(item)

    def angle(a, b):
        a = np.asarray(a)
        b = np.asarray(b)
        return float(
            np.rad2deg(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1)))
        )

    result = []
    for group in groups:
        if len(group) < 5:
            continue
        first, last = group[0], group[-1]
        raw = []
        for w in [first, last]:
            raw.append(accel[(ti >= w["start"]) & (ti < w["end"])].mean(axis=0))
        mask = (ti >= first["start"]) & (ti < last["end"])
        mean = gyro[mask].mean(axis=0)
        direction = accel[mask].mean(axis=0)
        direction /= np.linalg.norm(direction)
        transverse = mean - (mean @ direction) * direction
        result.append(
            {
                "start_after_startup_s": first["start"] - origin,
                "end_after_startup_s": last["end"] - origin,
                "windows": len(group),
                "raw_accel_direction_change_deg": angle(*raw),
                "gyro_propagated_gravity_direction_change_deg": angle(
                    first["mean_world_specific_force_m_s2"], last["mean_world_specific_force_m_s2"]
                ),
                "mean_gyro_rad_s": mean.tolist(),
                "mean_gyro_transverse_to_gravity_rad_s": float(np.linalg.norm(transverse)),
                "maximum_reference_chord_speed_xy_m_s": max(
                    w["reference_chord_speed_xy_m_s"] for w in group
                ),
                "limitation": "Gyro/accel check; transferable bias unverified",
            }
        )
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    result = {
        "scope": "evaluation only, no estimator or calibration changes",
        "current": {},
        "history": {},
        "inputs": {},
    }
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    histories = {}
    for index, (label, seq) in enumerate([("loop", "LOOP_A0"), ("urban", "URBAN_A0")]):
        root = Path(f"results/20261117-msc-hypothesis-{label}-01")
        sequence = Path("data/raw/mscrad4r") / seq
        with np.load(root / "spatial_support.npz") as z:
            t, p, velocity = z["time"], z["position"], z["velocity"]
        with np.load(root / "candidates.npz") as z:
            knots = z["time"]
        with np.load(f"results/20261117-msc-recovery-{label}-01/cascade.npz") as z:
            bq = z["quaternion_xyzw"]
        prior = json.loads(Path(f"results/20261117-msc-offline-{label}-01/report.json").read_text())
        ir = np.array(prior["calibration"]["T_imu_radar"])
        yaw = prior["fixed_scoring_yaw_rad"]
        tg, fix = load_export(sequence / "4_NAVIGATION/RTK_GPS.txt", 6)
        gt = geodetic_enu(fix)
        m, aligned = evaluate_positions(
            t, p, Rotation.from_quat(bq), tg, gt, ir[:3, :3] @ [0, 0, 1], initial_yaw_rad=yaw
        )
        m.update(horizontal_metrics(aligned))
        summary = error_summary(aligned)
        summary["vertical_components"], stationary = vertical_components(
            sequence, knots, velocity, t, bq, ir, aligned["time"][0], aligned["time"][-1]
        )
        for entry in stationary:
            clock = np.array([entry["start"], entry["end"]])
            rp = np.column_stack([np.interp(clock, tg, x) for x in gt.T])
            entry["reference_chord_speed_xy_m_s"] = float(np.linalg.norm((rp[1] - rp[0])[:2]) / 2)
            entry["start_after_startup_s"] = entry["start"] - t[0]
        summary["stationary_gravity_checks"] = stationary
        summary["stopped_direction_drift"] = stopped_direction_drift(sequence, stationary, t[0])
        gt_delta = aligned["reference"][-1] - aligned["reference"][0]
        estimated_delta = aligned["initial_aligned"][-1] - aligned["initial_aligned"][0]
        summary["reference_endpoint_displacement_enu_m"] = gt_delta.tolist()
        summary["estimated_endpoint_displacement_enu_m"] = estimated_delta.tolist()
        summary["minimum_3d_endpoint_error_under_any_constant_initial_rotation_m"] = float(
            abs(np.linalg.norm(estimated_delta) - np.linalg.norm(gt_delta))
        )
        np.testing.assert_allclose(
            sum(summary["vertical_components"].values()) - gt_delta[2],
            summary["endpoint_enu_m"][2],
            atol=1e-8,
        )
        decomposition = kinematic_decomposition(
            knots, velocity, aligned["time"][0], aligned["time"][-1], tg, gt, yaw
        )
        np.testing.assert_allclose(
            decomposition["sum_xy_error_m"], summary["endpoint_enu_m"][:2], atol=1e-8, rtol=0
        )
        summary["kinematic_decomposition"] = decomposition
        course = aligned["course_error_deg"][aligned["course_valid"]]
        summary["heading_vs_course_proxy"] = {
            "rms_deg": m["travel_course_proxy_rmse_deg"],
            "mean_signed_deg": float(np.mean(course)),
            "warning": "Mounting/body-forward course proxy, not independent attitude truth",
        }
        blocks = []
        for event in json.loads(
            Path(f"results/20261117-msc-bridge-{label}-01/report.json").read_text()
        )["cases"]["inertial_bridge"]["intervals"]:
            if event["end"] - event["start"] < 8:
                continue
            clock = np.unique(
                np.r_[event["start"], tg[(tg > event["start"]) & (tg < event["end"])], event["end"]]
            )
            rp = np.column_stack([np.interp(clock, tg, c) for c in gt.T])
            ep = np.column_stack([np.interp(clock, t, c) for c in p.T])
            delta = Rotation.from_rotvec([0, 0, yaw]).apply(ep[-1] - ep[0]) - (rp[-1] - rp[0])
            length = np.linalg.norm(np.diff(rp[:, :2], axis=0), axis=1).sum()
            blocks.append(
                {
                    "start_s": event["start"] - t[0],
                    "end_s": event["end"] - t[0],
                    "reference_length_xy_m": float(length),
                    "error_xy_enu_m": delta[:2].tolist(),
                    "xy_error_m": float(np.linalg.norm(delta[:2])),
                    "xy_error_percent_of_local_length": float(
                        100 * np.linalg.norm(delta[:2]) / length
                    ),
                }
            )
        summary["major_weak_blocks"] = blocks
        result["current"][label] = summary
        result["inputs"][str(root / "spatial_support.npz")] = sha256(root / "spatial_support.npz")
        result["inputs"][str(sequence / "4_NAVIGATION/RTK_GPS.txt")] = sha256(
            sequence / "4_NAVIGATION/RTK_GPS.txt"
        )
        for source in [
            root / "candidates.npz",
            sequence / "4_NAVIGATION/IMU.txt",
            Path(f"results/20261117-msc-recovery-{label}-01/cascade.npz"),
            Path(f"results/20261117-msc-offline-{label}-01/report.json"),
        ]:
            result["inputs"][str(source)] = sha256(source)

        np.savez_compressed(args.output / f"{label}_evaluation.npz", **aligned)
        axes[index, 0].plot(
            aligned["reference"][:, 0], aligned["reference"][:, 1], label="RTK reference"
        )
        axes[index, 0].plot(
            aligned["initial_aligned"][:, 0],
            aligned["initial_aligned"][:, 1],
            label="current initial-yaw aligned",
        )
        axes[index, 0].axis("equal")
        axes[index, 0].set(title=label, xlabel="East (m)", ylabel="North (m)")
        axes[index, 0].legend()
        error = aligned["initial_aligned"] - aligned["reference"]
        for i, name in enumerate(["East", "North", "Up"]):
            axes[index, 1].plot(aligned["time"] - t[0], error[:, i], label=name)
        axes[index, 1].set(
            title=f"{label} signed errors", xlabel="Seconds after startup", ylabel="m"
        )
        axes[index, 1].legend()
        if label == "loop":
            histories.update(tg=tg, gt=gt, ir=ir, current=(t, p, bq), yaw=yaw)
    fig.tight_layout()
    fig.savefig(args.output / "current_errors.png", dpi=150)
    plt.close(fig)
    # Historical pre-cascade data is only the valid prefix, not a full Loop trajectory.
    models = {}
    oldroot = Path("results/20261117-msc-loop-supported-prefix-01")
    for name, file in [
        ("pre_cascade_5s", "control_5s_1s"),
        ("pre_cascade_20s", "full_prefix_20s_1s"),
    ]:
        with np.load(oldroot / f"{file}.npz") as z:
            models[name] = (z["time"], z["position"], z["quaternion_xyzw"])
        result["inputs"][str(oldroot / f"{file}.npz")] = sha256(oldroot / f"{file}.npz")
    with np.load("results/20261117-msc-recovery-loop-01/cascade.npz") as z:
        models["cascade"] = (z["time"], z["position"], z["quaternion_xyzw"])
    with np.load("results/20261117-msc-bridge-loop-01/quality_adaptive.npz") as z:
        models["quality_adaptive"] = (z["time"], z["position"], models["cascade"][2])
    models["current_spatial"] = histories["current"]
    oldt, oldp, oldq = models["pre_cascade_5s"]
    ct, cp, cq = models["cascade"]
    np.testing.assert_array_equal(oldt, ct[: len(oldt)])
    np.testing.assert_array_equal(oldp, cp[: len(oldt)])
    np.testing.assert_array_equal(oldq, cq[: len(oldt)])
    common_start = max(x[0][0] for x in models.values())
    common_end = min(x[0][-1] for x in models.values())
    common = oldt[(oldt >= common_start) & (oldt <= common_end)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    matched = {}
    for color_index, (name, (clock, position, quaternion)) in enumerate(models.items()):
        ids = np.searchsorted(clock, common)
        np.testing.assert_array_equal(clock[ids], common)
        m, aligned = evaluate_positions(
            common,
            position[ids],
            Rotation.from_quat(quaternion[ids]),
            histories["tg"],
            histories["gt"],
            histories["ir"][:3, :3] @ [0, 0, 1],
        )
        entry = error_summary(aligned)
        entry["first2s_reference_displacement_m"] = float(
            np.linalg.norm(
                aligned["reference"][np.searchsorted(common, common[0] + 2)]
                - aligned["reference"][0]
            )
        )
        matched[name] = entry
        axes[0].plot(aligned["initial_aligned"][:, 0], aligned["initial_aligned"][:, 1], label=name)
        e = aligned["initial_aligned"][-1] - aligned["reference"][-1]
        axes[1].quiver(
            0,
            0,
            e[0],
            e[1],
            angles="xy",
            scale_units="xy",
            scale=1,
            color=f"C{color_index}",
            label=name,
        )
        if name == "pre_cascade_5s":
            axes[0].plot(aligned["reference"][:, 0], aligned["reference"][:, 1], "k--", label="RTK")
    for ax in axes:
        ax.axis("equal")
        ax.legend(fontsize=7)
    axes[0].set(
        title="Matched moving-start prefix; same alignment procedure",
        xlabel="East (m)",
        ylabel="North (m)",
    )
    axes[1].set(
        title="Matched-prefix endpoint error vectors",
        xlabel="East error (m)",
        ylabel="North error (m)",
    )
    axes[1].set_xlim(-100, 100)
    axes[1].set_ylim(-100, 100)
    fig.tight_layout()
    fig.savefig(args.output / "historical_prefix.png", dpi=150)
    plt.close(fig)
    # Compare intrinsic old5/old20 paths after removing only their initial-frame rotation.
    a = models["pre_cascade_5s"]
    b = models["pre_cascade_20s"]
    ia = np.searchsorted(a[0], common)
    ib = np.searchsorted(b[0], common)
    rotation = Rotation.from_quat(a[2][ia[0]]) * Rotation.from_quat(b[2][ib[0]]).inv()
    pa = a[1][ia] - a[1][ia[0]]
    pb = rotation.apply(b[1][ib] - b[1][ib[0]])
    intrinsic = float(np.max(np.linalg.norm(pa - pb, axis=1)))
    result["history"] = {
        "scope": "same valid prefix; each initial2s moving-yaw fit, never whole-route scale fit",
        "pre_cascade_5s_equals_cascade_prefix_bitwise": True,
        "common_duration_s": float(common[-1] - common[0]),
        "old5_old20_max_difference_after_initial_rotation_m": intrinsic,
        "models": matched,
        "older_40s_gauge_warning": (
            "Historical >=40s comparison starts at a stop; first2s RTK displacement ~3mm; "
            "yaw gauge unobservable"
        ),
    }
    shutil.copyfile(Path(__file__), args.output / "source_snapshot.py")
    (args.output / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"current": result["current"], "history": result["history"]}, indent=2))


if __name__ == "__main__":
    main()
