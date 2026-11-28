"""Independent replay, missing-value poisoning and evaluation of every selected weak block."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from dsp_project.evaluation import evaluate_positions, horizontal_metrics
from dsp_project.gyro_calibration import integrate_gyro
from dsp_project.mscrad4r import geodetic_enu, load_export, load_raw_imu
from dsp_project.offline_velocity import integrate_linear, smooth_velocity, timestamp_weights
from dsp_project.velocity_bridge import bridge_velocity, lateral_regularization, temporal_confidence

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--offline", type=Path, required=True)
    parser.add_argument("--cascade", type=Path, required=True)
    parser.add_argument("--sequence", type=Path, required=True)
    args = parser.parse_args()
    root = args.experiment
    r = json.loads((root / "report.json").read_text())
    cfg = r["protocol"]
    prev = json.loads((args.offline / "report.json").read_text())
    yaw = prev["fixed_scoring_yaw_rad"]
    with np.load(root / "observations.npz") as z:
        t, v, a, c = z["time"], z["velocity"], z["integrated_acceleration"], z["confidence"]
    with np.load(root / "quality_features.npz") as z:
        features = z["features"]
    with np.load(args.offline / "observations.npz") as z:
        rt, y, accepted = z["radar_time"], z["world_velocity"], z["accepted"]
    with np.load(args.cascade / "cascade.npz") as z:
        it, baseq = z["time"], z["quaternion_xyzw"]
    with (args.cascade / "scan_status.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    recovered = np.array([row["original_converged"] != "True" for row in rows])
    ids = np.searchsorted(rt, t)
    assert accepted[ids].all()
    poison = y.copy()
    poison[~accepted] = 1e12
    np.testing.assert_array_equal(poison[ids], v)
    cc, e = temporal_confidence(
        t, poison[ids], a, features[ids, 0], features[ids, 1], recovered[ids], cfg["quality"], it[0]
    )
    np.testing.assert_array_equal(cc, c)
    ti, _, g = load_raw_imu(args.sequence / "4_NAVIGATION/IMU.txt")
    q = integrate_gyro(ti, g, np.zeros(3))
    start = np.searchsorted(ti, it[0])
    q = (Rotation.from_quat(baseq[0]) * q[start].inv()) * q
    qr = Slerp(ti - ti[0], q)(t - ti[0])
    omega = np.column_stack([np.interp(t, ti, x) for x in g.T])
    tg, fix = load_export(args.sequence / "4_NAVIGATION/RTK_GPS.txt", 6)
    reference = geodetic_enu(fix)
    ir = np.array(r["calibration"]["T_imu_radar"])
    rz = Rotation.from_rotvec([0, 0, yaw])
    replay = {}
    quality_base = None
    checked = 0
    blocks = {}
    heights = {}
    for method in cfg["methods"]:
        if method in [
            "moderate",
            "strong",
            "quality_moderate",
            "quality_strong",
            "quality_adaptive",
        ]:
            tau = 0.3 if "moderate" in method or method == "quality_adaptive" else 1.0
            w = timestamp_weights(rt)[ids] * (c if "quality" in method else 1)
            scale = (
                ((0.3 + 0.7 * (1 - (c[:-1] + c[1:]) / 2)) / tau) ** 2
                if method == "quality_adaptive"
                else None
            )
            vv, _ = smooth_velocity(
                t,
                poison[ids],
                w,
                tau_s=tau,
                order=1,
                loss="huber",
                derivative_scale=scale,
                **cfg["smoothing"],
            )
            if method == "quality_adaptive":
                quality_base = vv.copy()
        else:
            vv, _ = bridge_velocity(
                t, quality_base, a, c, cfg["bridge"], inertial=method != "linear_bridge"
            )
            if method == "inertial_lateral":
                lateral = dict(cfg["lateral"], measurement_std_m_s=cfg["smoothing"]["sigma_m_s"])
                vv = lateral_regularization(vv, qr, omega, c, lateral)
        with np.load(root / f"{method}.npz") as z:
            clock, position, saved = z["time"], z["position"], z["velocity"]
        np.testing.assert_array_equal(vv, saved)
        pp = integrate_linear(t, vv, clock)
        np.testing.assert_array_equal(pp, position)
        replay[method] = (clock, pp, vv)
        checked += 1
        metrics, aligned = evaluate_positions(
            clock,
            pp,
            Rotation.from_quat(baseq[: len(clock)]),
            tg,
            reference,
            ir[:3, :3] @ [0, 0, 1],
            initial_yaw_rad=yaw,
        )
        metrics.update(horizontal_metrics(aligned))
        for key in ["horizontal_rmse_m", "horizontal_endpoint_m", "horizontal_yaw_ate_m"]:
            np.testing.assert_allclose(
                metrics[key], r["cases"][method]["metrics"][key], rtol=0, atol=1e-12
            )
        heights[method] = float(
            np.sqrt(np.mean((aligned["initial_aligned"][:, 2] - aligned["reference"][:, 2]) ** 2))
        )
        blocks[method] = []
        for event in r["cases"]["inertial_bridge"]["intervals"]:
            left, right = event["start"], event["end"]
            if left < clock[0] or left < tg[0] + 0.5 or right > min(clock[-1], tg[-1] - 0.5):
                continue
            entry = {
                "start_s": left - clock[0],
                "end_s": right - clock[0],
                "duration_s": right - left,
                "short_bridge_status": event["status"],
            }
            for label, end in [
                ("block", right),
                ("recovery5s", min(right + 5, clock[-1], tg[-1] - 0.5)),
            ]:
                query = np.r_[left, clock[(clock > left) & (clock < end)], end]
                estimate = np.column_stack([np.interp(query, clock, x) for x in pp.T])
                ref = np.column_stack([np.interp(query, tg, x) for x in reference.T])
                error = rz.apply(estimate - estimate[0]) - (ref - ref[0])
                entry[label + "_xy_endpoint_m"] = float(np.linalg.norm(error[-1, :2]))
                entry[label + "_xy_rms_m"] = float(
                    np.sqrt(np.mean(np.sum(error[:, :2] ** 2, axis=1)))
                )
            blocks[method].append(entry)
    # The gain is predominantly reliability weighting, including numerically converged fits.
    flags = e["flags"]
    original_bad = int(np.sum(flags & ~recovered[ids]))
    result = {
        "replayed_paths_exact": checked,
        "missing_value_poison_invariance": True,
        "flagged_originally_converged": original_bad,
        "all_selected_block_metrics": blocks,
        "height_rms_m": heights,
    }
    chosen = r["cases"]["quality_adaptive"]["metrics"]
    strong = r["cases"]["strong"]["metrics"]
    moderate = r["cases"]["moderate"]["metrics"]
    result["ratios"] = {
        "candidate_xy_to_strong": chosen["horizontal_rmse_m"] / strong["horizontal_rmse_m"],
        "candidate_xy_to_moderate": chosen["horizontal_rmse_m"] / moderate["horizontal_rmse_m"],
        "candidate_1s_to_moderate": chosen["horizontal_increment_rmse_m"]["1"]
        / moderate["horizontal_increment_rmse_m"]["1"],
    }
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    axes[0].plot(
        t - clock[0],
        np.linalg.norm(v[:, :2], axis=1),
        color="gray",
        alpha=0.6,
        lw=0.6,
        label="raw accepted",
    )
    for name in ["strong", "quality_adaptive", "inertial_bridge"]:
        axes[0].plot(
            t - clock[0], np.linalg.norm(replay[name][2][:, :2], axis=1), lw=0.8, label=name
        )
    axes[1].plot(t - clock[0], c, label="measurement confidence")
    for event in r["cases"]["inertial_bridge"]["intervals"]:
        for ax in axes:
            ax.axvspan(event["start"] - clock[0], event["end"] - clock[0], color="red", alpha=0.08)
    axes[0].set(
        ylabel="XY speed (m/s)", title="Radar/IMU-selected weak intervals; no reference selection"
    )
    axes[1].set(ylabel="Engineering weight", xlabel="Seconds after initialization")
    for ax in axes:
        ax.legend()
    fig.tight_layout()
    fig.savefig(root / "reliability.png", dpi=150)
    plt.close(fig)
    out = root / "verification.json"
    if out.exists():
        raise ValueError("Refusing overwrite")
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        "Verified",
        root,
        checked,
        "fits/paths; originally converged flagged",
        original_bad,
        flush=True,
    )


if __name__ == "__main__":
    main()
