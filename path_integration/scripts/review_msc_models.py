"""Review persisted MSC comparisons: gating failures, readable plots and outage proxies."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
from scipy.spatial.transform import Rotation

from dsp_project.audit import sha256
from dsp_project.evaluation import evaluate_positions
from dsp_project.mscrad4r import geodetic_enu, load_export, load_raw_imu

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    report = json.loads((args.run / "report.json").read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    sources = [
        Path(__file__),
        Path("src/dsp_project/evaluation.py"),
        Path("src/dsp_project/mscrad4r.py"),
    ]
    (args.output / "provenance.json").write_text(
        json.dumps(
            {
                "input_report_sha256": sha256(args.run / "report.json"),
                "source_sha256": {str(p): sha256(p) for p in sources},
                "purpose": "Read-only review of persisted estimates; no model fitting or retuning",
            },
            indent=2,
        )
        + "\n"
    )
    root = Path(report["environment"]["storage"]["path"])
    rt, _ = load_export(root / "3_RADAR/timestamp_radar.txt", 3)
    gt_time, fix = load_export(root / "4_NAVIGATION/RTK_GPS.txt", 6)
    gt = geodetic_enu(fix)
    forward = np.array(report["calibration"]["T_imu_radar"])[:3, :3] @ np.array([0.0, 0, 1])
    diagnostics = {}
    outages = {}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
    selected = ["cauchy", "compensated", "eskf_snail_all10", "eskf_snail_accel30", "radar_icp"]
    for name in selected:
        with np.load(args.run / f"{name}.npz") as z:
            _, aligned = evaluate_positions(
                z["time"],
                z["position"],
                Rotation.from_quat(z["quaternion_xyzw"]),
                gt_time,
                gt,
                forward,
            )
        p = aligned["initial_aligned"]
        reference = aligned["reference"]
        clock = aligned["time"] - aligned["time"][0]
        axes[0].plot(p[:, 0] - reference[0, 0], p[:, 1] - reference[0, 1], label=name)
        axes[1].plot(clock, p[:, 2] - reference[:, 2], label=name)
        axes[2].plot(clock, np.linalg.norm(p[:, :2] - reference[:, :2], axis=1), label=name)
    axes[0].plot(
        reference[:, 0] - reference[0, 0],
        reference[:, 1] - reference[0, 1],
        "k--",
        label="RTK antenna proxy",
    )
    axes[0].set(xlabel="East (m)", ylabel="North (m)")
    axes[0].axis("equal")
    axes[0].legend(fontsize=7)
    axes[1].set(xlabel="Elapsed (s)", ylabel="Height error proxy (m)")
    axes[2].set(xlabel="Elapsed (s)", ylabel="Horizontal error proxy (m)")
    fig.suptitle("Common radar/raw-IMU moving bootstrap; initial-2-s yaw alignment, no scale")
    fig.savefig(args.output / "comparison.png", dpi=150)
    fig, axis = plt.subplots(figsize=(9, 4), layout="constrained")
    for name in ["cauchy", "compensated", "imu_propagation", "eskf_snail_all1", "eskf_kalibr_all1"]:
        with np.load(args.run / f"{name}.npz") as z:
            _, aligned = evaluate_positions(
                z["time"],
                z["position"],
                Rotation.from_quat(z["quaternion_xyzw"]),
                gt_time,
                gt,
                forward,
            )
        err = np.linalg.norm(aligned["initial_aligned"] - aligned["reference"], axis=1)
        axis.semilogy(aligned["time"] - aligned["time"][0], np.maximum(err, 0.001), label=name)
    axis.set(
        xlabel="Elapsed (s)",
        ylabel="Position error proxy (m)",
        title="Divergent controls retained; log scale",
    )
    axis.legend()
    fig.savefig(args.output / "divergence.png", dpi=150)
    for name in [
        "eskf_snail_all1",
        "eskf_snail_all10",
        "eskf_snail_accel30",
        "eskf_snail_gyro30",
        "eskf_kalibr_all1",
    ]:
        with np.load(args.run / f"{name}.npz") as z:
            times = z["time"]
            accepted = z["update_accepted"]
            nis = z["update_nis"]
            pos = z["position"]
            updates = rt[(rt >= times[0]) & (rt <= times[-1])]
            assert len(updates) == len(accepted)
            bins = []
            for start in np.arange(times[0], times[-1], 10.0):
                mask = (updates >= start) & (updates < start + 10)
                bins.append(
                    {
                        "start_s": float(start - times[0]),
                        "accepted": int(accepted[mask].sum()),
                        "total": int(mask.sum()),
                    }
                )
            diagnostics[name] = {
                "accepted_fraction": float(accepted.mean()),
                "nis_p50_p95": np.percentile(nis, [50, 95]).tolist(),
                "maximum_position_step_m": float(
                    np.linalg.norm(np.diff(pos, axis=0), axis=1).max()
                ),
                "last_accepted_s": float(updates[accepted][-1] - times[0])
                if accepted.any()
                else None,
                "acceptance_by_10s": bins,
            }
    with (args.run / "velocity.csv").open() as f:
        rows = list(csv.DictReader(f))
    frames = {
        m: {
            "total": sum(x["method"] == m for x in rows),
            "nonconverged": sum(x["method"] == m and x["status"] != "ok" for x in rows),
        }
        for m in sorted({x["method"] for x in rows})
    }
    for name, c in report["cases"].items():
        if "outage" not in c or c["status"] != "ok":
            continue
        with np.load(args.run / f"{name}.npz") as z:
            _, aligned = evaluate_positions(
                z["time"],
                z["position"],
                Rotation.from_quat(z["quaternion_xyzw"]),
                gt_time,
                gt,
                forward,
            )
        time = aligned["time"]
        p = aligned["initial_aligned"]
        ref = aligned["reference"]

        def relative_error(a, b, time=time, p=p, ref=ref):
            def delta(points):
                return np.array([np.interp(b, time, x) - np.interp(a, time, x) for x in points.T])

            return float(np.linalg.norm(delta(p) - delta(ref)))

        start, end = c["outage"]["start"], c["outage"]["end"]
        outages[name] = {
            "method": c["method"],
            "duration_s": end - start,
            "outage_displacement_error_proxy_m": relative_error(start, end),
            "recovery_5s_displacement_error_proxy_m": relative_error(end, end + 5),
            **c["outage_metrics"],
            "age_supported_fraction": c["age_supported_fraction"],
        }
    ti, _, gyro = load_raw_imu(root / "4_NAVIGATION/IMU.txt")
    ir = np.array(report["calibration"]["T_imu_radar"])
    names = sorted(frames)
    method_rows = {name: [r for r in rows if r["method"] == name] for name in names}
    common = (rt >= report["initialization"]["end_unix_s"]) & (rt <= gt_time[-1] - 0.5)
    for name in names:
        common &= np.array([r["status"] == "ok" for r in method_rows[name]])
    query = rt[common]
    reference_v = np.column_stack(
        [np.interp(query + 0.5, gt_time, c) - np.interp(query - 0.5, gt_time, c) for c in gt.T]
    )
    omega = np.column_stack([np.interp(query, ti, c) for c in gyro.T])
    speed_proxy = {}
    for name in names:
        velocity = np.array([[float(r["v" + x]) for x in "xyz"] for r in method_rows[name]])[common]
        local = velocity @ ir[:3, :3].T - np.cross(omega, ir[:3, 3])
        error = np.linalg.norm(local, axis=1) - np.linalg.norm(reference_v, axis=1)
        speed_proxy[name] = {
            "common_frames": len(query),
            "rmse_m_s": float(np.sqrt(np.mean(error**2))),
            "mean_error_m_s": float(error.mean()),
        }
    summary = {
        "gating": diagnostics,
        "velocity_frame_status": frames,
        "speed_magnitude_rtk_proxy": speed_proxy,
        "outages": outages,
        "reference_caveat": (
            "RTK antenna position with unknown IMU offset/fix quality; no attitude GT"
        ),
        "baseline_age_policy": "2/5 s holding is diagnostic only; operational limit 0.6 s",
        "density_selection": "development sweep, no automatic promotion of best ATE",
    }
    (args.output / "diagnostics.json").write_text(json.dumps(summary, indent=2) + "\n")
    text = [
        "# MSC evaluation review",
        "",
        "Full nominal table: results/20261116-msc-models-01/summary.md. "
        "RTK is a position proxy with unknown antenna lever arm and fix quality. "
        "Moving initialization shares radar/raw IMU; initial biases are assumed zero. "
        "No independent attitude error or full pose RPE is available.",
        "",
        "## Radar-loss controls",
        "",
        "Means across two locations. Holding beyond age 0.6 s is a stress diagnostic; "
        "it is not operational availability. Recovery is displacement error over "
        "five seconds after return.",
        "",
        "| Method | Loss s | Outage displacement m | Recovery displacement m | "
        "Final deviation from unmasked m |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in ["cauchy", "compensated", "compensated_coast", "eskf_snail_all10"]:
        for duration in [0.5, 2.0, 5.0]:
            items = [
                x for x in outages.values() if x["method"] == method and x["duration_s"] == duration
            ]
            v = [
                np.mean([x[k] for x in items])
                for k in [
                    "outage_displacement_error_proxy_m",
                    "recovery_5s_displacement_error_proxy_m",
                    "final_deviation_from_unmasked_m",
                ]
            ]
            text.append(f"| {method} | {duration:g} | " + " | ".join(f"{x:.3f}" for x in v) + " |")
    (args.output / "summary.md").write_text("\n".join(text) + "\n")
    print(json.dumps(diagnostics, indent=2))


if __name__ == "__main__":
    main()
