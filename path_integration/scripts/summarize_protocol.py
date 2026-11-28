"""Summarize checked protocol runs without fitting or selecting estimator parameters."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from scipy.spatial.transform import Rotation

from dsp_project.evaluation import evaluate_trajectory
from dsp_project.protocol import evaluation_reference, load_inputs

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("densities", type=Path)
    parser.add_argument("coasting", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = [
        json.loads((p / "report.json").read_text())
        for p in [args.candidate, args.densities, args.coasting]
    ]
    args.output.mkdir(parents=True, exist_ok=False)
    rows = [
        "# Frozen development comparison",
        "",
        "All three recordings are development data. ATE uses one SE(3) fit without scale; "
        "endpoint/height/heading use initial-pose alignment. RPE uses exact 1/10 s intervals. "
        "Outage numbers are means over two fixed, input-selected locations per recording. "
        "Extended radar velocity holding is a stress control: the operational baseline stops "
        "once radar age exceeds 0.6 s. Availability fractions describe age support, not "
        "successful uninterrupted operation.",
        "",
        "| Recording | Method | ATE m | RPE 1/10 s m | Endpoint m | Final z m | Heading RMSE deg |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout="constrained")
    ofig, oaxes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    ofig.suptitle(
        "Radar-loss stress test: means over two locations\n"
        "Compensated uses extended velocity holding; operational radar-age limit is 0.6 s",
        fontsize=11,
    )
    for col, rec in enumerate(reports[0]["recordings"]):
        seq = Path(rec["sequence"]).parent.name
        old = next(Path(k).parent for k in rec["input_sha256"] if k.endswith("/report.json"))
        data = load_inputs(old, reports[0]["protocol"])
        gt, gr = evaluation_reference(data)
        nominal = ["radar_gyro", "compensated", "eskf_1", "eskf_10"]
        for method in nominal:
            m = rec["cases"][method]["metrics"]
            rows.append(
                f"| {seq} | {method} | {m['ate_se3_rmse_m']:.3f} | "
                f"{m['rpe']['1']['translation_rmse_m']:.3f}/"
                f"{m['rpe']['10']['translation_rmse_m']:.3f} | "
                f"{m['final_position_error_m']:.3f} | {m['final_vertical_error_m']:+.3f} | "
                f"{m['heading_rmse_deg']:.3f} |"
            )
            if method == "eskf_1":
                continue
            with np.load(args.candidate / seq / f"{method}.npz") as z:
                p, r = z["position"], Rotation.from_quat(z["quaternion_xyzw"])
            _, aligned = evaluate_trajectory(data["t"], p, r, gt, gr)
            local = data["t"] - data["t"][0]
            axes[0, col].plot(aligned[:, 0] - gt[0, 0], aligned[:, 1] - gt[0, 1], label=method)
            axes[1, col].plot(local, aligned[:, 2] - gt[:, 2], label=method)
        axes[0, col].plot(gt[:, 0] - gt[0, 0], gt[:, 1] - gt[0, 1], "k--", label="TLS reference")
        axes[0, col].set(
            title=seq, xlabel="World x displacement (m)", ylabel="World y displacement (m)"
        )
        axes[0, col].axis("equal")
        axes[1, col].set(xlabel="Time since initialization (s)", ylabel="Height error (m)")
        axes[0, col].legend(fontsize=8)
        axes[1, col].grid(alpha=0.3)
        coast = next(r for r in reports[2]["recordings"] if Path(r["sequence"]).parent.name == seq)
        methods = [("compensated", rec), ("eskf_10", rec), ("compensated_coast", coast)]
        for offset, (method, source) in enumerate(methods):
            vals = [
                np.mean(
                    [
                        source["cases"][f"drop{i}_{s:g}s_{method}"]["outage_metrics"][
                            "outage_displacement_error_m"
                        ]
                        for i in [0, 1]
                    ]
                )
                for s in [0.5, 2, 5]
            ]
            oaxes[col].bar(np.arange(3) + (offset - 1) * 0.25, vals, width=0.25, label=method)
        oaxes[col].set(
            title=seq,
            xticks=np.arange(3),
            xticklabels=["0.5", "2", "5"],
            xlabel="Masked radar duration (s)",
            ylabel="Outage displacement error (m)",
        )
        oaxes[col].legend(fontsize=8)
    fig.savefig(args.output / "trajectories.png", dpi=150)
    ofig.savefig(args.output / "outages.png", dpi=150)
    rows += [
        "",
        "## Dropout and coasting",
        "",
        "| Recording | Duration s | Method | Outage error m | Recovery 5 s error m | "
        "Final deviation from unmasked m |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for report in [reports[0], reports[2]]:
        for rec in report["recordings"]:
            for duration in [0.5, 2, 5]:
                methods = (
                    ["radar_gyro", "compensated", "eskf_10"]
                    if report is reports[0]
                    else ["compensated_coast"]
                )
                for method in methods:
                    values = [
                        rec["cases"][f"drop{i}_{duration:g}s_{method}"]["outage_metrics"]
                        for i in [0, 1]
                    ]
                    means = [
                        np.mean([v[k] for v in values])
                        for k in [
                            "outage_displacement_error_m",
                            "recovery_displacement_error_m",
                            "final_deviation_from_unmasked_m",
                        ]
                    ]
                    rows.append(
                        f"| {Path(rec['sequence']).parent.name} | {duration:g} | {method} | "
                        + " | ".join(f"{v:.3f}" for v in means)
                        + " |"
                    )
    rows += [
        "",
        "## ESKF development only",
        "",
        "All-density factors multiply standard-deviation densities, hence square in process "
        "variance. No variant is promoted by this development sweep.",
        "",
        "| Recording | Variant | ATE m | RPE 1 s m | Endpoint m | Heading RMSE deg |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for rec in reports[1]["recordings"]:
        for name, case in rec["cases"].items():
            m = case["metrics"]
            rows.append(
                f"| {Path(rec['sequence']).parent.name} | {name} | {m['ate_se3_rmse_m']:.3f} | "
                f"{m['rpe']['1']['translation_rmse_m']:.3f} | {m['final_position_error_m']:.3f} | "
                f"{m['heading_rmse_deg']:.3f} |"
            )
    (args.output / "summary.md").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
