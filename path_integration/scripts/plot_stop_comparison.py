"""Plot matched stop-update metrics from two saved fusion runs (evaluation only)."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    methods = {
        "radar_gyro": "Radar–gyro",
        "eskf": "ESKF",
        "eskf_zupt": "ESKF + zero velocity",
        "eskf_zaru": "ESKF + zero rate",
        "eskf_stop_both": "ESKF + both",
        "eskf_process_noise_10": "ESKF, noise densities ×10",
        "eskf_stop_both_noise10": "ESKF + both, densities ×10",
    }
    colors = ["0.45", "#d55e00", "#e69f00", "#56b4e9", "#0072b2", "#009e73", "#cc79a7"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    for row, run in enumerate(args.runs):
        report = json.loads((run / "report.json").read_text())
        date = Path(report["environment"]["storage"]["path"]).parent.name
        for col, (metric, title) in enumerate(
            [
                ("ate_se3_rmse_m", "ATE RMSE, no-scale SE(3) alignment"),
                ("final_position_error_m", "Endpoint error, initial-pose alignment"),
            ]
        ):
            values = [report["methods"][m][metric] for m in methods]
            ax = axes[row, col]
            bars = ax.barh(np.arange(len(methods)), values, color=colors)
            ax.set_yticks(np.arange(len(methods)), methods.values(), fontsize=9)
            ax.invert_yaxis()
            ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
            ax.set(xlabel="Error [m]", xlim=(0, max(values) * 1.2))
            ax.set_title(f"{date}\n{title}", fontsize=10)
            ax.grid(axis="x", alpha=0.2)
            ax.set_axisbelow(True)
    fig.suptitle("Matched revised initialization; development recordings, not an untouched test")
    fig.savefig(args.output, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
