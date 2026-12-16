"""Render stage summaries, mean/frame RD maps, and all-frame point clouds."""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from plots.plot_pipeline_stage import STAGES, plot_stage
from plots.plot_range_doppler import plot_map


def plot_run(root, output, frame=215):
    if output.exists():
        raise FileExistsError(f"Choose a new plot directory: {output}")
    output.mkdir(parents=True)
    os.environ.setdefault("MPLCONFIGDIR", str(output / ".matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, Normalize

    for stage in STAGES:
        print(plot_stage(stage, root / stage, output / f"{stage}.png", frame=frame), flush=True)
    rd = root / "range_doppler"
    print(plot_map(rd, output / "range_doppler_mean_all.png", mean=True), flush=True)
    print(plot_map(rd, output / f"range_doppler_frame_{frame:06d}.png",
                   frame=frame, detections=True), flush=True)
    for stage in ("points_capon",):
        meta = json.loads((root / stage / "metadata.json").read_text())
        with (root / stage / "points.csv").open(newline="") as stream:
            rows = [(float(r["x_m"]), float(r["y_m"]), float(r["radial_velocity_m_s"]))
                    for r in csv.DictReader(stream)]
        fig, axes = plt.subplots(1, 2, figsize=(14, 7), layout="constrained")
        method = stage.removeprefix("points_").capitalize()
        if rows:
            x, y, velocity = np.asarray(rows).T
            if not np.isfinite([x, y, velocity]).all():
                raise ValueError(f"Nonfinite points in {stage}")
            limit = max(float(np.max(np.abs(velocity))), 1e-9)
            scatter = axes[0].scatter(y, x, c=velocity, s=1.2, alpha=.25,
                                      linewidths=0, cmap="coolwarm",
                                      norm=Normalize(-limit, limit), rasterized=True)
            # Use an opaque colorbar for a legible velocity scale.
            fig.colorbar(plt.cm.ScalarMappable(norm=scatter.norm, cmap=scatter.cmap),
                         ax=axes[0], label="Reported radial velocity (m/s)", shrink=.65)
            density = axes[1].hexbin(y, x, gridsize=180, mincnt=1,
                                     cmap="viridis", norm=LogNorm(), linewidths=0)
            fig.colorbar(density, ax=axes[1], label="Points per spatial bin (log scale)", shrink=.65)
        else:
            for ax in axes:
                ax.text(.5, .5, "No detections", transform=ax.transAxes, ha="center")
        for ax, title in zip(axes, ("All detections", "Spatial detection density")):
            ax.set(xlabel="Left y (m)", ylabel="Forward x (m)", title=title)
            ax.set_aspect("equal", adjustable="box")
            ax.grid(alpha=.2)
        fig.suptitle(f"{method} · {len(rows):,} points · {meta['frames']:,} frames")
        fig.supxlabel("Radar-frame overlay without ego-motion alignment; approach/recede sign unvalidated.", fontsize=9)
        target = output / f"{stage}_all_frames.png"
        fig.savefig(target, dpi=180)
        plt.close(fig)
        print(target, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frame", type=int, default=215)
    args = parser.parse_args()
    plot_run(args.input, args.output, args.frame)
