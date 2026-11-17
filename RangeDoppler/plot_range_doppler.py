"""Plot a saved frame or the mean Range–Doppler map as a PNG/PDF/SVG."""
import argparse
import json
from pathlib import Path
import numpy as np


def plot_map(input_dir: Path, output: Path, *, frame=0, mean=False,
             detections=False, range_limits=None, velocity_limits=None,
             dynamic_range_db=60., dpi=180):
    if not np.isfinite(dynamic_range_db) or dynamic_range_db <= 0 or dpi <= 0:
        raise ValueError("Dynamic range and DPI must be positive")
    if output.exists():
        raise FileExistsError(f"Choose a new plot filename: {output}")
    if mean and detections:
        raise ValueError("CFAR overlay is available for individual frames only")
    meta = json.loads((input_dir / "metadata.json").read_text())
    with np.load(input_dir / "axes.npz", allow_pickle=False) as axes:
        ranges, velocity = axes["range_m"], axes["velocity_m_s"]
        if mean:
            power = axes["mean_range_doppler_power"]
    mask = None
    if mean:
        title = f"Mean Range–Doppler power · {meta['frames']} frames"
    else:
        path = input_dir / f"frame_{frame:06d}.npz"
        with np.load(path, allow_pickle=False) as data:
            power = data["power"]
            timestamp = int(data["timestamp_ns"])
            if detections:
                mask = data["detection_mask"]
        title = f"Range–Doppler power · frame {frame:06d}"
    if power.shape != (ranges.size, velocity.size) or not np.isfinite(power).all() or np.any(power < 0):
        raise ValueError("Invalid power map or axis dimensions")
    if mask is not None and mask.shape != power.shape:
        raise ValueError("Invalid detection mask dimensions")
    # A velocity-sign override can reverse the saved axis; sort coordinates and
    # all columns together so the plot always reads increasing left to right.
    order = np.argsort(velocity)
    velocity, power = velocity[order], power[:, order]
    if mask is not None:
        mask = mask[:, order]

    def selection(axis, limits):
        if not np.isfinite(axis).all() or axis.size < 2 or not np.all(np.diff(axis) > 0):
            raise ValueError("Plot coordinates must be finite and strictly increasing")
        if limits is None:
            return np.ones(axis.size, dtype=bool)
        if not np.isfinite(limits).all() or limits[0] >= limits[1]:
            raise ValueError("Limits require finite MIN < MAX")
        selected = (axis >= limits[0]) & (axis <= limits[1])
        if selected.sum() < 2:
            raise ValueError("Limits must select at least two bins")
        return selected

    ri, vi = selection(ranges, range_limits), selection(velocity, velocity_limits)
    power = power[np.ix_(ri, vi)]
    ranges, velocity = ranges[ri], velocity[vi]
    peak = float(power.max())
    if peak <= 0:
        raise ValueError("Cannot plot relative dB for an all-zero map")
    with np.errstate(divide="ignore"):
        db = 10 * (np.log10(power) - np.log10(peak))
    db = np.maximum(db, -dynamic_range_db)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    image = ax.pcolormesh(velocity, ranges, db, shading="nearest", cmap="magma",
                          vmin=-dynamic_range_db, vmax=0, rasterized=True)
    fig.colorbar(image, ax=ax, label="Power (dB relative to maximum in plotted region)")
    ax.axvline(0, color="white", alpha=.4, linewidth=.8, linestyle="--")
    if mask is not None:
        rb, vb = np.nonzero(mask[np.ix_(ri, vi)])
        ax.scatter(velocity[vb], ranges[rb], s=28, facecolors="none",
                   edgecolors="#42e8ed", linewidths=.8, label=f"CFAR peaks ({len(rb)})")
        ax.legend(loc="upper right", fontsize=8)
    ax.set(xlabel="Reported radial velocity (m/s)", ylabel="Range (m)", title=title)
    ax.set_ylim(bottom=max(0, ax.get_ylim()[0]))
    footer = "Velocity sign follows saved FFT convention; approach/recede sign unvalidated."
    if not mean:
        footer += f"\nBag timestamp: {timestamp} ns"
    fig.supxlabel(footer, fontsize=8)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        # Exclusive creation also prevents accidental replacement of old figures.
        with output.open("xb") as stream:
            fig.savefig(stream, format=output.suffix.lstrip(".") or "png", dpi=dpi)
    finally:
        plt.close(fig)
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="RangeDoppler output directory")
    choice = p.add_mutually_exclusive_group()
    choice.add_argument("--frame", type=int, default=0, help="Saved frame ID, default 0")
    choice.add_argument("--mean", action="store_true")
    p.add_argument("--detections", action="store_true", help="Overlay saved CFAR peaks")
    p.add_argument("--range-limits", type=float, nargs=2, metavar=("MIN", "MAX"))
    p.add_argument("--velocity-limits", type=float, nargs=2, metavar=("MIN", "MAX"))
    p.add_argument("--dynamic-range-db", type=float, default=60.)
    p.add_argument("--dpi", type=int, default=180)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    print(plot_map(a.input, a.output, frame=a.frame, mean=a.mean, detections=a.detections,
                   range_limits=a.range_limits, velocity_limits=a.velocity_limits,
                   dynamic_range_db=a.dynamic_range_db, dpi=a.dpi))


if __name__ == "__main__":
    main()
