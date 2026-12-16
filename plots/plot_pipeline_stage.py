"""Create a diagnostic summary figure for one saved pipeline stage."""
import argparse
import json
import os
from pathlib import Path

import numpy as np


STAGES = ("adc", "range_fft", "range_doppler", "points_capon")
DEFAULT_FRAME = 215


def _frame_path(input_dir: Path, frame: int) -> Path:
    if frame < 0:
        raise ValueError("Frame must be nonnegative")
    path = input_dir / f"frame_{frame:06d}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Frame {frame:06d} is not present in {input_dir}")
    return path


def _relative_db(power, dynamic_range_db=60.0):
    power = np.asarray(power, dtype=np.float64)
    if power.size == 0 or not np.isfinite(power).all() or np.any(power < 0):
        raise ValueError("Power must be a non-empty, finite, nonnegative array")
    peak = float(power.max())
    if peak <= 0:
        raise ValueError("Cannot convert an all-zero power array to relative dB")
    with np.errstate(divide="ignore"):
        db = 10 * np.log10(power / peak)
    return np.maximum(db, -dynamic_range_db)


def _heatmap(fig, ax, values, *, x=None, y=None, xlabel="", ylabel="", title="",
             colorbar_label="Absolute power (dB, pipeline units)", y_tick_labels=None):
    kwargs = {"origin": "lower", "aspect": "auto", "cmap": "magma",
              "vmin": float(np.min(values)), "vmax": float(np.max(values))}
    if x is not None and y is not None:
        kwargs["extent"] = [float(x[0]), float(x[-1]), float(y[0]), float(y[-1])]
    image = ax.imshow(values, **kwargs)
    fig.colorbar(image, ax=ax, label=colorbar_label)
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    if y_tick_labels is not None:
        labels = np.asarray(y_tick_labels)
        step = max(1, int(np.ceil(len(labels) / 18)))
        ticks = np.arange(0, len(labels), step)
        ax.set_yticks(ticks, [f"{labels[i]:.2f}" for i in ticks])


def _plot_adc(input_dir, fig, axes, frame):
    path = _frame_path(input_dir, frame)
    meta = json.loads((input_dir / "metadata.json").read_text())
    with np.load(path, allow_pickle=False) as data:
        adc = data["adc"].astype(np.complex128)
    power = np.mean(np.abs(adc) ** 2, axis=(1, 2))
    _heatmap(fig, axes[0], _relative_db(power),
             xlabel="ADC sample", ylabel="Chirp loop", title=f"Decoded ADC · {path.stem}",
             colorbar_label="Relative ADC power (dB; max=0)")
    channels = np.asarray(meta["mean_power_adc_units_squared_tx_rx"], dtype=float)
    _heatmap(fig, axes[1], _relative_db(channels),
             xlabel="RX index", ylabel="TX index",
             title=f"Channel power · {meta['frames']} frames",
             colorbar_label="Relative mean channel power (dB; max=0)")
    axes[1].set_xticks(np.arange(channels.shape[1]))
    axes[1].set_yticks(np.arange(channels.shape[0]))


def _plot_range_fft(input_dir, fig, axes, frame):
    path = _frame_path(input_dir, frame)
    with np.load(path, allow_pickle=False) as data:
        cube = data["range_fft"].astype(np.complex128)
    with np.load(input_dir / "range_axis.npz", allow_pickle=False) as data:
        ranges = data["range_m"].copy()
        mean_power = data["mean_range_power"].copy()
    frame_power = np.mean(np.abs(cube) ** 2, axis=(1, 2))
    _heatmap(fig, axes[0], _relative_db(frame_power), x=ranges,
             y=np.arange(frame_power.shape[0]), xlabel="Range (m)", ylabel="Chirp loop",
             title=f"Range FFT · {path.stem}", colorbar_label="Relative range power (dB; max=0)")
    profile_db = _relative_db(mean_power)
    axes[1].plot(ranges, profile_db, linewidth=1.2)
    axes[1].set(xlabel="Range (m)", ylabel="Relative mean range power (dB; max=0)",
                title="Mean range profile")
    axes[1].set_ylim(float(profile_db.min()) - 2, float(profile_db.max()) + 2)
    axes[1].grid(alpha=.25)


def _plot_range_doppler(input_dir, fig, axes, frame):
    path = _frame_path(input_dir, frame)
    with np.load(input_dir / "axes.npz", allow_pickle=False) as data:
        ranges = data["range_m"].copy()
        velocity = data["velocity_m_s"].copy()
        mean_power = data["mean_range_doppler_power"].copy()
    with np.load(path, allow_pickle=False) as data:
        frame_power = data["power"].copy()
        detections = data["detection_mask"].copy()
    order = np.argsort(velocity)
    velocity = velocity[order]
    mean_power = mean_power[:, order]
    frame_power = frame_power[:, order]
    detections = detections[:, order]
    label = "Relative Range–Doppler power (dB; max=0)"
    _heatmap(fig, axes[0], _relative_db(mean_power), x=velocity, y=ranges,
             xlabel="Radial velocity (m/s)", ylabel="Range (m)",
             title="Mean range–Doppler map", colorbar_label=label)
    _heatmap(fig, axes[1], _relative_db(frame_power), x=velocity, y=ranges,
             xlabel="Radial velocity (m/s)", ylabel="Range (m)",
             title=f"CFAR detections · {path.stem}", colorbar_label=label)
    rb, db = np.nonzero(detections)
    axes[1].scatter(velocity[db], ranges[rb], s=22, facecolors="none",
                    edgecolors="#23e5e8", linewidths=.7, label=f"CFAR ({len(rb)})")
    if len(rb):
        axes[1].legend(loc="upper right", fontsize=8)


def _plot_points(input_dir, fig, axes, stage, frame):
    path = _frame_path(input_dir, frame)
    with np.load(path, allow_pickle=False) as data:
        x = data["x_m"].copy()
        y = data["y_m"].copy()
        velocity = data["radial_velocity_m_s"].copy()
        spectra = data["angle_power"].astype(float)
        ranges = data["range_m"].copy()
    method = stage.removeprefix("points_").capitalize()
    if len(x):
        plotted = axes[0].scatter(y, x, c=velocity, s=32, alpha=.8,
                                  cmap="coolwarm", edgecolors="none")
        fig.colorbar(plotted, ax=axes[0], label="Radial velocity (m/s)")
    else:
        axes[0].text(.5, .5, "No CFAR points", ha="center", va="center",
                     transform=axes[0].transAxes)
    axes[0].set(xlabel="Left y (m)", ylabel="Forward x (m)",
                title=f"{method} point cloud · {path.stem} · {len(x)} points")
    axes[0].axis("equal")
    axes[0].grid(alpha=.2)

    if not len(spectra):
        axes[1].text(.5, .5, "No detections in selected frame", ha="center", va="center",
                     transform=axes[1].transAxes)
        axes[1].set(title=f"{method} angle spectra · {path.stem}")
        return
    with np.load(input_dir / "angle_axis.npz", allow_pickle=False) as data:
        angles = data["azimuth_deg"].copy()
    if len(spectra) > 200:
        keep = np.linspace(0, len(spectra) - 1, 200).astype(int)
        spectra, ranges = spectra[keep], ranges[keep]
    order = np.argsort(ranges)
    spectra, ranges = spectra[order], ranges[order]
    spectra /= np.maximum(spectra.max(axis=1, keepdims=True), np.finfo(float).tiny)
    spectrum_label = f"Per-detection relative {method} power (dB; max=0)"
    _heatmap(fig, axes[1], _relative_db(spectra), x=angles,
             y=np.arange(len(spectra)), xlabel="Azimuth (degrees)",
             ylabel="CA-CFAR detection range (m)", title=f"{method} spectra · {path.stem}",
             colorbar_label=spectrum_label, y_tick_labels=ranges)


def plot_stage(stage: str, input_dir: Path, output: Path, *, frame=DEFAULT_FRAME, dpi=160) -> Path:
    if stage not in STAGES:
        raise ValueError(f"Unknown stage {stage!r}; choose from {', '.join(STAGES)}")
    if output.exists():
        raise FileExistsError(f"Choose a new plot filename: {output}")
    if dpi <= 0:
        raise ValueError("DPI must be positive")
    input_dir = Path(input_dir)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(output.parent / ".matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), layout="constrained")
    try:
        if stage == "adc":
            _plot_adc(input_dir, fig, axes, frame)
        elif stage == "range_fft":
            _plot_range_fft(input_dir, fig, axes, frame)
        elif stage == "range_doppler":
            _plot_range_doppler(input_dir, fig, axes, frame)
        else:
            _plot_points(input_dir, fig, axes, stage, frame)
        fig.suptitle(f"Radar pipeline intermediate result: {stage.replace('_', ' ')}", fontsize=14)
        with output.open("xb") as stream:
            fig.savefig(stream, format=output.suffix.lstrip(".") or "png", dpi=dpi)
    finally:
        plt.close(fig)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frame", type=int, default=DEFAULT_FRAME,
                        help=f"Saved frame number to display (default: {DEFAULT_FRAME})")
    parser.add_argument("--dpi", type=int, default=160)
    args = parser.parse_args(argv)
    print(plot_stage(args.stage, args.input, args.output, frame=args.frame, dpi=args.dpi))


if __name__ == "__main__":
    main()
