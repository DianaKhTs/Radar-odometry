"""Stream saved RangeFFT frames into Doppler cubes and CA-CFAR detections."""
import argparse
from itertools import islice
import json
from pathlib import Path
import numpy as np
from .doppler import compute_doppler, doppler_axes
from .cfar import ca_cfar_2d


def process_directory(input_dir, output_dir, *, max_frames=300, n_fft=None, window="none", remove_clutter=False, training=(8, 4), guard=(2, 1), pfa=1e-4, looks=None, group_peaks=True,velocity_sign=1):
    """
    Input:
        input_dir: complete RangeFFT export; output_dir: new export directory;
        max_frames: processing limit; n_fft and window: Doppler FFT settings;
        remove_clutter: slow-time mean removal; training, guard, pfa, looks
        and group_peaks: CFAR settings; velocity_sign: reported velocity sign.

    Compute slow-time FFTs and linear channel power, apply 2-D CA-CFAR,
    and save complex cubes, detection arrays, axes and required metadata.

    Output:
        Dictionary of exported Doppler detections metadata.
    """
    meta = json.loads((input_dir / "metadata.json").read_text())
    if meta.get("axes") != ["loop", "tx", "rx", "range_bin"] or meta.get("fftshift") is not False:
        raise ValueError("Require unshifted RangeFFT input")
    shape = tuple(meta["shape"])
    cfg   = meta["input_metadata"]
    if len(shape) != 4 or shape[:3] != tuple(cfg["shape"][:3]):
        raise ValueError("Range cube dimensions disagree with acquisition metadata")
    
    n_fft = shape[0] if n_fft is None else n_fft
    axes = doppler_axes(cfg, n_fft)
    looks = shape[1] * shape[2] if looks is None else looks
    with np.load(input_dir / "range_axis.npz", allow_pickle=False) as data:
        ranges = data["range_m"].copy()
    if ranges.shape != (shape[-1],) or not np.isfinite(ranges).all():
        raise ValueError("Invalid range axis")
    paths = sorted(input_dir.glob("frame_*.npz"))
    if not paths or len(paths) != meta["frames"]:
        raise ValueError("No frames or incomplete RangeFFT export")
    output_dir.mkdir(parents=True, exist_ok=False)
    count, total_detections, first, previous, zero_peak_frames = 0, 0, None, None, 0
    mean_power = np.zeros((shape[-1], n_fft), dtype=np.float64)
    velocity = velocity_sign * axes["fft_velocity_m_s"]
    for path in islice(paths, max_frames):
        with np.load(path, allow_pickle=False) as frame:
            data, ts = frame["range_fft"], frame["timestamp_ns"]
            if data.shape != shape or data.dtype != np.complex64 or ts.shape != () or ts.dtype != np.int64:
                raise ValueError(f"Invalid range frame: {path}")
            timestamp = int(ts)
            if previous is not None and timestamp <= previous:
                raise ValueError("Non-increasing timestamps")
            cube, power = compute_doppler(data, n_fft=n_fft, window=window, remove_clutter=remove_clutter)
        mask, noise, threshold, valid, alpha = ca_cfar_2d(power, training=training, guard=guard, pfa=pfa, looks=looks, group_peaks=group_peaks)
        rb, db = np.nonzero(mask)
        with np.errstate(divide="ignore"):
            ratio_db = 10 * (np.log10(power[rb, db]) - np.log10(noise[rb, db]))
        # Total-power/noise ratio, not noise-subtracted target SNR.
        with (output_dir / path.name).open("xb") as stream:
            np.savez_compressed(stream, range_doppler=cube, power=power, noise=noise,
                                threshold=threshold, valid_cfar=valid, detection_mask=mask,
                                timestamp_ns=np.int64(timestamp), range_bin=rb, doppler_bin=db,
                                detection_range_m=ranges[rb],
                                detection_doppler_hz=axes["doppler_frequency_hz"][db],
                                detection_velocity_m_s=velocity[db],
                                detection_power=power[rb, db], detection_noise=noise[rb, db],
                                detection_power_to_noise_db=ratio_db)
        mean_power += power
        total_detections += len(rb)
        zero_peak_frames += int(np.argmax(power.sum(axis=0)) == n_fft // 2)
        first = timestamp if first is None else first
        previous = timestamp
        count += 1
    with (output_dir / "axes.npz").open("xb") as stream:
        np.savez_compressed(stream, **axes, range_m=ranges, velocity_m_s=velocity,
                            mean_range_doppler_power=mean_power / count)
    output_metadata = {
        "input_directory": str(input_dir.resolve()), "input_metadata": meta,
        "axes": ["range_bin", "doppler_bin", "tx", "rx"],
        "shape": [shape[-1], n_fft, shape[1], shape[2]], "dtype": "complex64",
        "frames": count, "first_timestamp_ns": first, "last_timestamp_ns": previous,
        "doppler_fftshift": True, "zero_doppler_index": n_fft // 2,
        "doppler_window": window, "normalization": "unnormalized FFT; no window gain correction",
        "remove_slow_time_mean": remove_clutter,
        "velocity_sign": velocity_sign,
        "velocity_convention": "velocity_sign * wavelength/2 * FFT frequency; physical approach/recede sign unvalidated",
        "alias_resolution": "none; velocities wrapped to one same-TX Nyquist interval",
        "tx_motion_phase_compensation": False,
        "carrier_convention": "start + slope*(ADC start + ADC duration/2)",
        "cfar": {"algorithm": "linear-power 2D CA-CFAR", "training_per_side": training,
                 "guard_per_side": guard, "pfa_nominal": pfa, "independent_gamma_looks": looks,
                 "threshold_factor": alpha, "range_edges": "skip full-stencil margin",
                 "doppler_edges": "wrap", "peak_grouping_3x3": group_peaks,
                 "assumptions": "independent equal-power channel noise and independent training cells"},
        "total_detections": total_detections, "frames_with_global_doppler_power_peak_at_zero": zero_peak_frames,
        **{k: v for k, v in axes.items() if np.isscalar(v)},
    }
    (output_dir / "metadata.json").write_text(json.dumps(output_metadata, indent=2) + "\n")
    return output_metadata

def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-frames", type=int)
    p.add_argument("--n-fft", type=int)
    p.add_argument("--window", choices=["none", "hann", "hamming"], default="none")
    p.add_argument("--remove-clutter", action="store_true")
    p.add_argument("--training", type=int, nargs=2, default=(8, 4), metavar=("RANGE", "DOPPLER"))
    p.add_argument("--guard", type=int, nargs=2, default=(2, 1), metavar=("RANGE", "DOPPLER"))
    p.add_argument("--pfa", type=float, default=1e-4)
    p.add_argument("--looks", type=int, help="Independent gamma looks; default TX*RX, use 1 for conservative exponential model")
    p.add_argument("--no-peak-grouping", action="store_true")
    p.add_argument("--velocity-sign", type=int, choices=[-1, 1], default=1)
    return p.parse_args()

def main():
    """
    Input:
        Command-line arguments from the current process.

    Parse stage options and export Doppler detections to the requested directory.
    """
    a = parse_args()
    output_metadata = process_directory(a.input, a.output, max_frames=a.max_frames, n_fft=a.n_fft,
                               window=a.window, remove_clutter=a.remove_clutter,
                               training=tuple(a.training), guard=tuple(a.guard), pfa=a.pfa,
                               looks=a.looks, group_peaks=not a.no_peak_grouping,
                               velocity_sign=a.velocity_sign)


if __name__ == "__main__":
    main()
