"""Process ProcessRawData NPZ frames one at a time; retain complex range cubes."""
import argparse
from itertools import islice
import json
from pathlib import Path
import numpy as np
from .range_fft import compute_range_fft, range_axes, window_coefficients


def process_directory(input_dir: Path, output_dir: Path, *, max_frames: int = 300, window: str = "none", n_fft: int | None = None, remove_sample_mean: bool = False) -> dict:
    """
    Input:
        input_dir: complete decoded ADC export; output_dir: new export directory;
        max_frames: processing limit; window: taper; n_fft: optional padded
        length; remove_sample_mean: fast-time mean removal.

    Compute windowed fast-time FFTs one frame at a time and write
    complex frame arrays, range axes and required stage metadata.

    Output:
        Dictionary of exported range cubes metadata.
    """
    if max_frames <= 0:
        raise ValueError("max_frames must be positive")
    metadata = json.loads((input_dir / "metadata.json").read_text())
    if metadata.get("axes") != ["loop", "tx", "rx", "sample"]:
        raise ValueError("Input metadata must declare loop, TX, RX, sample axes")
    shape = tuple(metadata["shape"])
    if len(shape) != 4 or min(shape) < 1 or shape[-1] != metadata["adc_samples"]:
        raise ValueError("Invalid ADC shape in metadata")
    paths = sorted(input_dir.glob("frame_*.npz"))
    if not paths:
        raise ValueError("No frame_*.npz input files")
    if len(paths) != metadata["frames"]:
        raise ValueError("Frame count differs from metadata; input export may be incomplete")
    samples = shape[-1]
    n_fft = samples if n_fft is None else n_fft
    axes = range_axes(samples, n_fft, metadata["sample_rate_hz"], metadata["slope_hz_per_s"])
    coefficients = window_coefficients(samples, window)
    output_dir.mkdir(parents=True, exist_ok=False)
    count, first_timestamp, previous = 0, None, None
    accumulated = np.zeros(n_fft, dtype=np.float64)
    for path in islice(paths, max_frames):
        with np.load(path, allow_pickle=False) as frame:
            adc, ts = frame["adc"], frame["timestamp_ns"]
            if adc.shape != shape or adc.dtype != np.complex64:
                raise ValueError(f"Unexpected ADC shape/dtype in {path}")
            if ts.shape != () or ts.dtype != np.int64:
                raise ValueError(f"Expected scalar int64 timestamp in {path}")
            timestamp = int(ts)
            if previous is not None and timestamp <= previous:
                raise ValueError(f"Non-increasing timestamp in {path}")
            cube = compute_range_fft(adc, n_fft=n_fft, window=window,
                                     remove_sample_mean=remove_sample_mean)
        with (output_dir / path.name).open("xb") as stream:
            np.savez_compressed(stream, range_fft=cube, timestamp_ns=np.int64(timestamp))
        accumulated += np.mean(np.abs(cube.astype(np.complex128)) ** 2, axis=(0, 1, 2))
        first_timestamp = timestamp if first_timestamp is None else first_timestamp
        previous = timestamp
        count += 1
    with (output_dir / "range_axis.npz").open("xb") as stream:
        np.savez_compressed(stream, **axes, mean_range_power=accumulated / count, window_coefficients=coefficients)
    output_metadata = {
        "input_directory": str(input_dir.resolve()), "input_metadata": metadata,
        "processing": "range FFT only", "axes": ["loop", "tx", "rx", "range_bin"],
        "shape": [*shape[:-1], n_fft], "dtype": "complex64", "frames": count,
        "first_timestamp_ns": first_timestamp, "last_timestamp_ns": previous,
        "timestamp_source": metadata["timestamp_source"], "n_fft": n_fft,
        "window": window, "window_convention": "symmetric; none means rectangular",
        "window_coherent_gain": float(coefficients.mean()),
        "normalization": "none (forward FFT sum); no window gain correction",
        "fftshift": False,
        "remove_sample_mean": remove_sample_mean,
        "range_convention": "full complex-1x unsigned IF: r[k]=c*k*fs/(2*slope*n_fft)",
        **{k: v for k, v in axes.items() if np.isscalar(v)},
    }
    (output_dir / "metadata.json").write_text(json.dumps(output_metadata, indent=2) + "\n")
    return output_metadata

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Decoded ADC directory with metadata.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--n-fft", type=int, help="Default: ADC sample count; larger enables zero padding")
    parser.add_argument("--window", choices=["none", "hann", "hamming"], default="hann")
    parser.add_argument("--remove-sample-mean", action="store_true",
                        help="Subtract each chirp/TX/RX complex sample mean before windowing")
    return parser.parse_args()
def main():
    """
    Input:
        Command-line arguments from the current process.

    Parse stage options and export range cubes to the requested directory.
    """
    args = parse_args()
    output_metadata = process_directory(args.input, args.output, max_frames=args.max_frames,
                               n_fft=args.n_fft, window=args.window,
                               remove_sample_mean=args.remove_sample_mean)


if __name__ == "__main__":
    main()
