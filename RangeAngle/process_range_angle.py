"""Detected-cell loaded Capon azimuth, one output NPZ per frame."""
import argparse
import csv
from itertools import islice
import json
from pathlib import Path
import numpy as np
from .beamforming import load_array, compensate_tx, steering_vectors, polar_to_xy
from .mvdr import reconstruct_slow_time, training_snapshots, capon, CovarianceError

DEFAULT_ARRAY = Path(__file__).resolve().parents[1] / "dataset_metadata/iwr1443_nominal.json" # antenna positions and geometry for angle estimation


def process_directory(input_dir, output_dir, *, array_path=DEFAULT_ARRAY,
                      max_frames=300, angle_min=-60., angle_max=60., angle_step=.5,
                      alias_order=0, method="capon",
                      capon_block_length=4, diagonal_loading=.01, max_condition=1e8):
    """
    Input:
        input_dir: complete RangeDoppler export; output_dir: new export directory;
        max_frames: processing limit; array_path: geometry/calibration JSON;
        angle_min, angle_max and angle_step: azimuth grid; alias_order:
        assumed Doppler ambiguity; method: capon; capon_block_length,
        diagonal_loading and max_condition: training and covariance settings.

    Reconstruct slow time, form training snapshots and estimate azimuth
    with loaded Capon for each detected cell. Export valid points and
    record failed detection bins/reasons without an estimator fallback.

    Output:
        Dictionary of exported planar points metadata.
    """
    if method not in ("capon",):
        raise ValueError("method must be capon")
    if not np.isfinite([diagonal_loading, max_condition]).all() or diagonal_loading <= 0 or max_condition <= 1:
        raise ValueError("Require diagonal_loading > 0 and max_condition > 1")
    if (max_frames is not None and max_frames < 1) or not np.isfinite([angle_min, angle_max, angle_step]).all() or not -90 < angle_min < angle_max < 90 or angle_step <= 0:
        raise ValueError("Invalid frame limit or angle grid")
    intervals = (angle_max - angle_min) / angle_step
    if not np.isclose(intervals, round(intervals)) or intervals > 10000:
        raise ValueError("Angle span must be divisible by step (max 10001 bins)")
    if not isinstance(alias_order, int):
        raise ValueError("Alias order must be integer")
    angles = np.linspace(angle_min, angle_max, round(intervals) + 1)
    meta = json.loads((input_dir / "metadata.json").read_text())
    if meta["axes"] != ["range_bin", "doppler_bin", "tx", "rx"] or not meta["doppler_fftshift"]:
        raise ValueError("Require shifted RangeDoppler output")
    if meta.get("tx_motion_phase_compensation"):
        raise ValueError("Input already TX-compensated")
    cfg = meta["input_metadata"]["input_metadata"]
    if not isinstance(capon_block_length, int) or capon_block_length < 1 or cfg["loops"] % capon_block_length:
        raise ValueError("Capon block length must divide acquisition loops")
    
    doppler_window = meta.get("doppler_window", "none")
    shape = tuple(meta["shape"])
    if shape[2:] != (len(cfg["tx_ids"]), len(cfg["rx_ids"])):
        raise ValueError("Input dimensions differ from capture TX/RX ordering")
    
    wavelength = float(meta["wavelength_m"])
    model, positions, correction = load_array(array_path, cfg, wavelength)
    steering = steering_vectors(angles, positions, wavelength, model["spatial_phase_sign"])
    offsets = np.asarray(cfg["tx_offsets_s"], float)
    if offsets.shape != (shape[2],) or not np.isfinite(offsets).all():
        raise ValueError("Invalid TX offsets")
    with np.load(input_dir / "axes.npz", allow_pickle=False) as a:
        ranges, frequencies = a["range_m"].copy(), a["doppler_frequency_hz"].copy()
    if ranges.shape != (shape[0],) or frequencies.shape != (shape[1],):
        raise ValueError("Input axis dimensions differ")
    frequencies += alias_order / float(meta["same_tx_interval_s"])
    paths = sorted(input_dir.glob("frame_*.npz"))
    if not paths or len(paths) != meta["frames"]:
        raise ValueError("Missing frames or incomplete input export")
    output_dir.mkdir(parents=True, exist_ok=False)
    columns = ["timestamp_ns", "range_bin", "doppler_bin", "range_m", "azimuth_deg",
               "radial_velocity_m_s", "x_m", "y_m", "power_to_noise_db", "coherence", "angle_at_search_edge",
               "angle_method", "capon_loaded_condition"]
    count, total, first, previous, failures = 0, 0, None, None, 0
    with (output_dir / "points.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for path in islice(paths, max_frames):
            with np.load(path, allow_pickle=False) as f:
                cube, mask, ts = f["range_doppler"], f["detection_mask"], f["timestamp_ns"]
                if cube.shape != shape or mask.shape != shape[:2] or mask.dtype != bool or ts.shape != () or ts.dtype != np.int64:
                    raise ValueError(f"Invalid input frame: {path}")
                timestamp = int(ts)
                if previous is not None and timestamp <= previous:
                    raise ValueError("Non-increasing timestamps")
                rb, db = np.nonzero(mask)
                samples = cube[rb, db].astype(np.complex128) * correction
                fd = frequencies[db]
                #phase shift to compensate for TX motion
                samples = compensate_tx(samples, fd, offsets)
                power = np.full((len(rb), len(angles)), np.nan)
                used = np.full(len(rb), "capon", dtype="U8")
                reasons = np.full(len(rb), "", dtype="U160")
                raw_condition = np.full(len(rb), np.nan)
                loaded_condition = np.full(len(rb), np.nan)
                ranks = np.full(len(rb), -1, dtype=np.int32)
                snapshots_count = np.zeros(len(rb), dtype=np.int32)
                effective_count = np.zeros(len(rb))
                if len(rb):
                    slow_time = reconstruct_slow_time(cube, cfg["loops"])
                    for i, range_bin in enumerate(rb):
                        try:
                            snapshots, effective = training_snapshots(
                                slow_time[range_bin], fd[i], meta["same_tx_interval_s"], offsets,
                                correction, block_length=capon_block_length, window=doppler_window)
                            snapshots_count[i], effective_count[i] = len(snapshots), effective
                            spectrum, diagnostics = capon(snapshots, steering,
                                diagonal_loading=diagonal_loading, max_condition=max_condition,
                                effective_snapshots=effective)
                            power[i] = spectrum
                            used[i] = "capon"
                            raw_condition[i] = diagnostics["raw_condition"]
                            loaded_condition[i] = diagnostics["loaded_condition"]
                            ranks[i] = diagnostics["covariance_rank"]
                        except CovarianceError as exc:
                            reasons[i] = str(exc)
                            failures += 1
                valid = np.isfinite(power).all(axis=1)
                failed_rb, failed_db = rb[~valid].copy(), db[~valid].copy()
                failure_reasons = reasons[~valid].copy()
                rb, db, fd, samples = rb[valid], db[valid], fd[valid], samples[valid]
                power, used = power[valid], used[valid]
                raw_condition, loaded_condition = raw_condition[valid], loaded_condition[valid]
                ranks, snapshots_count, effective_count = ranks[valid], snapshots_count[valid], effective_count[valid]
                peak = np.argmax(power, axis=1)
                theta = angles[peak]
                # Normalized channel agreement at the estimated angle, without a scan.
                flattened = samples.reshape(len(rb), steering.shape[1])
                projection = np.abs(np.sum(flattened * steering[peak].conj(), axis=1)) ** 2
                energy = steering.shape[1] * np.sum(np.abs(flattened) ** 2, axis=1)
                quality = np.clip(np.divide(projection, energy, out=np.zeros_like(projection), where=energy > 0), 0, 1)
                edge = (peak == 0) | (peak == len(angles) - 1)
                x, y = polar_to_xy(ranges[rb], theta)
                velocity = int(meta["velocity_sign"]) * wavelength * fd / 2
                noise = f["noise"][rb, db].copy()
                detection_power = f["power"][rb, db].copy()
                with np.errstate(divide="ignore"):
                    ratio = 10 * (np.log10(detection_power) - np.log10(noise))
            with (output_dir / path.name).open("xb") as out:
                np.savez_compressed(out, timestamp_ns=np.int64(timestamp), range_bin=rb,
                                    doppler_bin=db, range_m=ranges[rb], azimuth_deg=theta,
                                    radial_velocity_m_s=velocity, doppler_frequency_hz=fd,
                                    x_m=x, y_m=y, detection_power=detection_power, noise=noise,
                                    power_to_noise_db=ratio, coherence=quality,
                                    angle_at_search_edge=edge,
                                    angle_power=power.astype(np.float32),
                                    angle_method=used,
                                    failed_range_bin=failed_rb, failed_doppler_bin=failed_db,
                                    capon_failure_reason=failure_reasons, capon_raw_condition=raw_condition,
                                    capon_loaded_condition=loaded_condition, capon_covariance_rank=ranks,
                                    capon_snapshot_count=snapshots_count, capon_effective_snapshot_count=effective_count,
                                    corrected_channel_samples=samples.astype(np.complex64))
            for i in range(len(rb)):
                writer.writerow([timestamp, int(rb[i]), int(db[i]), ranges[rb[i]], theta[i],
                                 velocity[i], x[i], y[i], ratio[i], quality[i], bool(edge[i]),
                                 used[i], loaded_condition[i]])
            count += 1
            total += len(rb)
            first = timestamp if first is None else first
            previous = timestamp
    with (output_dir / "angle_axis.npz").open("xb") as out:
        np.savez_compressed(out, azimuth_deg=angles, virtual_lateral_positions_m=positions)
    output_metadata = {"input_directory": str(input_dir.resolve()), "input_metadata": meta,
              "array_model": model, "array_config_source": str(array_path.resolve()),
              "method": method, "angle_peak_rule": "one strongest grid peak per detected RD cell",
              "capon": {"block_length_loops": capon_block_length,
                        "snapshot_source": "same-range slow time reconstructed by IFFT; target-fD demodulation and disjoint block means",
                        "diagonal_loading_relative": diagonal_loading, "max_loaded_condition": max_condition,
                        "failed_detections": failures, "minimum_effective_snapshots": shape[2]*shape[3],
                        "snapshot_independence_verified": False},
              "frames": count, "points": total, "first_timestamp_ns": first,
              "last_timestamp_ns": previous, "angle_min_deg": angle_min, "angle_max_deg": angle_max,
              "angle_step_deg": angle_step,
              "doppler_alias_order_assumed": alias_order, "doppler_alias_order_verified": False,
              "coordinates": "radar model frame: x forward, y left; azimuth atan2(y,x); zero elevation assumed",
              "physical_coordinate_validation": "unverified; nominal model, no vehicle transform",
              "uncertainty": "coherence and search-edge flag are diagnostics, not covariance",
              "csv_columns": columns}
    (output_dir / "metadata.json").write_text(json.dumps(output_metadata, indent=2) + "\n")
    return {k: v for k, v in output_metadata.items() if k != "input_metadata"}

def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--array-config", type=Path, default=DEFAULT_ARRAY)
    p.add_argument("--max-frames", type=int)
    p.add_argument("--angle-min", type=float, default=-60.)
    p.add_argument("--angle-max", type=float, default=60.)
    p.add_argument("--angle-step", type=float, default=.5)
    p.add_argument("--alias-order", type=int, default=0, help="Assumed common ambiguity order; not automatically inferred")
    p.add_argument("--method", choices=["capon"], default="capon")
    p.add_argument("--capon-block-length", type=int, default=4, help="Disjoint slow-time loops per training snapshot")
    p.add_argument("--diagonal-loading", type=float, default=.01, help="Loading relative to mean covariance diagonal")
    p.add_argument("--max-condition", type=float, default=1e8)
    return p.parse_args()
def main():
    """
    Input:
        Command-line arguments from the current process.

    Parse stage options and export planar points to the requested directory.
    """
    a = parse_args()
    process_directory(a.input, a.output, array_path=a.array_config,
                     max_frames=a.max_frames, angle_min=a.angle_min, angle_max=a.angle_max,
                     angle_step=a.angle_step, alias_order=a.alias_order, method=a.method,
                     capon_block_length=a.capon_block_length,
                     diagonal_loading=a.diagonal_loading, max_condition=a.max_condition)


if __name__ == "__main__":
    main()
