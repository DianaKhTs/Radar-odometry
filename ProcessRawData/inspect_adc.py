"""Inspect a bounded ADC selection, optionally saving one decoded frame per NPZ."""
import argparse
import json
from pathlib import Path
import numpy as np
from .bag_reader import read_frames
from .radar_config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-member", help="Exact .cfg member inside a tar archive")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--output", type=Path, help="New directory; omit to avoid saving arrays")
    args = parser.parse_args()
    cfg = load_config(args.config, args.config_member)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
    count, timestamps, clipped = 0, [], 0
    power = np.zeros(cfg.shape[1:3], dtype=np.float64)
    metadata = {**cfg.metadata(), "bag": str(args.bag.resolve()),
                "timestamp_source": "ROS bag recording time (integer nanoseconds)",
                "processing": "raw complex ADC; no preprocessing or FFT"}
    for frame in read_frames(args.bag, cfg, start_frame=args.start_frame,
                             max_frames=args.max_frames):
        timestamps.append(frame.timestamp_ns)
        clipped += frame.clipped_int16
        power += np.mean(np.abs(frame.adc) ** 2, axis=(0, 3), dtype=np.float64)
        if args.output:
            target = args.output / f"frame_{args.start_frame + count:06d}.npz"
            with target.open("xb") as stream:
                np.savez_compressed(stream, adc=frame.adc,
                                    timestamp_ns=np.int64(frame.timestamp_ns))
        count += 1
    if count == 0:
        raise ValueError("No frames selected; check start-frame and bag contents")
    intervals = np.diff(np.asarray(timestamps, dtype=np.int64))
    report = {**metadata, "frames": count, "first_timestamp_ns": timestamps[0],
              "last_timestamp_ns": timestamps[-1], "clipped_int16": clipped,
              "mean_power_adc_units_squared_tx_rx": (power / count).tolist(),
              "interval_ns_min_median_max": ([int(intervals.min()), float(np.median(intervals)),
                                               int(intervals.max())] if intervals.size else None)}
    if args.output:
        (args.output / "metadata.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
