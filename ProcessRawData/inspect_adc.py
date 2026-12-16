"""Inspect a bounded ADC selection, optionally saving one decoded frame per NPZ."""
import argparse
import json
from pathlib import Path
import numpy as np
from .bag_reader import read_frames
from .radar_config import load_config

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()
def main():
    """
    Input:
        bag/config paths, frame selection and optional output directory.

    Load capture settings and decode the selected radar messages. When an
    output directory is provided, save ADC frames and required metadata.
    """
    args = parse_args()
    cfg = load_config(args.config)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
    count = 0
    metadata = {**cfg.metadata(), "bag": str(args.bag.resolve()),
                "timestamp_source": "ROS bag recording time (integer nanoseconds)",
                "processing": "raw complex ADC; no preprocessing or FFT"}
    for frame in read_frames(args.bag, cfg, start_frame=args.start_frame, max_frames=args.max_frames):
        if args.output:
            target = args.output / f"frame_{args.start_frame + count:06d}.npz"
            with target.open("xb") as stream:
                np.savez_compressed(stream, adc=frame.adc, timestamp_ns=np.int64(frame.timestamp_ns))
        count += 1
    if count == 0:
        raise ValueError("No frames selected; check start-frame and bag contents")
    metadata["frames"] = count
    if args.output:
        (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
