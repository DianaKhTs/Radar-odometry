"""Run ADC -> Range FFT -> Range-Doppler -> separate Bartlett/Capon clouds."""
import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


@dataclass
class Stage:
    name: str
    output: str
    command: list[str]


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bag", type=Path, default=ROOT / "2020-07-24-16-13-46.bag")
    p.add_argument("--config", type=Path, default=ROOT / "radarcfg.tar")
    p.add_argument("--config-member", default="radarcfg/outdoor_human_rcs_30m.cfg",
                   help="Use an empty string for an extracted .cfg")
    p.add_argument("--output-root", type=Path, default=ROOT / "PipelineRuns/in_car_all")
    p.add_argument("--start-frame", type=int, default=0)
    p.add_argument("--max-frames", type=int, help="Omit to process all remaining radar frames")
    p.add_argument("--range-window", choices=["none", "hann", "hamming"], default="none")
    p.add_argument("--doppler-window", choices=["none", "hann", "hamming"], default="none")
    p.add_argument("--training", nargs=2, type=int, default=[8, 4], metavar=("RANGE", "DOPPLER"))
    p.add_argument("--guard", nargs=2, type=int, default=[2, 1], metavar=("RANGE", "DOPPLER"))
    p.add_argument("--pfa", type=float, default=1e-4)
    p.add_argument("--velocity-sign", type=int, choices=[-1, 1], default=1)
    p.add_argument("--alias-order", type=int, default=0)
    p.add_argument("--array-config", type=Path, default=ROOT / "RangeAngle/iwr1443_nominal.json")
    p.add_argument("--capon-block-length", type=int, default=4)
    p.add_argument("--diagonal-loading", type=float, default=.01)
    p.add_argument("--max-condition", type=float, default=1e8)
    p.add_argument("--dry-run", action="store_true", help="Validate inputs and print commands without creating outputs")
    return p


def prepare(args):
    # Lazy imports keep --help usable before dependencies are installed.
    from rosbags.rosbag1 import Reader
    from ProcessRawData.radar_config import load_config
    from RangeAngle.beamforming import load_array
    from RangeDoppler.doppler import doppler_axes
    from RangeDoppler.cfar import ca_cfar_2d
    import numpy as np

    args.bag, args.config, args.array_config, args.output_root = (
        path.resolve() for path in (args.bag, args.config, args.array_config, args.output_root))
    for path in (args.bag, args.config, args.array_config):
        if not path.is_file():
            raise ValueError(f"Input file missing: {path}")
    if args.output_root.exists():
        raise FileExistsError(f"Output root already exists; choose a new --output-root: {args.output_root}")
    if args.start_frame < 0 or (args.max_frames is not None and args.max_frames < 1):
        raise ValueError("start-frame must be nonnegative; max-frames must be positive")
    if not math.isfinite(args.diagonal_loading) or args.diagonal_loading <= 0 or not math.isfinite(args.max_condition) or args.max_condition <= 1:
        raise ValueError("Require positive diagonal loading and max-condition > 1")
    cfg = load_config(args.config, args.config_member or None)
    if args.capon_block_length < 1 or cfg.loops % args.capon_block_length:
        raise ValueError("Capon block length must be positive and divide the loop count")
    axes = doppler_axes(cfg.metadata(), cfg.loops)
    load_array(args.array_config, cfg.metadata(), axes["wavelength_m"])
    ca_cfar_2d(np.zeros((cfg.adc_samples, cfg.loops)), training=tuple(args.training),
               guard=tuple(args.guard), pfa=args.pfa, looks=len(cfg.tx_ids)*len(cfg.rx_ids))
    with Reader(args.bag) as bag:
        radar = [c for c in bag.connections if c.topic == "/radar_data"]
        if not radar or any(c.msgtype != "mmWave/msg/data_frame" or c.msgdef.data.strip() != "int16[] data" for c in radar):
            raise ValueError("Bag must contain the supported /radar_data schema")
        total = sum(c.msgcount for c in radar)
    remaining = total - args.start_frame
    if remaining < 1:
        raise ValueError(f"start-frame {args.start_frame} is outside {total} radar frames")
    count = remaining if args.max_frames is None else min(args.max_frames, remaining)
    root = args.output_root
    adc, ranges, doppler = root / "adc", root / "range_fft", root / "range_doppler"
    common = ["--max-frames", str(count)]

    def command(module, *options):
        return [sys.executable, "-m", module, *map(str, options)]

    adc_command = command("ProcessRawData.inspect_adc", args.bag, "--config", args.config,
                          "--start-frame", args.start_frame, *common, "--output", adc)
    if args.config_member:
        adc_command += ["--config-member", args.config_member]
    stages = [Stage("adc", str(adc), adc_command),
              Stage("range_fft", str(ranges), command("RangeFFT.process_range_fft", adc,
                    "--window", args.range_window, *common, "--output", ranges)),
              Stage("range_doppler", str(doppler), command("RangeDoppler.process_range_doppler", ranges,
                    "--window", args.doppler_window, "--training", *args.training,
                    "--guard", *args.guard, "--pfa", args.pfa, "--velocity-sign", args.velocity_sign,
                    *common, "--output", doppler))]
    for method in ("bartlett", "capon"):
        output = root / f"points_{method}"
        stages.append(Stage(f"points_{method}", str(output), command("RangeAngle.process_range_angle",
            doppler, "--method", method, "--array-config", args.array_config,
            "--alias-order", args.alias_order, "--capon-block-length", args.capon_block_length,
            "--diagonal-loading", args.diagonal_loading, "--max-condition", args.max_condition,
            *common, "--output", output)))
    return total, count, stages


def run(stages, root, *, bag, total, count, start_frame):
    root.mkdir(parents=True, exist_ok=False)
    logs = root / "logs"
    logs.mkdir()
    manifest = {"status": "running", "bag": str(bag), "python": sys.executable,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "total_radar_frames": total, "selected_frames": count, "start_frame": start_frame,
                "stages": [{**asdict(stage), "status": "pending"} for stage in stages]}

    def save():
        temporary = root / "run_manifest.json.tmp"
        temporary.write_text(json.dumps(manifest, indent=2) + "\n")
        temporary.replace(root / "run_manifest.json")

    save()
    for i, stage in enumerate(stages):
        record = manifest["stages"][i]
        record["status"] = "running"
        log = logs / f"{i+1:02d}_{stage.name}.log"
        record["log"] = str(log)
        save()
        print(f"[{i+1}/{len(stages)}] {stage.name}: {count} frames (log: {log})", flush=True)
        started = time.monotonic()
        try:
            with log.open("x") as stream:
                subprocess.run(stage.command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
            metadata = json.loads((Path(stage.output) / "metadata.json").read_text())
            if metadata["frames"] != count:
                raise ValueError(f"Stage exported {metadata['frames']} frames; expected {count}")
        except (Exception, KeyboardInterrupt) as exc:
            record["status"] = manifest["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            record["error"] = str(exc) or type(exc).__name__
            record["elapsed_s"] = round(time.monotonic()-started, 3)
            save()
            raise
        record["status"] = "complete"
        record["elapsed_s"] = round(time.monotonic()-started, 3)
        save()
        print(f"  Completed in {record['elapsed_s']:.1f}s", flush=True)
    manifest["status"] = "complete"
    save()
    print(f"Bartlett cloud: {root / 'points_bartlett/points.csv'}")
    print(f"Capon cloud:    {root / 'points_capon/points.csv'}")


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        total, count, stages = prepare(args)
        print(f"Selected {count}/{total} radar frames, starting at {args.start_frame}.", flush=True)
        if args.dry_run:
            for stage in stages:
                print(shlex.join(stage.command))
            return 0
        run(stages, args.output_root, bag=args.bag, total=total, count=count, start_frame=args.start_frame)
        return 0
    except KeyboardInterrupt:
        print("Interrupted. Partial files and logs retained; use a fresh output root for another run.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Pipeline stopped: {exc}\nNo later stages were run. Check the stage log/run_manifest.json if created.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
