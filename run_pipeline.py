"""Launch sequential Python pipeline stages defined in YAML."""
import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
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
    plot_command: list[str] | None = None
    plot_output: str | None = None


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pipeline", nargs="?", type=Path, default=ROOT / "pipeline.yaml")
    p.add_argument("--dry-run", action="store_true")
    return p


def resolve(base, value):
    path = Path(value)
    return (path if path.is_absolute() else base / path).resolve()


def command(spec, context, cwd):
    if ("module" in spec) == ("script" in spec):
        raise ValueError("Each command needs exactly one module or script")
    if "module" in spec:
        result = [sys.executable, "-m", spec["module"]]
    else:
        script = resolve(cwd, spec["script"])
        if not script.is_file():
            raise ValueError(f"Script missing: {script}")
        result = [sys.executable, str(script)]
    args = spec.get("args", [])
    if not isinstance(args, list):
        raise ValueError("Command args must be a YAML list")
    for arg in args:
        if not isinstance(arg, (str, int, float)) or isinstance(arg, bool):
            raise ValueError("Arguments must be strings or numbers")
        try:
            result.append(str(arg).format_map(context))
        except KeyError as exc:
            raise ValueError(f"Unknown argument placeholder: {exc}") from exc
    return result


def prepare(path):
    """
    Input:
        path: pipeline YAML file.

    Validate inputs, radar schema, frame selection and unique output
    paths, then build ordered processing and plotting commands.

    Output:
        Tuple of working directory, output root, parameter context, total
        frames, selected count, start frame, Stage list and YAML source text.
    """
    import yaml
    from rosbags.rosbag1 import Reader
    from ProcessRawData.radar_config import load_config

    path = path.resolve()
    text = path.read_text()
    config = yaml.safe_load(text)
    if not isinstance(config, dict) or config.get("version") != 1:
        raise ValueError("Expected a YAML mapping with version: 1")
    cwd = resolve(path.parent, config["directories"].get("working", "."))
    root = resolve(cwd, config["directories"]["output"])
    if not cwd.is_dir():
        raise ValueError(f"Working directory missing: {cwd}")
    if root.exists():
        raise FileExistsError(f"Output root already exists: {root}")
    context = dict(config.get("parameters", {}))
    for name, value in config["inputs"].items():
        context[name] = str(resolve(cwd, value))
        if not Path(context[name]).is_file():
            raise ValueError(f"Input missing: {context[name]}")
    load_config(Path(context["radar_config"]))
    selection = config.get("selection", {})
    start = selection.get("start_frame", 0)
    limit = selection.get("max_frames")
    if type(start) is not int or start < 0 or (limit is not None and (type(limit) is not int or limit < 1)):
        raise ValueError("Require nonnegative start_frame and positive max_frames or null")
    with Reader(Path(context["bag"])) as bag:
        connections = [c for c in bag.connections if c.topic == "/radar_data"]
        if not connections or any(c.msgtype != "mmWave/msg/data_frame" or c.msgdef.data.strip() != "int16[] data" for c in connections):
            raise ValueError("Bag must contain the supported /radar_data schema")
        total = sum(c.msgcount for c in connections)
    if start >= total:
        raise ValueError(f"start_frame {start} is outside {total} frames")
    count = min(limit, total-start) if limit is not None else total-start
    frame = selection.get("plot_frame")
    frame = start + min(215, count-1) if frame is None else frame
    if type(frame) is not int or not start <= frame < start+count:
        raise ValueError("plot_frame must be within the selected interval")
    context.update(output_root=str(root), start_frame=start, frame_count=count, plot_frame=frame)
    specs = config["stages"]
    if not isinstance(specs, list) or not specs:
        raise ValueError("stages must be a nonempty list")
    stages, names, outputs = [], set(), set()
    for spec in specs:
        name = spec["name"]
        if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", name) or name in names:
            raise ValueError(f"Invalid or duplicate stage name: {name}")
        names.add(name)
        output = resolve(root, spec["output"])
        if output == root or not output.is_relative_to(root) or output in outputs:
            raise ValueError(f"Stage output must be unique and inside output root: {output}")
        outputs.add(output)
        local = {**context, "output": str(output)}
        process = command(spec, local, cwd)
        plot_cmd = plot_output = None
        if spec.get("plot"):
            plot_output = resolve(root, spec["plot"]["output"])
            if plot_output == root or not plot_output.is_relative_to(root) or plot_output in outputs:
                raise ValueError(f"Invalid or duplicate plot output: {plot_output}")
            outputs.add(plot_output)
            plot_cmd = command(spec["plot"], {**local, "plot_output": str(plot_output)}, cwd)
        stages.append(Stage(name, str(output), process, plot_cmd,
                            str(plot_output) if plot_output else None))
        context[f"{name}_output"] = str(output)
    return cwd, root, context, total, count, start, stages, text


def run(stages, root, *, bag, total, count, start_frame, cwd=ROOT, config_text=None):
    """
    Input:
        stages: ordered Stage objects; root: new output directory; bag:
        recording path; total, count and start_frame: frame selection;
        cwd: subprocess directory; config_text: optional YAML snapshot.

    Run each processing stage and its plot sequentially, check exported
    frame counts, and save logs and execution status in the run manifest.
    """
    root.mkdir(parents=True, exist_ok=False)
    if config_text is not None:
        (root / "pipeline.yaml").write_text(config_text)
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
                subprocess.run(stage.command, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT, check=True)
            metadata = json.loads((Path(stage.output) / "metadata.json").read_text())
            if metadata["frames"] != count:
                raise ValueError(f"Stage exported {metadata['frames']} frames; expected {count}")
            if stage.plot_command:
                with log.open("a") as stream:
                    subprocess.run(stage.plot_command, cwd=cwd, stdout=stream,
                                   stderr=subprocess.STDOUT, check=True)
                if not Path(stage.plot_output).is_file():
                    raise ValueError(f"Visualization missing: {stage.plot_output}")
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
    for stage in stages:
        print(f"{stage.name}: {stage.output}")


def main(argv=None):
    """
    Input:
        argv: optional command-line argument list; None uses process arguments.

    Prepare the pipeline, print commands for dry runs, or execute stages
    and handle interruption or failure.

    Output:
        Integer process exit status: 0 success, 1 failure, 130 interruption.
    """
    args = parser().parse_args(argv)
    try:
        cwd, root, context, total, count, start, stages, text = prepare(args.pipeline)
        print(f"Selected {count}/{total} frames, starting at {start}.")
        if args.dry_run:
            for stage in stages:
                print(shlex.join(stage.command))
                if stage.plot_command:
                    print(shlex.join(stage.plot_command))
            return 0
        run(stages, root, bag=Path(context["bag"]), total=total, count=count,
            start_frame=start, cwd=cwd, config_text=text)
        return 0
    except KeyboardInterrupt:
        print("Interrupted; partial outputs and logs retained.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Pipeline stopped: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
