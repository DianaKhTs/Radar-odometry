"""Frozen candidate/dropout validation and separate bounded ESKF development study."""

import argparse
import json
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
import numpy as np

from dsp_project.audit import sha256
from dsp_project.cli import environment_report
from dsp_project.protocol import density_cases, load_inputs, run_method, score_saved

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="Previous run folders, or audited fresh-input JSON manifests",
    )
    parser.add_argument("--protocol", type=Path, default=Path("configs/candidate_protocol.json"))
    parser.add_argument(
        "--stage", choices=["candidates", "densities", "coasting"], default="candidates"
    )
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    if args.fresh and args.stage != "candidates":
        raise ValueError("Fresh testing cannot tune densities or introduce coasting")
    data = [load_inputs(p, protocol) for p in args.inputs]
    if args.fresh:
        if any(
            d["root"].parent.name in ["20231208", "20240113", "20231213"]
            and d["root"].name == "data1"
            for d in data
        ):
            raise ValueError("Previously consumed development recording is not fresh")
    args.output.mkdir(parents=True, exist_ok=False)
    sources = list(Path("src/dsp_project").glob("*.py")) + [
        Path(__file__),
        args.protocol,
        Path("uv.lock"),
        Path("pyproject.toml"),
    ]
    with ZipFile(args.output / "source_snapshot.zip", "x", compression=ZIP_DEFLATED) as archive:
        for p in sources:
            archive.write(p, str(p.resolve().relative_to(Path.cwd())))
    report = {
        "protocol": protocol,
        "protocol_sha256": sha256(args.protocol),
        "stage": args.stage,
        "fresh": args.fresh,
        "source_sha256": {str(p): sha256(p) for p in sources},
        "environment": environment_report(Path(".")),
        "recordings": [],
    }
    (args.output / "frozen_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    # Anisotropic development proxy is derived once from the designated pilot only.
    variants = density_cases(data[0], protocol) if args.stage == "densities" else {}
    if args.stage == "densities":
        (args.output / "density_cases.json").write_text(
            json.dumps(variants, indent=2, default=lambda x: x.tolist()) + "\n"
        )
    for d in data:
        began = time.perf_counter()
        folder = args.output / d["root"].parent.name
        folder.mkdir()
        record = {
            "sequence": str(d["root"]),
            "input_sha256": d["input_sha256"],
            "initialization": d["initialization"],
            "legacy_regression_max_m": d["regression"],
            "cases": {},
        }
        keep = np.ones(len(d["rt"]), bool)
        methods = (
            list(variants)
            if variants
            else (["compensated_coast"] if args.stage == "coasting" else protocol["methods"])
        )

        def execute(
            name, method, mask, stress=False, outage=None, d=d, folder=folder, record=record
        ):
            p, r, diag, arrays = run_method(d, protocol, method, mask, variants.get(method), stress)
            if outage and method.startswith("compensated"):
                for event in diag["tilt_decisions"]:
                    if event["accepted"]:
                        assert (
                            event["window_end"] < outage["start"]
                            or event["window_start"] >= outage["end"]
                        )
            np.savez_compressed(
                folder / f"{name}.npz",
                time=d["t"],
                position=p,
                quaternion_xyzw=r.as_quat(),
                **arrays,
            )
            item = {"method": method, "diagnostics": diag}
            if outage:
                item["outage"] = outage
            record["cases"][name] = item
            (folder / f"{name}_diagnostics.json").write_text(
                json.dumps(item, indent=2, allow_nan=False) + "\n"
            )

        for method in methods:
            execute(method, method, keep)
        if args.stage != "densities":
            resources = environment_report(d["root"])
            record["resources_before_outages"] = resources
            if resources["storage"]["free_bytes"] < resources["storage"]["minimum_free_bytes"]:
                raise ValueError("Storage reserve reached")
            cfg = protocol["outages"]
            t = d["t"]
            rt = d["rt"]
            moving = np.flatnonzero(
                (np.linalg.norm(d["rv"], axis=1) > cfg["speed_threshold_m_s"])
                & (rt > t[0] + 2)
                & (rt < t[-1] - max(cfg["durations_s"]) - cfg["recovery_s"])
            )
            if not len(moving):
                raise ValueError("No input-defined moving outage interval")
            for location, q in enumerate(cfg["moving_quantiles"]):
                start = float(rt[moving[int(q * (len(moving) - 1))]])
                for duration in cfg["durations_s"]:
                    end = start + duration
                    mask = ~((rt >= start) & (rt < end))
                    outage = {"start": start, "end": end, "removed_frames": int((~mask).sum())}
                    for method in methods:
                        execute(
                            f"drop{location}_{duration:g}s_{method}", method, mask, True, outage
                        )
        # Non-oracle outputs for this recording have all been persisted.
        score_saved(folder, d, record["cases"], protocol)
        record["runtime_s"] = time.perf_counter() - began
        report["recordings"].append(record)
        (folder / "report.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    plot_results(args.output, report)
    print(
        json.dumps(
            {
                r["sequence"]: {
                    k: {
                        "ATE": v["metrics"]["ate_se3_rmse_m"],
                        "RPE1": v["metrics"]["rpe"]["1"]["translation_rmse_m"],
                        "endpoint": v["metrics"]["final_position_error_m"],
                    }
                    for k, v in r["cases"].items()
                    if "outage" not in v
                }
                for r in report["recordings"]
            },
            indent=2,
        )
    )


def plot_results(output, report):
    fig, axes = plt.subplots(
        1,
        len(report["recordings"]),
        figsize=(5 * len(report["recordings"]), 5),
        squeeze=False,
        layout="constrained",
    )
    for ax, rec in zip(axes[0], report["recordings"], strict=True):
        cases = {k: v for k, v in rec["cases"].items() if "outage" not in v}
        names = list(cases)
        values = [v["metrics"]["ate_se3_rmse_m"] for v in cases.values()]
        ax.barh(np.arange(len(names)), values)
        ax.set_yticks(np.arange(len(names)), names, fontsize=7)
        ax.invert_yaxis()
        ax.set(xlabel="ATE [m], no-scale SE(3)", title=Path(rec["sequence"]).parent.name)
    fig.suptitle(
        "Matched first-certified initialization; " + report["stage"] + "; development"
        if not report["fresh"]
        else "Frozen fresh-recording test"
    )
    fig.savefig(output / "comparison.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
