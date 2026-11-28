"""Average reference speed and Doppler-inconsistent reflection fractions on scored intervals."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from dsp_project.audit import sha256
from dsp_project.pcd import read_pcd


def summarize(entries, thresholds):
    totals = np.zeros(len(thresholds), dtype=np.int64)
    points = 0
    fractions = []
    sources = {}
    for path, velocity in entries:
        c = read_pcd(path)
        xyz = np.column_stack([c[k] for k in "xyz"])
        d = c["doppler"]
        norm = np.linalg.norm(xyz, axis=1)
        valid = np.isfinite(xyz).all(axis=1) & np.isfinite(d) & (norm > 0)
        residual = np.abs(d[valid] + (xyz[valid] / norm[valid, None]) @ velocity)
        count = np.array([(residual > v).sum() for v in thresholds])
        totals += count
        points += len(residual)
        fractions.append(count / len(residual))
        sources[str(path)] = sha256(path)
    if not points:
        raise ValueError("No valid reflections")
    return {
        "scans": len(entries),
        "valid_reflections": points,
        "point_weighted_percent": {
            str(t): float(n / points * 100) for t, n in zip(thresholds, totals, strict=True)
        },
        "mean_scan_percent": {
            str(t): float(x)
            for t, x in zip(thresholds, np.mean(fractions, axis=0) * 100, strict=True)
        },
        "input_pcd_sha256": sources,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--snail-run", type=Path, default=Path("results/20261116-candidate-v1-dropouts-01")
    )
    ap.add_argument("--msc-run", type=Path, default=Path("results/20261116-msc-models-01"))
    ap.add_argument("--thresholds", nargs="+", type=float, default=[0.25, 0.5, 1.0])
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    if not all(np.isfinite(t) and t > 0 for t in args.thresholds):
        raise ValueError("Positive thresholds required")
    for seq in ["20231208", "20240113", "20231213"]:
        report_path = args.snail_run / seq / "report.json"
        report = json.loads(report_path.read_text())
        velocity_path = next(Path(p) for p in report["input_sha256"] if p.endswith("velocity.csv"))
        with np.load(args.snail_run / seq / "radar_gyro.npz") as z:
            begin, end = z["time"][[0, -1]]
        with velocity_path.open() as f:
            rows = [
                r
                for r in csv.DictReader(f)
                if r["method"] == "cauchy"
                and r["status"] == "ok"
                and begin <= float(r["time"]) <= end
            ]
        entries = [
            (
                Path(report["sequence"]) / "ars548/points" / f"{r['time']}.pcd",
                np.array([float(r["v" + x]) for x in "xyz"]),
            )
            for r in rows
        ]
        m = report["cases"]["radar_gyro"]["metrics"]
        result = summarize(entries, args.thresholds)
        result.update(
            sequence=f"SNAIL {seq}/data1",
            sensor="ARS548",
            duration_s=m["duration_s"],
            reference_distance_m=m["reference_distance_m"],
            mean_reference_speed_m_s=m["reference_distance_m"] / m["duration_s"],
            input_report_sha256=sha256(report_path),
            input_velocity_sha256=sha256(velocity_path),
        )
        records.append(result)
        print(
            result["sequence"],
            result["mean_reference_speed_m_s"],
            result["point_weighted_percent"],
            flush=True,
        )
    report_path = args.msc_run / "report.json"
    report = json.loads(report_path.read_text())
    with np.load(args.msc_run / "cauchy_evaluation.npz") as z:
        begin, end = z["time"][[0, -1]]
    with (args.msc_run / "velocity.csv").open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["method"] == "cauchy" and r["status"] == "ok" and begin <= float(r["time"]) <= end
        ]
    root = Path(report["environment"]["storage"]["path"])
    entries = [
        (
            root / "3_RADAR/PCD" / f"{int(r['index']):06d}.pcd",
            np.array([float(r["v" + x]) for x in "xyz"]),
        )
        for r in rows
    ]
    result = summarize(entries, args.thresholds)
    m = report["cases"]["cauchy"]["metrics"]
    result.update(
        sequence="MSC Urban A0",
        sensor="Oculii Eagle",
        duration_s=m["duration_s"],
        reference_distance_m=m["reference_distance_m"],
        mean_reference_speed_m_s=m["reference_distance_m"] / m["duration_s"],
        input_report_sha256=sha256(report_path),
        input_velocity_sha256=sha256(args.msc_run / "velocity.csv"),
    )
    records.append(result)
    print(
        result["sequence"],
        result["mean_reference_speed_m_s"],
        result["point_weighted_percent"],
        flush=True,
    )
    out = {
        "definition": (
            "speed = reference path length / scored duration, including stops. "
            "Reflection proxy = |d+u.v_Cauchy| > threshold. "
            "No semantic moving-object truth."
        ),
        "thresholds_m_s": args.thresholds,
        "aggregation": "point weighted; one count per valid detection per scan; not unique objects",
        "interval": (
            "matched scored interval from prior comparisons; "
            "SNAIL initial stationary prefix and MSC bootstrap excluded"
        ),
        "source_sha256": {
            str(p): sha256(p) for p in [Path(__file__), Path("src/dsp_project/pcd.py")]
        },
        "recordings": records,
    }
    (args.output / "report.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
