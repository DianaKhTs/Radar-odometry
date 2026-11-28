"""Compare LAD backends on every recorded MSC scan needing the cascade's LP stage."""

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import scipy

from dsp_project.audit import sha256
from dsp_project.cli import environment_report
from dsp_project.pcd import read_pcd
from dsp_project.velocity import fit_robust_velocity
from dsp_project.velocity_recovery import choose_recovery, recover_velocity

DATA = Path("data/raw/mscrad4r")
ARCHIVES = {
    "LOOP_A0": Path("results/20261117-msc-recovery-loop-01"),
    "LOOP_B0": Path("results/20261118-msc-loop-b0-validation-01/recovery"),
}
SOLVERS = ("highs", "highs-ipm")


def quantiles_ms(values):
    return dict(zip(("p50", "p95", "max"), 1e3 * np.percentile(values, [50, 95, 100]), strict=True))


def benchmark(sequence, archive, smoke):
    report_file = archive / "report.json"
    scans_file = archive / "scan_status.csv"
    velocities_file = archive / "scan_velocities.npz"
    report = json.loads(report_file.read_text())
    cfg = report["protocol"]
    with scans_file.open() as stream:
        rows = list(csv.DictReader(stream))
    with np.load(velocities_file) as data:
        archived_velocity = data["cascade_velocity"]
        accepted = data["cascade_accepted"]
    ids = [
        int(row["index"])
        for row in rows
        if row["original_converged"] != "True" and row["cascade"] != "extend_cauchy"
    ]
    if smoke:
        ids.sort(
            key=lambda j: report["recoveries"][str(j)]["l1_fallback"]["runtime_s"], reverse=True
        )
        ids = ids[:2]
    input_hashes = {str(p): sha256(p) for p in (report_file, scans_file, velocities_file)}
    frames = {}
    for n, index in enumerate(ids):
        path = DATA / sequence / "3_RADAR/PCD" / f"{index:06d}.pcd"
        digest = sha256(path)
        assert digest == report["input_sha256"][str(path)]
        input_hashes[str(path)] = digest
        cloud = read_pcd(path)
        xyz = np.column_stack([cloud[k] for k in "xyz"])
        d = cloud["doppler"]
        started = time.perf_counter()
        primary, ok, iterations = fit_robust_velocity(
            xyz,
            d,
            loss_scale=cfg["cauchy_scale_m_s"],
            max_iterations=cfg["initial_iterations"],
            tolerance=cfg["cauchy_tolerance"],
        )
        primary_s = time.perf_counter() - started
        assert not ok and iterations == int(rows[index]["original_iterations"])
        measurements = {}
        # Alternate order to distribute temporal effects across both backends.
        for solver in SOLVERS if n % 2 == 0 else SOLVERS[::-1]:
            started = time.perf_counter()
            candidates = recover_velocity(
                xyz, d, primary, cfg | {"l1_solver": solver}, mode="cascade"
            )
            cascade_s = primary_s + time.perf_counter() - started
            choice = choose_recovery(candidates)
            chosen = candidates[choice].fit if choice else None
            measurements[solver] = {
                "selected": choice or "rejected",
                "selected_velocity_m_s": chosen.velocity.tolist() if chosen is not None else None,
                "compute_s": cascade_s,
                "lp": candidates["l1_fallback"].evidence,
                "warm": candidates["l1_cauchy"].evidence,
            }
        control, alternate = (measurements[method] for method in SOLVERS)
        assert control["selected"] == rows[index]["cascade"]
        original = control["selected_velocity_m_s"]
        proposed = alternate["selected_velocity_m_s"]
        assert (original is not None) == accepted[index]
        if original is not None:
            np.testing.assert_array_equal(original, archived_velocity[index])
        frames[index] = {
            **measurements,
            "selected_velocity_delta_m_s": (
                float(np.linalg.norm(np.subtract(proposed, original)))
                if proposed is not None and original is not None
                else None
            ),
        }
        if n == 0 or (n + 1) % 20 == 0:
            print(f"{sequence}: {n + 1}/{len(ids)} LP calls compared", flush=True)
    delta = [f["selected_velocity_delta_m_s"] for f in frames.values()]
    return {
        "scans": len(frames),
        "archived_full_cascade_ms": dict(
            zip(
                ("p50", "p95", "p99", "max"),
                1e3 * np.asarray(report["cases"]["cascade"]["runtime_scan_p50_p95_p99_max_s"]),
                strict=True,
            )
        ),
        "selected_label_changes": [
            i for i, f in frames.items() if f["highs"]["selected"] != f["highs-ipm"]["selected"]
        ],
        "max_selected_velocity_delta_m_s": max((x for x in delta if x is not None), default=None),
        "backends": {
            method: {
                "lp_ms": quantiles_ms([f[method]["lp"]["runtime_s"] for f in frames.values()]),
                "cascade_ms": quantiles_ms([f[method]["compute_s"] for f in frames.values()]),
                "lp_failures": sum(not f[method]["lp"]["success"] for f in frames.values()),
            }
            for method in SOLVERS
        },
        "input_sha256": input_hashes,
        "frames": frames,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    sources = [
        Path(__file__),
        Path("src/dsp_project/velocity_recovery.py"),
        Path("src/dsp_project/velocity.py"),
    ]
    result = {
        "environment": environment_report(DATA),
        "scipy": scipy.__version__,
        "numpy": np.__version__,
        "revision": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        or None,
        "working_tree_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"])),
        "smoke": args.smoke,
        "source_sha256": {str(p): sha256(p) for p in sources},
        "sequences": {},
    }
    for name, archive in ARCHIVES.items():
        result["sequences"][name] = benchmark(name, archive, args.smoke)
        report_path = args.output / "report.json"
        report_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
