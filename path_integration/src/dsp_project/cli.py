"""Small command-line entry points for the research workflow."""

import argparse
import json
import os
import platform
import shutil
import sys
from importlib.metadata import version
from pathlib import Path


def environment_report(path: Path) -> dict[str, object]:
    """Report the numerical runtime and storage of an existing target path.

    Values describe this process's visible environment, not scheduler allocations.
    Disk byte counts use the target filesystem; no data directories are created.
    """
    usage = shutil.disk_usage(path)
    return {
        "python": platform.python_version(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "logical_cpu_count": os.cpu_count(),
        "packages": {
            name: version(name) for name in ("dsp-project", "numpy", "scipy", "matplotlib")
        },
        "storage": {
            "path": str(path.resolve()),
            "total_bytes": usage.total,
            "free_bytes": usage.free,
            "minimum_free_bytes": max(usage.total // 10, 10 * 1024**3),
        },
        "thread_environment": {
            name: os.environ.get(name)
            for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
    }


def main() -> None:
    """Print diagnostics without downloading data or starting experiments."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    doctor = subparsers.add_parser("doctor", help="Report runtime versions and available storage")
    doctor.add_argument(
        "--path", type=Path, default=Path.cwd(), help="Existing target filesystem path"
    )
    audit = subparsers.add_parser(
        "audit-snail", help="Audit a SNAIL sequence and save OLS diagnostics"
    )
    audit.add_argument("sequence", type=Path)
    audit.add_argument(
        "--robust-scale", type=float, help="Also fit ARS548 Cauchy IRLS, scale in m/s"
    )
    audit.add_argument(
        "--radar-streams",
        nargs="+",
        choices=["ars548/points", "eagleg7/pcl", "eagleg7/enhanced"],
        default=["ars548/points", "eagleg7/pcl", "eagleg7/enhanced"],
    )
    audit.add_argument(
        "--output", type=Path, required=True, help="New output directory; never overwritten"
    )
    compare = subparsers.add_parser("compare-velocity", help="Development ARS548 vs TLS comparison")
    compare.add_argument("sequence", type=Path)
    compare.add_argument("reference", type=Path)
    compare.add_argument("--output", type=Path, required=True)
    compare.add_argument("--seed", type=int, default=0)
    compare.add_argument(
        "--repeat-seeds", type=int, help="Repeat seeds 0..N-1 in new subdirectories"
    )
    trajectory = subparsers.add_parser("reconstruct", help="Raw-IMU and radar/gyro trajectories")
    trajectory.add_argument("sequence", type=Path)
    trajectory.add_argument("velocities", type=Path)
    trajectory.add_argument("reference", type=Path)
    trajectory.add_argument("--output", type=Path, required=True)
    trajectory.add_argument("--max-radar-age", type=float, default=0.6)
    sensitivity = subparsers.add_parser(
        "sensitivity", help="Pilot oracle/dropout/covariance diagnostics"
    )
    sensitivity.add_argument("sequence", type=Path)
    sensitivity.add_argument("reference", type=Path)
    sensitivity.add_argument("velocities", type=Path)
    sensitivity.add_argument("baseline", type=Path)
    sensitivity.add_argument("--output", type=Path, required=True)
    fusion = subparsers.add_parser("fusion", help="Pilot IMU/radar/ESKF comparison")
    fusion.add_argument("sequence", type=Path)
    fusion.add_argument("reference", type=Path)
    fusion.add_argument("velocities", type=Path)
    fusion.add_argument("covariance", type=Path)
    fusion.add_argument("--config", type=Path, default=Path("configs/eskf_pilot.toml"))
    fusion.add_argument("--output", type=Path, required=True)
    fusion.add_argument("--stationarity-config", type=Path)
    baseline = subparsers.add_parser(
        "baseline-study", help="Baseline stop corrections and bounded ESKF diagnostics"
    )
    baseline.add_argument("sequence", type=Path)
    baseline.add_argument("reference", type=Path)
    baseline.add_argument("velocities", type=Path)
    baseline.add_argument("covariance", type=Path)
    baseline.add_argument("--config", type=Path, default=Path("configs/eskf_pilot.toml"))
    baseline.add_argument(
        "--stationarity-config", type=Path, default=Path("configs/stationarity.toml")
    )
    baseline.add_argument("--study-config", type=Path, default=Path("configs/baseline_study.toml"))
    baseline.add_argument("--output", type=Path, required=True)
    baseline.add_argument(
        "--frozen-test",
        action="store_true",
        help="Only frozen primary ESKF settings; no noise-group search",
    )
    baseline.add_argument(
        "--first-stationary-init",
        action="store_true",
        help="Revised diagnostic: initialize at first certified window",
    )
    validation = subparsers.add_parser(
        "validate-recording", help="Independent pilot noise/calibration transfer"
    )
    validation.add_argument("sequence", type=Path)
    validation.add_argument("velocities", type=Path)
    validation.add_argument("--reference", type=Path)
    validation.add_argument("--covariance-model", type=Path, required=True)
    validation.add_argument("--regression-model", type=Path, required=True)
    validation.add_argument("--config", type=Path, default=Path("configs/eskf_pilot.toml"))
    validation.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "doctor":
            report = environment_report(args.path)
        elif args.command == "audit-snail":
            from dsp_project.audit import audit_sequence

            report = audit_sequence(
                args.sequence, args.output, args.robust_scale, tuple(args.radar_streams)
            )
        elif args.command == "compare-velocity":
            from dsp_project.compare import compare_seeds, compare_velocity

            if args.repeat_seeds is None:
                report = compare_velocity(args.sequence, args.reference, args.output, args.seed)
            else:
                report = compare_seeds(
                    args.sequence, args.reference, args.output, args.repeat_seeds
                )
        elif args.command == "reconstruct":
            from dsp_project.reconstruct import run_reconstruction

            report = run_reconstruction(
                args.sequence, args.velocities, args.reference, args.output, args.max_radar_age
            )
        elif args.command == "sensitivity":
            from dsp_project.sensitivity import run_sensitivity

            report = run_sensitivity(
                args.sequence, args.reference, args.velocities, args.baseline, args.output
            )
        elif args.command == "fusion":
            from dsp_project.fusion_experiment import run_fusion

            report = run_fusion(
                args.sequence,
                args.reference,
                args.velocities,
                args.covariance,
                args.config,
                args.output,
                stationarity_config=args.stationarity_config,
            )
        elif args.command == "baseline-study":
            from dsp_project.baseline_study import run_baseline_study

            report = run_baseline_study(
                args.sequence,
                args.reference,
                args.velocities,
                args.covariance,
                args.config,
                args.stationarity_config,
                args.study_config,
                args.output,
                frozen_test=args.frozen_test,
                first_stationary_init=args.first_stationary_init,
            )
        else:
            from dsp_project.validation import validate_recording

            report = validate_recording(
                args.sequence,
                args.velocities,
                args.covariance_model,
                args.regression_model,
                args.config,
                args.output,
                reference_path=args.reference,
            )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, sort_keys=True))
