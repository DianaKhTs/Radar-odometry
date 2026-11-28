"""Controlled recovery from Cauchy nonconvergence; no RTK enters inference.

Old batch failure is retained. New wrappers reject and hold within the same age
ceiling, then permanently stop. Loop is consumed development, never a fresh test.
"""

import argparse
import csv
import json
import subprocess
import time
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
import numpy as np
from scipy.spatial.transform import Rotation

from dsp_project.audit import sha256
from dsp_project.cli import environment_report
from dsp_project.evaluation import evaluate_positions, horizontal_metrics
from dsp_project.mscrad4r import (
    geodetic_enu,
    load_calibration,
    load_export,
    load_raw_imu,
    moving_initialization,
    velocity_covariance,
)
from dsp_project.pcd import read_pcd
from dsp_project.trajectory import reconstruct
from dsp_project.velocity import fit_robust_velocity
from dsp_project.velocity_recovery import choose_recovery, continuous_support, recover_velocity

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sequence", type=Path)
    ap.add_argument("--calibration", type=Path, required=True)
    ap.add_argument("--audit", type=Path, required=True, help="Previous 200-iteration raw audit")
    ap.add_argument("--config", type=Path, default=Path("configs/msc_velocity_recovery.json"))
    ap.add_argument("--max-scans", type=int)
    ap.add_argument(
        "--l1-solver", choices=["highs", "highs-ipm"], help="Override the LAD LP backend"
    )
    ap.add_argument(
        "--delayed-start-max-seconds",
        type=float,
        help="Diagnostic: use first admitted 5 s all-original-fit window within this delay",
    )
    ap.add_argument(
        "--method",
        choices=["all", "cascade"],
        default="all",
        help="Lazy cascade runs only required fallback stages",
    )
    ap.add_argument(
        "--regression", type=Path, help="Previously saved unchanged five-second trajectory"
    )
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    delay = args.delayed_start_max_seconds
    if delay is not None and (not np.isfinite(delay) or delay <= 5 or args.method != "cascade"):
        ap.error("Delayed startup requires --method cascade and a finite delay above 5 s")
    started = time.perf_counter()
    cfg = json.loads(args.config.read_text())
    if args.l1_solver:
        cfg["l1_solver"] = args.l1_solver
    base_path = Path(cfg["base_config"])
    base = json.loads(base_path.read_text())["base"]
    if base["bootstrap_s"] != cfg["startup_s"]:
        raise ValueError("Matched fixed startup required")
    env = environment_report(args.sequence)
    if env["storage"]["free_bytes"] < env["storage"]["minimum_free_bytes"]:
        raise ValueError("Disk reserve")
    args.output.mkdir(parents=True, exist_ok=False)
    sources = [
        Path(__file__),
        *Path("src/dsp_project").glob("*.py"),
        args.config,
        base_path,
        Path("pyproject.toml"),
        Path("uv.lock"),
    ]
    with ZipFile(args.output / "source_snapshot.zip", "x", compression=ZIP_DEFLATED) as z:
        for p in sources:
            z.write(p, str(p))
    prior = json.loads((args.audit / "report.json").read_text())
    for p, digest in {**prior["input_sha256"], **prior["radar_sha256"]}.items():
        if sha256(Path(p)) != digest:
            raise ValueError(f"Changed audit input {p}")
    with (args.audit / "velocity_audit.csv").open() as stream:
        old = list(csv.DictReader(stream))
    rt, _ = load_export(args.sequence / "3_RADAR/timestamp_radar.txt", 3)
    if args.max_scans is not None:
        rt = rt[: args.max_scans]
    ti, a, g = load_raw_imu(args.sequence / "4_NAVIGATION/IMU.txt")
    ir, cal = load_calibration(args.calibration)
    report = {
        "protocol": cfg,
        "base_config_sha256": sha256(base_path),
        "environment": env,
        "calibration": cal,
        "partial": args.max_scans is not None,
        "source_sha256": {str(p): sha256(p) for p in sources},
        "input_sha256": {**prior["input_sha256"], **prior["radar_sha256"]},
        "previous_audit_sha256": sha256(args.audit / "report.json"),
        "revision": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        or None,
        "working_tree_dirty": bool(
            subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout
        ),
        "recoveries": {},
        "delayed_start_max_seconds": delay,
        "cases": {},
    }
    (args.output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    names = cfg["methods"] if args.method == "all" else ["cascade"]
    report["executed_methods"] = names
    report["execution"] = (
        "Measured lazy cascade; stage runtime estimates exclude I/O/QA"
        if args.method == "cascade"
        else "All alternatives measured; per-policy runtimes "
        "are sums of measured required stages, not standalone end-to-end timings"
    )
    vv = {name: np.full((len(rt), 3), np.nan) for name in names}
    masks = {name: np.zeros(len(rt), bool) for name in names}
    selection = {name: Counter() for name in names}
    runtime = {name: [] for name in names}
    raw_time = []
    cov = {}
    failures = []
    bootstrap_end = int(np.searchsorted(rt, rt[0] + cfg["startup_s"]))
    if bootstrap_end >= len(rt):
        raise ValueError("Startup support")
    with (args.output / "scan_status.csv").open("x") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["index", "time", "original_converged", "original_iterations", "raw_runtime_s", *names]
        )
        for j, stamp in enumerate(rt):
            path = args.sequence / "3_RADAR/PCD" / f"{j:06d}.pcd"
            cloud = read_pcd(path)
            xyz = np.column_stack([cloud[k] for k in "xyz"])
            tick = time.perf_counter()
            fit, ok, n = fit_robust_velocity(
                xyz,
                cloud["doppler"],
                loss_scale=cfg["cauchy_scale_m_s"],
                max_iterations=cfg["initial_iterations"],
                tolerance=cfg["cauchy_tolerance"],
            )
            elapsed = time.perf_counter() - tick
            raw_time.append(elapsed)
            np.testing.assert_array_equal(
                fit.velocity, [float(old[j][k]) for k in ["vx", "vy", "vz"]]
            )
            assert ok == (old[j]["converged"] == "True") and n == int(old[j]["iterations"])
            if delay is None and j <= bootstrap_end and not ok:
                raise ValueError("Unchanged startup requires original converged fits")
            if ok and (j <= bootstrap_end or (delay is not None and stamp <= rt[0] + delay)):
                cov[j] = velocity_covariance(xyz, fit.velocity, fit.residuals, base)
            labels = {}
            if ok:
                for name in names:
                    vv[name][j] = fit.velocity
                    masks[name][j] = True
                    selection[name]["original"] += 1
                    runtime[name].append(elapsed)
                    labels[name] = "original"
            else:
                failures.append(j)
                candidates = recover_velocity(
                    xyz,
                    cloud["doppler"],
                    fit,
                    cfg,
                    mode="cascade" if args.method == "cascade" else "all",
                )
                report["recoveries"][str(j)] = {k: v.evidence for k, v in candidates.items()}
                for name in names:
                    candidate = None
                    label = "rejected"
                    cost = elapsed
                    if name in {"cascade", "best_cauchy"}:
                        chosen = choose_recovery(candidates, compare_cost=name == "best_cauchy")
                        if chosen is not None:
                            candidate = candidates[chosen]
                            label = chosen
                        cost += candidates["extend_cauchy"].evidence["runtime_s"]
                        if name == "best_cauchy" or label != "extend_cauchy":
                            cost += candidates["l1_fallback"].evidence["runtime_s"]
                            cost += candidates["l1_cauchy"].evidence.get("runtime_s", 0.0)
                    elif name != "reject_hold_200":
                        candidate = candidates[name]
                        label = name if candidate.accepted else "rejected"
                        cost += candidate.evidence.get("runtime_s", 0.0)
                        if name == "l1_cauchy":
                            cost += candidates["l1_fallback"].evidence["runtime_s"]
                    if candidate is not None and candidate.accepted:
                        vv[name][j] = candidate.fit.velocity
                        masks[name][j] = True
                    selection[name][label] += 1
                    runtime[name].append(cost)
                    labels[name] = label
                stream.flush()
                (args.output / "recovery_checkpoint.json").write_text(
                    json.dumps(report["recoveries"], indent=2) + "\n"
                )
            writer.writerow([j, stamp, ok, n, elapsed, *[labels[k] for k in names]])
            if j % 500 == 0:
                print(f"{j}/{len(rt)} scans; {len(failures)} recovery requests", flush=True)

    # Only original converged Cauchy estimates enter the gravity bootstrap.
    # The diagnostic scans windows by end time using the same admission gates.
    def initialize(first, last):
        indices = range(first, last + 1)
        return moving_initialization(
            ti,
            a,
            g,
            rt[first : last + 1],
            vv[names[0]][first : last + 1],
            np.array([cov[i] for i in indices]),
            ir,
            base,
        )

    first = 0
    last = bootstrap_end
    rejected_windows = 0
    if delay is None:
        k, initial, _, _, _, info = initialize(first, last)
    else:
        for first in range(len(rt)):
            last = int(np.searchsorted(rt, rt[first] + cfg["startup_s"]))
            if last >= len(rt) or rt[last] > rt[0] + delay:
                raise ValueError("No admitted all-original gravity initialization within delay")
            if any(i not in cov for i in range(first, last + 1)):
                continue
            try:
                k, initial, _, _, _, info = initialize(first, last)
            except ValueError as exc:
                if not str(exc).startswith("First moving gravity window failed:"):
                    raise
                rejected_windows += 1
                continue
            break
        else:
            raise ValueError("No complete original-fit startup window")
    info.update(
        radar_first_index=first,
        radar_last_index=last,
        delay_s=float(ti[k] - rt[0]),
        preceding_gravity_windows_rejected=rejected_windows,
    )
    t = ti[(ti >= ti[k]) & (ti <= rt[-1])]
    imu_mask = (ti >= ti[k]) & (ti <= rt[-1])
    aa, gg = a[imu_mask], g[imu_mask]
    zero = np.zeros(3)
    report["initialization"] = info
    report["original_batch_control"] = {
        "admitted": not failures,
        "first_rejected_scan": failures[0] if failures else None,
    }
    lengths = []
    for name in names:
        age, stop = continuous_support(t, rt, masks[name], base["max_radar_age_s"])
        lengths.append(stop)
        if stop < 2:
            raise ValueError(f"No operational prefix {name}")
        p, r, _ = reconstruct(
            t[:stop],
            aa[:stop],
            gg[:stop],
            initial,
            zero,
            zero,
            radar_time=rt[masks[name]],
            radar_velocity=vv[name][masks[name]],
            imu_from_radar=ir,
        )
        np.savez_compressed(
            args.output / f"{name}.npz",
            time=t[:stop],
            position=p,
            quaternion_xyzw=r.as_quat(),
            radar_age=age[:stop],
        )
        case = {
            "accepted_scans": int(masks[name].sum()),
            "total_scans": len(rt),
            "selection": dict(selection[name]),
            "continuous_fraction": stop / len(t),
            "continuous_duration_s": float(t[stop - 1] - t[0]),
            "full_recording_support": stop == len(t),
            "first_unsupported_unix_s": float(t[stop]) if stop < len(t) else None,
            "runtime_scan_p50_p95_p99_max_s": np.percentile(
                runtime[name], [50, 95, 99, 100]
            ).tolist(),
            "runtime_total_estimator_s": float(sum(runtime[name])),
            "max_step_m": float(np.linalg.norm(np.diff(p, axis=0), axis=1).max()),
        }
        if args.regression:
            with np.load(args.regression) as z:
                end = min(len(z["time"]), len(t[:stop]))
                np.testing.assert_array_equal(t[:end], z["time"][:end])
                # First fallback occurs after the saved frozen prefix; original behavior must match.
                if not failures or z["time"][end - 1] < rt[failures[0]]:
                    np.testing.assert_array_equal(p[:end], z["position"][:end])
                    np.testing.assert_array_equal(r.as_quat()[:end], z["quaternion_xyzw"][:end])
                    case["original_prefix_bitwise_equal"] = True
        report["cases"][name] = case
    np.savez_compressed(
        args.output / "scan_velocities.npz",
        radar_time=rt,
        **{f"{name}_velocity": vv[name] for name in names},
        **{f"{name}_accepted": masks[name] for name in names},
    )
    report["common_end_unix_s"] = float(t[min(lengths) - 1])
    report["raw_fit_exact_regression_count"] = len(rt)
    (args.output / "inference_checkpoint.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    # Reference scoring begins only after every method and support decision is saved.
    tg, fix = load_export(args.sequence / "4_NAVIGATION/RTK_GPS.txt", 6)
    ref = geodetic_enu(fix)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    for name, c in report["cases"].items():
        with np.load(args.output / f"{name}.npz") as z:
            tq, p, r = z["time"], z["position"], Rotation.from_quat(z["quaternion_xyzw"])
        c["metrics"] = {}
        for label, mask in [
            ("native", np.ones(len(tq), bool)),
            ("common", tq <= report["common_end_unix_s"]),
        ]:
            m, aligned = evaluate_positions(
                tq[mask], p[mask], r[mask], tg, ref, ir[:3, :3] @ [0, 0, 1]
            )
            m.update(horizontal_metrics(aligned))
            e = aligned["initial_aligned"] - aligned["reference"]
            m["height_rmse_m"] = float(np.sqrt(np.mean(e[:, 2] ** 2)))
            c["metrics"][label] = m
            np.savez_compressed(args.output / f"{name}_{label}_evaluation.npz", **aligned)
            if label == "native":
                axes[0].plot(
                    aligned["initial_aligned"][:, 0], aligned["initial_aligned"][:, 1], label=name
                )
                axes[1].plot(aligned["time"] - t[0], np.linalg.norm(e[:, :2], axis=1), label=name)
                axes[2].plot(aligned["time"] - t[0], e[:, 2], label=name)
    axes[0].plot(ref[:, 0], ref[:, 1], "k--", label="RTK full recording")
    axes[0].axis("equal")
    axes[0].set(xlabel="East (m)", ylabel="North (m)")
    axes[0].legend(fontsize=6)
    axes[1].set(xlabel="Time after startup (s)", ylabel="Horizontal error (m)")
    axes[2].set(xlabel="Time after startup (s)", ylabel="Height error (m)")
    fig.savefig(args.output / "trajectory.png", dpi=160)
    plt.close(fig)
    report["runtime_s"] = time.perf_counter() - started
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    lines = [
        "# Cauchy recovery development",
        "",
        "Native intervals can differ; common scores use identical samples.",
        "",
        "| Method | Accepted scans | Continuous % | Common XY RMS / 1s / endpoint m | "
        "Native XY RMS / endpoint m |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, c in report["cases"].items():
        m, n = c["metrics"]["common"], c["metrics"]["native"]
        lines.append(
            f"| {name} | {c['accepted_scans']} | {100 * c['continuous_fraction']:.2f} | "
            f"{m['horizontal_rmse_m']:.3f}/{m['horizontal_increment_rmse_m']['1']:.3f}/"
            f"{m['horizontal_endpoint_m']:.3f} | "
            f"{n['horizontal_rmse_m']:.3f}/{n['horizontal_endpoint_m']:.3f} |"
        )
    (args.output / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
