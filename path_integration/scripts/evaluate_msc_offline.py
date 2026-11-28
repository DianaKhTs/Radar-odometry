"""Offline velocity interpolation/smoothing versus the unchanged causal cascade."""

import argparse
import json
import subprocess
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
import numpy as np
from scipy.spatial.transform import Rotation

from dsp_project.audit import sha256
from dsp_project.cli import environment_report
from dsp_project.evaluation import evaluate_positions, horizontal_metrics
from dsp_project.gyro_calibration import integrate_gyro
from dsp_project.mscrad4r import geodetic_enu, load_export, load_raw_imu
from dsp_project.offline_velocity import radar_to_world, reconstruct_offline
from dsp_project.trajectory import reconstruct
from dsp_project.velocity_recovery import continuous_support

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sequence", type=Path)
    ap.add_argument("--cascade", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=Path("configs/msc_offline_smoothing.json"))
    ap.add_argument(
        "--max-seconds", type=float, help="Bounded smoke, inference and scoring explicitly partial"
    )
    ap.add_argument("--nominal-only", action="store_true", help="Skip synthetic outage cases")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    tick = time.perf_counter()
    cfg = json.loads(args.config.read_text())
    env = environment_report(args.sequence)
    if env["storage"]["free_bytes"] < env["storage"]["minimum_free_bytes"]:
        raise ValueError("Disk reserve")
    args.output.mkdir(parents=True, exist_ok=False)
    old = json.loads((args.cascade / "report.json").read_text())
    for path, digest in old["input_sha256"].items():
        if sha256(Path(path)) != digest:
            raise ValueError(f"Changed source {path}")
    ir = np.array(old["calibration"]["T_imu_radar"])
    ti, a, g = load_raw_imu(args.sequence / "4_NAVIGATION/IMU.txt")
    with np.load(args.cascade / "cascade.npz") as z:
        tq = z["time"].copy()
        control = z["position"].copy()
        base_q = z["quaternion_xyzw"].copy()
    with np.load(args.cascade / "scan_velocities.npz") as z:
        rt = z["radar_time"].copy()
        rv = z["cascade_velocity"].copy()
        accepted = z["cascade_accepted"].copy()
    if args.max_seconds is not None:
        if args.max_seconds < 15:
            raise ValueError("Smoke requires >=15s after startup")
        use = tq <= tq[0] + args.max_seconds
        tq, control, base_q = tq[use], control[use], base_q[use]
        # No observations beyond the declared partial recording enter the smoother.
        end = np.searchsorted(rt, tq[-1], side="right")
        rt, rv, accepted = rt[:end], rv[:end], accepted[:end]
        use = tq <= rt[accepted][-1]
        tq, control, base_q = tq[use], control[use], base_q[use]
    imu_indices = np.searchsorted(ti, tq)
    np.testing.assert_array_equal(ti[imu_indices], tq)
    q = integrate_gyro(ti, g, np.zeros(3))
    start = np.searchsorted(ti, tq[0])
    initial = Rotation.from_quat(base_q[0])
    world_rotation = (initial * q[start].inv()) * q
    rotation_difference = float(
        (world_rotation[imu_indices].inv() * Rotation.from_quat(base_q)).magnitude().max()
    )
    if rotation_difference > 5e-11:
        raise ValueError("Gyro orientation regression")
    usable = accepted & (rt >= ti[0]) & (rt <= ti[-1])
    yw = radar_to_world(rt, rv, usable, ti, g, world_rotation, ir)
    sources = [
        Path(__file__),
        *Path("src/dsp_project").glob("*.py"),
        args.config,
        Path("uv.lock"),
        Path("pyproject.toml"),
    ]
    with ZipFile(args.output / "source_snapshot.zip", "x", compression=ZIP_DEFLATED) as z:
        for p in sources:
            z.write(p, str(p))
    report = {
        "protocol": cfg,
        "source_sha256": {str(p): sha256(p) for p in sources},
        "source_cascade_sha256": {
            str(args.cascade / p): sha256(args.cascade / p)
            for p in ["report.json", "cascade.npz", "scan_velocities.npz"]
        },
        "input_sha256": old["input_sha256"],
        "calibration": old["calibration"],
        "environment": env,
        "partial": args.max_seconds is not None,
        "nominal_only": args.nominal_only,
        "initialization": old["initialization"],
        "gyro_orientation_max_difference_rad": rotation_difference,
        "revision": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        or None,
        "working_tree_dirty": bool(
            subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout
        ),
        "cases": {},
    }
    np.savez_compressed(args.output / "orientation.npz", time=tq, quaternion_xyzw=base_q)
    np.savez_compressed(
        args.output / "observations.npz", radar_time=rt, world_velocity=yw, accepted=usable
    )
    cases = [("nominal", None)]
    outage_cfg = cfg["outages"]
    moving = np.flatnonzero(
        usable
        & (np.linalg.norm(np.nan_to_num(rv), axis=1) > outage_cfg["minimum_speed_m_s"])
        & (rt > tq[0] + outage_cfg["startup_guard_s"])
        & (rt < tq[-1] - outage_cfg["tail_guard_s"])
    )
    if args.max_seconds is None and not args.nominal_only:
        if not len(moving):
            raise ValueError("No predeclared moving mask locations")
        for location, quantile in enumerate(outage_cfg["moving_quantiles"]):
            begin = float(rt[moving[int(quantile * (len(moving) - 1))]])
            for duration in outage_cfg["durations_s"]:
                cases.append(
                    (f"drop{location}_{duration:g}s", {"start": begin, "end": begin + duration})
                )
    for label, outage in cases:
        mask = usable.copy()
        if outage:
            mask &= ~((rt >= outage["start"]) & (rt < outage["end"]))
        for method in cfg["methods"]:
            name = label + "__" + method["name"]
            began = time.perf_counter()
            c = {
                "method": method,
                "outage": outage,
                "removed_scans": int((usable & ~mask).sum()),
                "label": label,
            }
            try:
                if method["kind"] == "causal":
                    age, stop = continuous_support(tq, rt, mask, 0.6)
                    t = tq[:stop]
                    if outage is None:
                        p = control.copy()
                        evidence = {"future_data_used": False, "loaded_unchanged_control": True}
                    else:
                        p, _, _ = reconstruct(
                            t,
                            a[imu_indices[:stop]],
                            g[imu_indices[:stop]],
                            initial,
                            np.zeros(3),
                            np.zeros(3),
                            radar_time=rt[mask],
                            radar_velocity=rv[mask],
                            imu_from_radar=ir,
                        )
                        evidence = {"future_data_used": False}
                    c["maximum_radar_age_s"] = float(age[:stop].max())
                else:
                    t, p, evidence = reconstruct_offline(
                        rt,
                        yw,
                        mask,
                        tq,
                        maximum_bracket_s=cfg["maximum_bracket_s"],
                        method=method,
                        settings=cfg,
                    )
                    if outage:
                        poisoned = yw.copy()
                        poisoned[~mask] = 1e12
                        tt, pp, _ = reconstruct_offline(
                            rt,
                            poisoned,
                            mask,
                            tq,
                            maximum_bracket_s=cfg["maximum_bracket_s"],
                            method=method,
                            settings=cfg,
                        )
                        np.testing.assert_array_equal(tt, t)
                        np.testing.assert_array_equal(pp, p)
                        c["masked_value_invariance"] = True
                if len(t) < 2:
                    raise ValueError("No supported output prefix")
                np.savez_compressed(args.output / f"{name}.npz", time=t, position=p)
                c.update(
                    status="ok",
                    evidence=evidence,
                    availability_fraction=len(t) / len(tq),
                    full_interval_available=len(t) == len(tq),
                    end_unix_s=float(t[-1]),
                    runtime_s=time.perf_counter() - began,
                    max_step_m=float(np.linalg.norm(np.diff(p, axis=0), axis=1).max()),
                )
            except ValueError as e:
                c.update(status="rejected", reason=str(e), runtime_s=time.perf_counter() - began)
            report["cases"][name] = c
            (args.output / "inference_checkpoint.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n"
            )
            print(name, c["status"], flush=True)
    # All fits/masks/support decisions are saved before reference values are loaded.
    tg, fix = load_export(args.sequence / "4_NAVIGATION/RTK_GPS.txt", 6)
    ref = geodetic_enu(fix)
    _, base_aligned = evaluate_positions(
        tq, control, Rotation.from_quat(base_q), tg, ref, ir[:3, :3] @ [0, 0, 1]
    )
    use = (tq >= tg[0] + 0.5) & (tq <= tg[-1] - 0.5)
    p0 = control[use]
    gt = base_aligned["reference"]
    prefix = base_aligned["time"] <= base_aligned["time"][0] + 2
    x, y = (p0 - p0[0])[prefix], (gt - gt[0])[prefix]
    yaw = float(
        np.arctan2(np.sum(x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]), np.sum(x[:, :2] * y[:, :2]))
    )
    report["fixed_scoring_yaw_rad"] = yaw
    report["common_end_unix_s"] = {
        label: min(
            c["end_unix_s"]
            for c in report["cases"].values()
            if c["label"] == label and c["status"] == "ok"
        )
        for label, _ in cases
    }
    for name, c in report["cases"].items():
        if c["status"] != "ok":
            continue
        with np.load(args.output / f"{name}.npz") as z:
            t, p = z["time"], z["position"]
        c["metrics"] = {}
        for label, mask in [
            ("native", np.ones(len(t), bool)),
            ("common", t <= report["common_end_unix_s"][c["label"]]),
        ]:
            m, aligned = evaluate_positions(
                t[mask],
                p[mask],
                Rotation.from_quat(base_q[: len(t)][mask]),
                tg,
                ref,
                ir[:3, :3] @ [0, 0, 1],
                initial_yaw_rad=yaw,
            )
            m.update(horizontal_metrics(aligned))
            error = aligned["initial_aligned"] - aligned["reference"]
            m["height_rmse_m"] = float(np.sqrt(np.mean(error[:, 2] ** 2)))
            c["metrics"][label] = m
            if c["outage"] is None and label == "native":
                np.savez_compressed(args.output / f"{name}_evaluation.npz", **aligned)
        if c["outage"]:
            start, end = c["outage"]["start"], c["outage"]["end"]
            delta = cfg["outages"]["recovery_s"]
            c["outage_metrics"] = None
            if t[0] <= start and t[-1] >= end + delta:
                rz = Rotation.from_rotvec([0, 0, yaw])
                world = rz.apply(p - p[0])

                def change(points, clock, a, b):
                    return np.array(
                        [np.interp(b, clock, v) - np.interp(a, clock, v) for v in points.T]
                    )

                with np.load(args.output / f"nominal__{c['method']['name']}.npz") as z:
                    clean_t, clean_p = z["time"], z["position"]
                clean_world = rz.apply(clean_p - clean_p[0])
                de = change(world, t, start, end) - change(ref, tg, start, end)
                recovery = change(world, t, end, end + delta) - change(ref, tg, end, end + delta)
                perturbation = change(world, t, start, end) - change(
                    clean_world, clean_t, start, end
                )
                c["outage_metrics"] = {
                    "horizontal_displacement_error_m": float(np.linalg.norm(de[:2])),
                    "horizontal_recovery_error_m": float(np.linalg.norm(recovery[:2])),
                    "horizontal_change_from_clean_m": float(np.linalg.norm(perturbation[:2])),
                }
    report["runtime_s"] = time.perf_counter() - tick
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    lines = [
        "# Offline smoothing development",
        "",
        "Future-data methods use fixed clean-cascade scoring yaw. Native intervals may differ.",
        "",
        "| Method | Nominal XY RMS | XY ATE | 1/10-s XY increments | XY endpoint | Height RMS |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    for method in cfg["methods"]:
        name = "nominal__" + method["name"]
        c = report["cases"][name]
        if c["status"] != "ok":
            lines.append(f"| {method['name']} | rejected | — | — | — | — |")
            continue
        m = c["metrics"]["native"]
        inc = m["horizontal_increment_rmse_m"]
        lines.append(
            f"| {method['name']} | {m['horizontal_rmse_m']:.3f} | "
            f"{m['horizontal_yaw_ate_m']:.3f} | "
            f"{inc['1']:.3f}/{inc['10']:.3f} | {m['horizontal_endpoint_m']:.3f} | "
            f"{m['height_rmse_m']:.3f} |"
        )
        with np.load(args.output / f"{name}_evaluation.npz") as z:
            error = z["initial_aligned"] - z["reference"]
            clock = z["time"] - tq[0]
            axes[0].plot(
                z["initial_aligned"][:, 0], z["initial_aligned"][:, 1], label=method["name"]
            )
            axes[1].plot(clock, np.linalg.norm(error[:, :2], axis=1), label=method["name"])
            axes[2].plot(clock, error[:, 2], label=method["name"])
    axes[0].plot(ref[:, 0], ref[:, 1], "k--", label="RTK")
    axes[0].axis("equal")
    axes[0].legend(fontsize=6)
    axes[0].set(xlabel="East (m)", ylabel="North (m)")
    axes[1].set(xlabel="Elapsed (s)", ylabel="Horizontal error (m)")
    axes[2].set(xlabel="Elapsed (s)", ylabel="Height error (m)")
    fig.savefig(args.output / "nominal.png", dpi=160)
    plt.close(fig)
    (args.output / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
