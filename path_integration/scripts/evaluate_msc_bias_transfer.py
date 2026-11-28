"""Score a frozen Loop gyro offset on Urban using the original Urban startup attitude."""

import argparse
import json
import subprocess
import time
from pathlib import Path

import matplotlib
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from dsp_project.audit import sha256
from dsp_project.cli import environment_report
from dsp_project.evaluation import evaluate_positions, horizontal_metrics
from dsp_project.gyro_calibration import integrate_gyro
from dsp_project.mscrad4r import geodetic_enu, load_export, load_raw_imu
from dsp_project.offline_velocity import integrate_linear, smooth_velocity, timestamp_weights

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", type=Path, default=Path("data/raw/mscrad4r/URBAN_A0"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true", help="Use first 15 s for scoring")
    args = parser.parse_args()
    tick = time.perf_counter()
    env = environment_report(args.sequence)
    if env["storage"]["free_bytes"] < env["storage"]["minimum_free_bytes"]:
        raise ValueError("Disk reserve")
    urban_path = args.results / "20261117-msc-stop-urban-03/report.json"
    loop_path = args.results / "20261117-msc-stop-loop-03/report.json"
    urban = json.loads(urban_path.read_text())
    loop = json.loads(loop_path.read_text())
    for path, digest in (urban["source_input_sha256"] | urban["saved_sources_sha256"]).items():
        if sha256(Path(path)) != digest:
            raise ValueError(f"Changed source {path}")
    imu_path = args.sequence / "4_NAVIGATION/IMU.txt"
    ref_path = args.sequence / "4_NAVIGATION/RTK_GPS.txt"
    if any(str(p) not in urban["source_input_sha256"] for p in [imu_path, ref_path]):
        raise ValueError("Urban sequence must match the frozen pilot inputs")

    def result(kind, file):
        return args.results / f"20261117-msc-{kind}-urban-01" / file

    with np.load(urban_path.with_name("control.npz")) as data:
        query, base_q, base_p = (data[k] for k in ("time", "quaternion_xyzw", "position"))
        base_world = data["radar_world_raw"]
    with np.load(result("hypothesis", "candidates.npz")) as data:
        knots, native = data["time"], data["native"]
    with np.load(result("hypothesis", "spatial_support.npz")) as data:
        native = native[np.arange(len(knots)), data["choice"]]
    with np.load(result("recovery", "scan_velocities.npz")) as data:
        radar_time = data["radar_time"]
    with np.load(result("bridge", "observations.npz")) as data:
        confidence = data["confidence"]
    smoothing = json.loads(result("bridge", "report.json").read_text())["protocol"]["smoothing"]
    ts, _, gyro = load_raw_imu(imu_path)
    if np.diff(ts).max() > urban["protocol"]["detection"]["maximum_imu_gap_s"]:
        raise ValueError("Unsupported IMU gap")
    out_indices = np.searchsorted(ts, query)
    np.testing.assert_array_equal(ts[out_indices], query)
    start = out_indices[0]
    initial = Rotation.from_quat(base_q[0])
    ir = np.array(urban["calibration"]["T_imu_radar"])
    omega = np.column_stack([np.interp(knots, ts, x) for x in gyro.T])
    base_prefix = integrate_gyro(ts, gyro, np.zeros(3))
    baseline = (initial * base_prefix[start].inv()) * base_prefix
    np.testing.assert_allclose(
        (baseline[out_indices].inv() * Rotation.from_quat(base_q)).magnitude(), 0, atol=5e-11
    )
    weights = timestamp_weights(radar_time)[np.searchsorted(radar_time, knots)] * confidence
    profile = 0.3 + 0.7 * (1 - (confidence[:-1] + confidence[1:]) / 2)
    biases = {
        "control": np.zeros(3),
        "loop_full": np.array(loop["estimate"]["full_bias_rad_s"]),
        "loop_transverse": np.array(loop["estimate"]["perp_bias_rad_s"]),
    }
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    scoring = query <= query[0] + 15 if args.smoke else np.ones(len(query), dtype=bool)
    paths = {}
    for name, bias in biases.items():
        corrected = initial * integrate_gyro(ts[start:], gyro[start:], bias)
        q = Rotation.concatenate([baseline[:start], corrected])
        np.testing.assert_allclose((q[start].inv() * initial).magnitude(), 0, atol=1e-12)
        increments = (q[start:-1].inv() * q[start + 1 :]).as_rotvec()
        expected = ((gyro[start:-1] + gyro[start + 1 :]) / 2 - bias) * np.diff(ts[start:])[:, None]
        np.testing.assert_allclose(increments, expected, atol=3e-12, rtol=0)
        projected = Slerp(ts - ts[0], q)(knots - ts[0]).apply(
            native @ ir[:3, :3].T - np.cross(omega - (knots >= query[0])[:, None] * bias, ir[:3, 3])
        )
        velocity, _ = smooth_velocity(
            knots,
            projected,
            weights,
            tau_s=0.3,
            order=1,
            loss="huber",
            derivative_scale=(profile / 0.3) ** 2,
            **smoothing,
        )
        position = integrate_linear(knots, velocity, query)
        if name == "control":
            np.testing.assert_allclose(projected, base_world, atol=1e-11, rtol=0)
            np.testing.assert_allclose(position, base_p, atol=1e-10, rtol=0)
        paths[name] = (position[scoring], q[out_indices[scoring]])
        np.savez_compressed(
            output / f"{name}.npz",
            time=query[scoring],
            position=position[scoring],
            quaternion_xyzw=q[out_indices[scoring]].as_quat(),
        )

    tg, fix = load_export(ref_path, 6)
    ref = geodetic_enu(fix)
    yaw_path = result("offline", "report.json")
    yaw = json.loads(yaw_path.read_text())["fixed_scoring_yaw_rad"]
    fig, (xy, height) = plt.subplots(1, 2, figsize=(10, 4))
    cases = {}
    for name, (position, rotation) in paths.items():
        metrics, aligned = evaluate_positions(
            query[scoring],
            position,
            rotation,
            tg,
            ref,
            ir[:3, :3] @ [0, 0, 1],
            initial_yaw_rad=yaw,
        )
        metrics.update(horizontal_metrics(aligned))
        estimate, reference = aligned["initial_aligned"], aligned["reference"]
        error = estimate - reference
        metrics["height_rms_m"] = float(np.sqrt(np.mean(error[:, 2] ** 2)))
        cases[name] = metrics
        if name == "control":
            xy.plot(*reference[:, :2].T, color="black", linewidth=1, label="RTK")
            if not args.smoke:
                original = urban["cases"]["control"]["full_radar_metrics"]
                for key in ["horizontal_rmse_m", "height_rms_m", "horizontal_endpoint_m"]:
                    np.testing.assert_allclose(metrics[key], original[key], atol=1e-10, rtol=0)
        xy.plot(*estimate[:, :2].T, label=name)
        height.plot(aligned["time"] - query[0], error[:, 2], label=name)
    xy.set(xlabel="East (m)", ylabel="North (m)", aspect="equal")
    height.set(xlabel="Time since startup (s)", ylabel="Height error (m)")
    for ax in (xy, height):
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / "comparison.png", dpi=150)
    plt.close(fig)
    report = {
        "loop_estimate": loop["estimate"],
        "biases_imu_axes_rad_s": {k: v.tolist() for k, v in biases.items()},
        "activation_unix_s": float(query[0]),
        "initial_attitude": "Frozen Urban startup attitude",
        "assumption": "Direct transfer in raw IMU axes; shared unit and stable bias unverified",
        "scoring_yaw_rad": yaw,
        "smoke_scoring_only": args.smoke,
        "environment": env,
        "cases": cases,
        "input_sha256": {
            str(p): sha256(p) for p in [urban_path, loop_path, yaw_path, imu_path, ref_path]
        },
        "verified_frozen_inputs": urban["saved_sources_sha256"],
        "source_sha256": {str(Path(__file__)): sha256(Path(__file__))},
        "git_status": subprocess.check_output(["git", "status", "--porcelain"], text=True),
        "revision": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        or None,
        "runtime_s": time.perf_counter() - tick,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (output / Path(__file__).name).write_text(Path(__file__).read_text())


if __name__ == "__main__":
    main()
