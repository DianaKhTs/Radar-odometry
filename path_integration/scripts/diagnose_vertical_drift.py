"""Evaluation-only velocity/orientation oracles and vertical radar-geometry checks."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from dsp_project.audit import sha256
from dsp_project.evaluation import evaluate_trajectory
from dsp_project.pcd import read_pcd
from dsp_project.reference import Reference
from dsp_project.sensitivity import integrate_held
from dsp_project.snail import load_imu, load_transforms
from dsp_project.trajectory import reconstruct

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def diagnose(run: Path, output: Path, compare_zed: bool = False) -> tuple[dict, dict]:
    report = json.loads((run / "report.json").read_text())
    sequence = Path(report["environment"]["storage"]["path"])
    sources = [Path(p) for p in report["input_sha256"]]
    reference_path = next(p for p in sources if p.name == "ref_tls_T_xt32.csv")
    velocity_path = next(p for p in sources if p.name == "velocity.csv")
    covariance_path = next(p for p in sources if p.suffix == ".npz")
    transforms = load_transforms(sequence / "tf_static.launch")
    lidar = transforms["base_link_T_PandarXT-32"]
    li = np.linalg.solve(lidar, transforms["base_link_T_mti3dk"])
    lr = np.linalg.solve(lidar, transforms["base_link_T_ars548"])
    ir = np.linalg.solve(transforms["base_link_T_mti3dk"], transforms["base_link_T_ars548"])
    with np.load(run / "radar_gyro.npz") as saved:
        t, original, r = (
            saved["time"],
            saved["position"],
            Rotation.from_quat(saved["quaternion_xyzw"]),
        )
    ref = Reference.load(reference_path)
    rw = Slerp(ref.time - ref.time[0], ref.rotation)(t - ref.time[0])
    gr = rw * Rotation.from_matrix(li[:3, :3])
    gt = np.column_stack([np.interp(t, ref.time, c) for c in ref.position.T]) + rw.apply(li[:3, 3])
    ti, _, gyro = load_imu(sequence / "mti3dk/imu.txt")
    bg = np.array(report["initialization"]["gyro_bias_rad_s"])
    corrected = np.column_stack([np.interp(t, ti, c) for c in gyro.T]) - bg
    omega = (corrected[:-1] + corrected[1:]) / 2
    mid = (t[:-1] + t[1:]) / 2
    rmid = Slerp(t - t[0], r)(mid - t[0])
    oracle_mid = Slerp(ref.time - ref.time[0], ref.rotation)(
        mid - ref.time[0]
    ) * Rotation.from_matrix(li[:3, :3])
    with velocity_path.open() as stream:
        rows = [row for row in csv.DictReader(stream) if row["method"] == "cauchy"]
    rt = np.array([float(row["time"]) for row in rows])
    rv = np.array([[float(row["v" + a]) for a in "xyz"] for row in rows])
    truth = ref.radar_velocity(rt, lr)
    cases = {
        "baseline": (rmid, r, rv),
        "ORACLE_orientation": (oracle_mid, gr, rv),
        "ORACLE_velocity": (rmid, r, truth),
        "ORACLE_both": (oracle_mid, gr, truth),
    }
    metrics, aligned, positions = {}, {}, {}
    for name, (orientation_mid, orientation, velocity) in cases.items():
        p, _ = integrate_held(t, orientation_mid, omega, rt, velocity, ir)
        metrics[name], aligned[name] = evaluate_trajectory(t, p, orientation, gt, gr)
        positions[name] = p
    reproduction = float(np.max(abs(positions["baseline"] - original)))
    if reproduction > 1e-6:
        raise ValueError(f"Matched oracle integrator does not reproduce baseline: {reproduction}")
    rwr = Slerp(ref.time - ref.time[0], ref.rotation)(rt - ref.time[0]) * Rotation.from_matrix(
        lr[:3, :3]
    )
    up = rwr.inv().apply(np.tile([0, 0, 1.0], (len(rt), 1)))
    geometry = []
    for i, row in enumerate(rows):
        cloud = read_pcd(sequence / "ars548/points" / f"{row['time']}.pcd")
        xyz = np.column_stack([cloud[a] for a in "xyz"])
        keep = (
            np.isfinite(xyz).all(axis=1)
            & np.isfinite(cloud["doppler"])
            & (np.linalg.norm(xyz, axis=1) > 0)
        )
        u = xyz[keep] / np.linalg.norm(xyz[keep], axis=1)[:, None]
        residual = cloud["doppler"][keep] + u @ rv[i]
        weights = 1 / (1 + (residual / 0.25) ** 2)
        _, singular, vt = np.linalg.svd(np.sqrt(weights)[:, None] * u, full_matrices=False)
        geometry.append(
            [
                singular[0] / singular[-1],
                abs(vt[-1] @ up[i]),
                np.sqrt(np.average((u @ up[i]) ** 2, weights=weights)),
                np.sqrt(np.average(u[:, 0] ** 2, weights=weights)),
            ]
        )
    geometry = np.array(geometry)
    with np.load(covariance_path) as saved:
        if not np.array_equal(rt, saved["time"]):
            raise ValueError("Covariance timestamp mismatch")
        covariance = saved["expanded_covariance"]
    world_errors = rwr.apply(rv - truth)
    baseline = aligned["baseline"] - gt
    radar_error_path = positions["ORACLE_orientation"] - positions["ORACLE_both"]
    aligned_rotation = gr[0] * r[0].inv() * r
    world_up = np.tile([0, 0, 1.0], (len(t), 1))
    estimated_up = aligned_rotation.inv().apply(world_up)
    true_up = gr.inv().apply(world_up)
    tilt_error = np.rad2deg(np.arccos(np.clip(np.einsum("ni,ni->n", estimated_up, true_up), -1, 1)))
    ref_mid = (ref.time[:-1] + ref.time[1:]) / 2
    ref_omega = (ref.rotation[:-1].inv() * ref.rotation[1:]).as_rotvec() / np.diff(ref.time)[
        :, None
    ]
    ref_omega_imu = ref_omega @ li[:3, :3]
    measured_omega = np.column_stack([np.interp(ref_mid, ti, c) for c in gyro.T])
    residual = measured_omega - bg - ref_omega_imu
    valid = ref.valid_times(ref_mid) & (ref_mid >= ti[0]) & (ref_mid <= ti[-1])
    init_end = report["initialization"]["end_unix_s"]
    initial_window = (
        valid & (ref_mid > init_end - report["initialization"]["window_s"]) & (ref_mid <= init_end)
    )
    driving = valid & (np.interp(ref_mid, rt, np.linalg.norm(rv, axis=1)) > 1)
    result = {
        "sequence": str(sequence),
        "run": str(run),
        "oracle_metrics": metrics,
        "baseline_reproduction_max_abs_m": reproduction,
        "baseline_vertical_rmse_initial_pose_m": float(np.sqrt(np.mean(baseline[:, 2] ** 2))),
        "baseline_horizontal_rmse_initial_pose_m": metrics["baseline"][
            "initial_pose_horizontal_rmse_m"
        ],
        "radar_axes_velocity_error_rmse_m_s": np.sqrt(np.mean((rv - truth) ** 2, axis=0)).tolist(),
        "relative_tilt_error_p50_p95_max_final_deg": np.r_[
            np.percentile(tilt_error, [50, 95, 100]), tilt_error[-1]
        ].tolist(),
        "corrected_gyro_minus_reference_mean_rad_s": {
            "initial_window": residual[initial_window].mean(axis=0).tolist(),
            "driving_speed_over_1m_s": residual[driving].mean(axis=0).tolist(),
            "note": (
                "Evaluation-only reference angular differences; interpolation/calibration/"
                "reference error confounds bias inference"
            ),
        },
        "world_radar_velocity_error_mean_m_s": world_errors.mean(axis=0).tolist(),
        "integrated_radar_error_world_xyz_m": radar_error_path[-1].tolist(),
        "geometry_median_p05_p95": {
            name: np.percentile(geometry[:, j], [50, 5, 95]).tolist()
            for j, name in enumerate(
                [
                    "weighted_condition",
                    "weak_direction_abs_cos_world_vertical",
                    "weighted_rms_vertical_LOS_projection",
                    "weighted_rms_forward_LOS_projection",
                ]
            )
        },
        "median_predicted_radar_axes_std_m_s": np.median(
            np.sqrt(np.diagonal(covariance, axis1=1, axis2=2)), axis=0
        ).tolist(),
        "median_predicted_world_vertical_std_m_s": float(
            np.median(np.sqrt(np.einsum("ni,nij,nj->n", up, covariance, up)))
        ),
        "input_sha256": {
            str(p): sha256(p)
            for p in [
                run / "report.json",
                run / "radar_gyro.npz",
                reference_path,
                velocity_path,
                covariance_path,
            ]
        },
    }
    secondary_tilt = None
    if compare_zed:
        zed_path = sequence / "zed2i/imu.txt"
        tz, _, gz = load_imu(zed_path)
        j = np.clip(np.searchsorted(tz, t), 1, len(tz) - 1)
        gaps = tz[j] - tz[j - 1]
        result["input_sha256"][str(zed_path)] = sha256(zed_path)
        if t[0] < tz[0] or t[-1] > tz[-1] or np.any(gaps > 0.03):
            result["secondary_gyro_comparison"] = {
                "status": "unsupported_common_interval",
                "max_bracketing_gap_s": float(gaps.max()),
                "note": "No extrapolation or bridging of unsupported ZED gaps",
            }
        else:
            iz = np.linalg.solve(
                transforms["base_link_T_mti3dk"], transforms["base_link_T_zed2i_imu_link"]
            )[:3, :3]
            warm = (tz > init_end - report["initialization"]["window_s"]) & (tz <= init_end)
            bz = gz[warm].mean(axis=0)
            gz_in_i = np.column_stack([np.interp(t, tz, c) for c in gz.T]) @ iz.T
            pz, rz, _ = reconstruct(
                t,
                np.zeros_like(gz_in_i),
                gz_in_i,
                r[0],
                iz @ bz,
                np.zeros(3),
                radar_time=rt,
                radar_velocity=rv,
                imu_from_radar=ir,
            )
            zm, aligned["RAW_ZED_gyro"] = evaluate_trajectory(t, pz, rz, gt, gr)
            za = gr[0] * rz[0].inv() * rz
            secondary_tilt = np.rad2deg(
                np.arccos(np.clip(np.einsum("ni,ni->n", za.inv().apply(world_up), true_up), -1, 1))
            )
            result["secondary_gyro_comparison"] = {
                "status": "ok",
                "metrics": zm,
                "tilt_error_p50_p95_max_final_deg": np.r_[
                    np.percentile(secondary_tilt, [50, 95, 100]), secondary_tilt[-1]
                ].tolist(),
                "initial_bias_zed_axes_rad_s": bz.tolist(),
                "initial_gyro_std_zed_axes_rad_s": gz[warm].std(axis=0).tolist(),
                "max_bracketing_gap_s": float(gaps.max()),
                "policy": (
                    "Only raw gyro stream changed; supplied extrinsics rotate ZED gyro "
                    "into MTi axes. "
                    "Same radar, IMU-origin point, times, static bias window and initial pose; "
                    "no vendor orientation. Sampling/interpolation and gyro calibration "
                    "also differ."
                ),
            }
            np.savez_compressed(
                output / f"{sequence.parent.name}_raw_zed_gyro.npz",
                time=t,
                position=pz,
                quaternion_xyzw=rz.as_quat(),
            )
    label = sequence.parent.name
    np.savez_compressed(output / f"{label}_geometry.npz", time=rt, geometry=geometry)
    np.savez_compressed(
        output / f"{label}_oracle_errors.npz",
        time=t,
        reference=gt,
        **{k: p - gt for k, p in aligned.items()},
    )
    return result, {
        "time": t,
        "errors": {k: p - gt for k, p in aligned.items()},
        "tilt_error": tilt_error,
        "secondary_tilt_error": secondary_tilt,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare-zed-gyro", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "source.py").write_text(Path(__file__).read_text())
    results = []
    fig, axes = plt.subplots(
        len(args.runs), 3, figsize=(16, 3.4 * len(args.runs)), squeeze=False, layout="constrained"
    )
    for row, run in enumerate(args.runs):
        result, arrays = diagnose(run, args.output, args.compare_zed_gyro)
        results.append(result)
        for name, error in arrays["errors"].items():
            axes[row, 0].plot(arrays["time"] - arrays["time"][0], error[:, 2], label=name)
            axes[row, 1].plot(
                arrays["time"] - arrays["time"][0], np.linalg.norm(error[:, :2], axis=1), label=name
            )
        axes[row, 2].plot(
            arrays["time"] - arrays["time"][0],
            arrays["tilt_error"],
            label="Baseline relative tilt error",
        )
        if arrays["secondary_tilt_error"] is not None:
            axes[row, 2].plot(
                arrays["time"] - arrays["time"][0],
                arrays["secondary_tilt_error"],
                label="Raw ZED gyro relative tilt error",
            )
        for col, title in enumerate(
            ["Vertical error [m]", "Horizontal error [m]", "Tilt error [degrees]"]
        ):
            axes[row, col].set(
                xlabel="Elapsed time [s]", ylabel=title, title=Path(result["sequence"]).parent.name
            )
            axes[row, col].grid(alpha=0.2)
            axes[row, col].legend(fontsize=8)
    fig.suptitle(
        "Evaluation-only oracle controls; initial-pose alignment, no scale or height clamping"
    )
    fig.savefig(args.output / "oracle_comparison.png", dpi=140)
    plt.close(fig)
    report = {
        "policy": (
            "Evaluation-only diagnosis; oracle cases are not estimator baselines. "
            "No calibration fitted or deployed."
        ),
        "geometry_policy": (
            "Fixed Cauchy influence probes weighted LOS rank/weak direction, "
            "not physical inverse variance."
        ),
        "source_sha256": sha256(Path(__file__)),
        "recordings": results,
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({r["sequence"]: r["oracle_metrics"] for r in results}, indent=2))


if __name__ == "__main__":
    main()
