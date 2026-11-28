"""Development ablations and covariance diagnostics; oracle cases are labeled."""

import csv
import json
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from scipy.stats import chi2

from dsp_project.audit import sha256
from dsp_project.cli import environment_report
from dsp_project.evaluation import evaluate_trajectory
from dsp_project.pcd import read_pcd
from dsp_project.reference import Reference
from dsp_project.snail import load_imu, load_transforms
from dsp_project.uncertainty import conditional_covariance, transport_covariance


def integrate_held(
    t: np.ndarray,
    midpoint_rotation: Rotation,
    omega: np.ndarray,
    radar_time: np.ndarray,
    velocity: np.ndarray,
    imu_from_radar: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Diagnostic constant-body-velocity prediction with explicit ages, no age cap.

    Input rotations are interval-midpoint world-from-IMU. Long holds are stress
    tests only, never replacement radar observations for a filter.
    """
    index = np.searchsorted(radar_time, t, side="right") - 1
    if np.any(index < 0):
        raise ValueError("No radar observation before requested integration start")
    age = t - radar_time[index]
    body = velocity[index[:-1]] @ imu_from_radar[:3, :3].T
    body -= np.cross(omega, imu_from_radar[:3, 3])
    increments = midpoint_rotation.apply(body) * np.diff(t)[:, None]
    return np.vstack([np.zeros(3), np.cumsum(increments, axis=0)]), age


def run_sensitivity(
    sequence: Path, reference_path: Path, velocity_csv: Path, baseline_npz: Path, output: Path
) -> dict:
    """Fixed pilot experiments, no baseline retuning or held-out claims."""
    started = time.perf_counter()
    ref = Reference.load(reference_path)
    base = np.load(baseline_npz)
    t = base["time"]
    r = Rotation.from_quat(base["quaternion_xyzw"])
    transforms = load_transforms(sequence / "tf_static.launch")
    ti, _, gyro = load_imu(sequence / "mti3dk/imu.txt")
    bg = gyro[ti < ti[0] + 10].mean(axis=0)
    g = np.column_stack([np.interp(t, ti, c) for c in gyro.T]) - bg
    omega = 0.5 * (g[:-1] + g[1:])
    lir = np.linalg.solve(transforms["base_link_T_PandarXT-32"], transforms["base_link_T_ars548"])
    lii = np.linalg.solve(transforms["base_link_T_PandarXT-32"], transforms["base_link_T_mti3dk"])
    ir = np.linalg.solve(transforms["base_link_T_mti3dk"], transforms["base_link_T_ars548"])
    rw = Slerp(ref.time - ref.time[0], ref.rotation)(t - ref.time[0])
    gt_r = rw * Rotation.from_matrix(lii[:3, :3])
    gt_p = np.column_stack([np.interp(t, ref.time, c) for c in ref.position.T]) + rw.apply(
        lii[:3, 3]
    )
    mid = (t[:-1] + t[1:]) / 2
    rmid = Slerp(t - t[0], r)(mid - t[0])
    oracle_rmid = Slerp(ref.time - ref.time[0], ref.rotation)(
        mid - ref.time[0]
    ) * Rotation.from_matrix(lii[:3, :3])
    with velocity_csv.open() as stream:
        rows = [row for row in csv.DictReader(stream) if row["method"] == "cauchy"]
    rt = np.array([float(row["time"]) for row in rows])
    rv = np.array([[float(row["v" + a]) for a in "xyz"] for row in rows])
    truth = np.array([[float(row["ref_v" + a]) for a in "xyz"] for row in rows])
    errors = rv - truth
    output.mkdir(parents=True, exist_ok=False)
    source = list(Path(__file__).parent.glob("*.py"))
    with ZipFile(output / "source_snapshot.zip", "x", compression=ZIP_DEFLATED) as z:
        for p in source:
            z.write(p, "src/dsp_project/" + p.name)
        for name in ("pyproject.toml", "uv.lock", "uv.toml", ".python-version"):
            z.write(name, name)
    report = {
        "purpose": "development-only sensitivity; oracle cases are not viable estimators",
        "config": {
            "dropout_durations_s": [0.25, 0.5, 1, 2, 5],
            "dropout_starts_elapsed_s": [20, 50, 90],
            "random_drop_fractions": [0.1, 0.3, 0.5],
            "seeds": list(range(10)),
            "operational_age_limit_s": 0.6,
            "covariance_split": "first temporal half fit, second half diagnostic",
            "angular_std_units": "radians assumed; export-unit provenance not fully verified",
            "cauchy_scale_m_s": 0.25,
        },
        "source_sha256": {str(p): sha256(p) for p in source},
        "input_sha256": {
            str(p): sha256(p)
            for p in (
                reference_path,
                velocity_csv,
                baseline_npz,
                sequence / "mti3dk/imu.txt",
                sequence / "tf_static.launch",
            )
        },
        "environment": environment_report(sequence),
        "archive_manifests": {
            p.name: json.loads(p.read_text())
            for p in (sequence.parent.parent / "archives").glob("*.manifest.json")
        },
        "ablations": {},
        "dropouts": [],
    }
    # Four matched-integrator cases isolate the effects of measured orientation/velocity.
    trajectories = {}
    ref_rv = ref.radar_velocity(rt, lir)
    cases = {
        "baseline": (rmid, r, rv),
        "ORACLE_orientation": (oracle_rmid, gt_r, rv),
        "ORACLE_velocity": (rmid, r, ref_rv),
        "ORACLE_both": (oracle_rmid, gt_r, ref_rv),
    }
    for name, (rm, rr, v) in cases.items():
        p, age = integrate_held(t, rm, omega, rt, v, ir)
        report["ablations"][name], aligned = evaluate_trajectory(t, p, rr, gt_p, gt_r)
        trajectories[name] = aligned
        if name == "baseline":
            baseline_position = p
            report["baseline_reproduction_max_position_difference_m"] = float(
                np.max(abs(p - base["position"]))
            )
    # Remove reference vertical velocity error only; explicitly oracle, not height clamping.
    velocity_world_error = rw.apply(
        (
            rv[np.searchsorted(rt, t, side="right") - 1]
            - truth[np.searchsorted(rt, t, side="right") - 1]
        )
        @ lir[:3, :3].T
    )
    report["reference_velocity_error_world_z_mean_m_s"] = float(velocity_world_error[:, 2].mean())
    for start in (20, 50, 90):
        for duration in (0.25, 0.5, 1, 2, 5):
            keep = ~((rt >= t[0] + start) & (rt < t[0] + start + duration))
            p, age = integrate_held(t, rmid, omega, rt[keep], rv[keep], ir)
            metrics, _ = evaluate_trajectory(t, p, r, gt_p, gt_r)
            metrics["max_horizontal_deviation_from_baseline_m"] = float(
                np.max(np.linalg.norm((p - baseline_position)[:, :2], axis=1))
            )
            report["dropouts"].append(
                {
                    "kind": "burst",
                    "start_s": start,
                    "injected_duration_s": duration,
                    "fraction_age_above_operational_limit": float(np.mean(age > 0.6)),
                    "max_age_s": float(age.max()),
                    **metrics,
                }
            )
    for fraction in (0.1, 0.3, 0.5):
        for seed in range(10):
            keep = np.random.default_rng(seed).random(len(rt)) >= fraction
            keep[rt < t[0]] = True
            p, age = integrate_held(t, rmid, omega, rt[keep], rv[keep], ir)
            metrics, _ = evaluate_trajectory(t, p, r, gt_p, gt_r)
            metrics["max_horizontal_deviation_from_baseline_m"] = float(
                np.max(np.linalg.norm((p - baseline_position)[:, :2], axis=1))
            )
            report["dropouts"].append(
                {
                    "kind": "random",
                    "drop_fraction": fraction,
                    "seed": seed,
                    "fraction_age_above_operational_limit": float(np.mean(age > 0.6)),
                    "max_age_s": float(age.max()),
                    **metrics,
                }
            )
    covariances = []
    for row, v in zip(rows, rv, strict=True):
        cloud = read_pcd(sequence / "ars548/points" / f"{row['time']}.pcd")
        xyz = np.column_stack([cloud[a] for a in "xyz"])
        good = (
            np.isfinite(xyz).all(axis=1)
            & np.isfinite(cloud["doppler"])
            & (np.linalg.norm(xyz, axis=1) > 0)
        )
        xyz = xyz[good]
        c = cloud[good]
        u = xyz / np.linalg.norm(xyz, axis=1)[:, None]
        residual = c["doppler"] + u @ v
        w = 1 / (1 + (residual / 0.25) ** 2)
        covariances.append(
            conditional_covariance(
                xyz, v, c["doppler_std"], c["azimuth_std"], c["elevation_std"], w
            )
        )
    cov = np.array(covariances)
    train = rt < (rt[0] + rt[-1]) / 2
    floor = np.maximum(
        np.mean(errors[train] ** 2, axis=0)
        - np.mean(np.diagonal(cov[train], axis1=1, axis2=2), axis=0),
        0,
    )
    expanded = cov + np.diag(floor)

    def squared_mahalanobis(covariance: np.ndarray, error: np.ndarray) -> np.ndarray:
        return np.einsum("ni,ni->n", error, np.linalg.solve(covariance, error[:, :, None])[:, :, 0])

    inflation = max(
        1.0,
        float(
            np.percentile(squared_mahalanobis(expanded[train], errors[train]), 95)
            / chi2.ppf(0.95, 3)
        ),
    )

    def coverage(covariance: np.ndarray, mask: np.ndarray) -> dict:
        e = errors[mask]
        c = covariance[mask]
        sd = np.sqrt(np.diagonal(c, axis1=1, axis2=2))
        return {
            "count": int(mask.sum()),
            "component_95_coverage": np.mean(abs(e) <= 1.96 * sd, axis=0).tolist(),
            "ellipsoid_95_coverage": float(np.mean(squared_mahalanobis(c, e) <= chi2.ppf(0.95, 3))),
            "median_predicted_std_m_s": np.median(sd, axis=0).tolist(),
        }

    report["covariance"] = {
        "model": "conditional fixed-influence measurement propagation; independent detections",
        "floor_variance_m2_s2": floor.tolist(),
        "training_only_inflation": inflation,
        "physical_train": coverage(cov, train),
        "physical_test": coverage(cov, ~train),
        "expanded_train": coverage(expanded * inflation, train),
        "expanded_test": coverage(expanded * inflation, ~train),
        "component_error_bias_test_m_s": errors[~train].mean(axis=0).tolist(),
    }
    gyro_cov = np.cov(gyro[ti < ti[0] + 10].T)
    gyro_term = transport_covariance(np.zeros((3, 3)), ir[:3, :3], ir[:3, 3], gyro_cov)
    relative = []
    for c in expanded * inflation:
        body = ir[:3, :3] @ c @ ir[:3, :3].T
        root = np.linalg.cholesky(body)
        white = np.linalg.solve(root, gyro_term)
        white = np.linalg.solve(root, white.T).T
        relative.append(np.linalg.eigvalsh(white).max())
    report["covariance"]["stationary_gyro_lever_arm_covariance_m2_s2"] = gyro_term.tolist()
    report["covariance"]["gyro_term_relative_largest_eigenvalue_median_max"] = np.percentile(
        relative, [50, 100]
    ).tolist()
    grid = np.arange(rt[0], rt[-1], 0.5)
    egrid = np.column_stack([np.interp(grid, rt, e) for e in errors.T])
    report["covariance"]["error_autocorrelation_at_0p5s"] = [
        float(np.corrcoef(e[:-1], e[1:])[0, 1]) for e in egrid.T
    ]
    np.savez_compressed(
        output / "covariance_diagnostics.npz",
        time=rt,
        covariance=cov,
        expanded_covariance=expanded * inflation,
        reference_error=errors,
        calibration_mask=train,
    )
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for name, p in trajectories.items():
        axes[0].plot(t - t[0], p[:, 2] - gt_p[:, 2], label=name)
    axes[0].set(
        xlabel="Elapsed time [s]", ylabel="Vertical error [m]", title="Oracle diagnostic ablations"
    )
    axes[0].legend(fontsize=7)
    for start in (20, 50, 90):
        a = [x for x in report["dropouts"] if x["kind"] == "burst" and x["start_s"] == start]
        axes[1].plot(
            [x["injected_duration_s"] for x in a],
            [x["max_horizontal_deviation_from_baseline_m"] for x in a],
            "-o",
            label=f"at {start}s",
        )
    axes[1].set(
        xlabel="Injected dropout [s]",
        ylabel="Max horizontal change vs baseline [m]",
        title="Long holds: stress tests only",
    )
    axes[1].legend()
    for i, kind in enumerate(("physical_test", "expanded_test")):
        axes[2].bar(
            np.arange(3) + i * 0.35,
            report["covariance"][kind]["component_95_coverage"],
            width=0.35,
            label=kind,
        )
    axes[2].axhline(0.95, color="k", ls="--")
    axes[2].set_xticks([0.175, 1.175, 2.175], ["x", "y", "z"])
    axes[2].set(ylabel="Second-half component coverage", title="Nominal 95% intervals")
    axes[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output / "diagnostics.png", dpi=140)
    plt.close(fig)
    report["runtime_s"] = time.perf_counter() - started
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
