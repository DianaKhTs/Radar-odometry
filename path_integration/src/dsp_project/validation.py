"""Independent recording validation with immutable pilot-trained models."""

import csv
import json
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from scipy.stats import chi2

from dsp_project.audit import sha256
from dsp_project.cli import environment_report
from dsp_project.pcd import read_pcd
from dsp_project.reference import Reference
from dsp_project.snail import load_imu, load_transforms
from dsp_project.trajectory import stationary_initialization
from dsp_project.uncertainty import conditional_covariance


def apply_vertical_calibration(velocity: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    """Frozen additive/speed-dependent correction using measured vx, never reference vx."""
    if velocity.ndim != 2 or velocity.shape[1] != 3 or coefficients.shape not in ((1,), (2,)):
        raise ValueError("Expected velocities (N,3) and one/two frozen coefficients")
    if not np.isfinite(velocity).all() or not np.isfinite(coefficients).all():
        raise ValueError("Finite calibration data required")
    corrected = velocity.copy()
    corrected[:, 2] -= coefficients[0]
    if len(coefficients) == 2:
        corrected[:, 2] -= coefficients[1] * velocity[:, 0]
    return corrected


def validate_recording(
    sequence: Path,
    velocity_csv: Path,
    covariance_model: Path,
    regression_model: Path,
    filter_config: Path,
    output: Path,
    reference_path: Path | None = None,
) -> dict:
    """Freeze external model parameters before reading validation reference columns.

    No covariance floor, inflation, Doppler scale, regression or timing fit is
    performed on this recording. IMU noise summaries are diagnostics only.
    """
    started = time.perf_counter()
    pilot_cov = json.loads(covariance_model.read_text())["covariance"]
    pilot_reg = json.loads(regression_model.read_text())["drift_diagnostics"][
        "first_half_fit_regressions"
    ]
    model = {
        "floor_variance_m2_s2": pilot_cov["floor_variance_m2_s2"],
        "inflation": pilot_cov["training_only_inflation"],
        "constant": pilot_reg["constant"]["coefficients"],
        "constant_forward_speed": pilot_reg["constant_forward_speed"]["coefficients"],
        "source_sha256": {
            str(p): sha256(p) for p in (covariance_model, regression_model, filter_config)
        },
        "policy": ("No fitting on validation sequence; correction uses measured forward velocity"),
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "frozen_model.json").write_text(json.dumps(model, indent=2) + "\n")
    paths = list(Path(__file__).parent.glob("*.py"))
    with ZipFile(output / "source_snapshot.zip", "x", compression=ZIP_DEFLATED) as z:
        for p in paths:
            z.write(p, "src/dsp_project/" + p.name)
        for p in ("pyproject.toml", "uv.lock"):
            z.write(p, p)
    with velocity_csv.open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["method"] == "cauchy"]
    if any(r["status"] != "ok" for r in rows):
        raise ValueError("Invalid Cauchy frame on validation sequence")
    t = np.array([float(r["time"]) for r in rows])
    velocity = np.array([[float(r["v" + a]) for a in "xyz"] for r in rows])
    truth = np.array([[float(r["ref_v" + a]) for a in "xyz"] for r in rows])
    errors = velocity - truth
    cov = []
    for row, v in zip(rows, velocity, strict=True):
        c = read_pcd(sequence / "ars548/points" / f"{row['time']}.pcd")
        xyz = np.column_stack([c[a] for a in "xyz"])
        norm = np.linalg.norm(xyz, axis=1)
        keep = np.isfinite(xyz).all(axis=1) & np.isfinite(c["doppler"]) & (norm > 0)
        xyz = xyz[keep]
        c = c[keep]
        u = xyz / np.linalg.norm(xyz, axis=1)[:, None]
        residual = c["doppler"] + u @ v
        w = 1 / (1 + (residual / 0.25) ** 2)
        cov.append(
            conditional_covariance(
                xyz, v, c["doppler_std"], c["azimuth_std"], c["elevation_std"], w
            )
        )
    cov = np.array(cov)
    expanded = (cov + np.diag(model["floor_variance_m2_s2"])) * model["inflation"]

    def coverage(c: np.ndarray) -> dict:
        sd = np.sqrt(np.diagonal(c, axis1=1, axis2=2))
        mahal = np.einsum("ni,ni->n", errors, np.linalg.solve(c, errors[:, :, None])[:, :, 0])
        return {
            "component_95_coverage": np.mean(abs(errors) <= 1.96 * sd, axis=0).tolist(),
            "ellipsoid_95_coverage": float(np.mean(mahal <= chi2.ppf(0.95, 3))),
            "median_std_m_s": np.median(sd, axis=0).tolist(),
        }

    report = {
        "policy": "Independent recording. Pilot model frozen, no validation refitting.",
        "sequence": str(sequence),
        "frames": len(t),
        "duration_s": float(t[-1] - t[0]),
        "source_sha256": {str(p): sha256(p) for p in paths},
        "input_sha256": {
            str(p): sha256(p)
            for p in (
                velocity_csv,
                covariance_model,
                regression_model,
                filter_config,
                sequence / "mti3dk/imu.txt",
                sequence / "tf_static.launch",
            )
        },
        "environment": environment_report(sequence),
        "frozen_model": model,
        "physical_covariance": coverage(cov),
        "frozen_expanded_covariance": coverage(expanded),
        "calibration_transfer": {},
        "imu_diagnostics": {},
    }
    variants = {
        "uncorrected": velocity,
        "pilot_constant": apply_vertical_calibration(velocity, np.array(model["constant"])),
        "pilot_speed_dependent": apply_vertical_calibration(
            velocity, np.array(model["constant_forward_speed"])
        ),
    }
    for name, v in variants.items():
        e = v - truth
        report["calibration_transfer"][name] = {
            "component_bias_m_s": e.mean(axis=0).tolist(),
            "component_rmse_m_s": np.sqrt(np.mean(e**2, axis=0)).tolist(),
            "vector_rmse_m_s": float(np.sqrt(np.mean(np.sum(e**2, axis=1)))),
        }
    ti, acc, gyro = load_imu(sequence / "mti3dk/imu.txt")
    for name, mask in [
        ("first_5s", ti < ti[0] + 5),
        ("first_10s", ti < ti[0] + 10),
        ("last_10s", ti > ti[-1] - 10),
    ]:
        radar = (t >= ti[mask][0]) & (t <= ti[mask][-1])
        report["imu_diagnostics"][name] = {
            "accel_white_density_proxy": (
                acc[mask].std(axis=0) * np.sqrt(np.median(np.diff(ti[mask])))
            ).tolist(),
            "gyro_white_density_proxy": (
                gyro[mask].std(axis=0) * np.sqrt(np.median(np.diff(ti[mask])))
            ).tolist(),
            "accel_std_norm_m_s2": float(np.linalg.norm(acc[mask].std(axis=0))),
            "gyro_std_norm_rad_s": float(np.linalg.norm(gyro[mask].std(axis=0))),
            "gyro_mean_rad_s": gyro[mask].mean(axis=0).tolist(),
            "radar_speed_p95_m_s": float(np.percentile(np.linalg.norm(velocity[radar], axis=1), 95))
            if radar.any()
            else None,
        }
    warm = ti < ti[0] + 10
    radar = (t >= ti[0]) & (t < ti[0] + 10)
    try:
        stationary_initialization(acc[warm], gyro[warm], velocity[radar])
        report["frozen_10s_initialization"] = "passed"
    except ValueError as exc:
        report["frozen_10s_initialization"] = "failed: " + str(exc)
    grid = np.arange(t[0], t[-1], 0.5)
    eg = np.column_stack([np.interp(grid, t, e) for e in errors.T])
    report["reference_error_correlation_0p5s"] = [
        float(np.corrcoef(e[:-1], e[1:])[0, 1]) if np.std(e) > 0 else None for e in eg.T
    ]
    if reference_path is not None:
        ref = Reference.load(reference_path)
        transforms = load_transforms(sequence / "tf_static.launch")
        li = np.linalg.solve(
            transforms["base_link_T_PandarXT-32"], transforms["base_link_T_mti3dk"]
        )[:3, :3]
        omega = (ref.rotation[:-1].inv() * ref.rotation[1:]).as_rotvec() / np.diff(ref.time)[
            :, None
        ]
        omega_imu = omega @ li
        mid = (ref.time[:-1] + ref.time[1:]) / 2
        observed = np.column_stack([np.interp(mid, ti, c) for c in gyro.T])
        residual = observed - omega_imu
        report["reference_gyro_residuals"] = {}
        for name, mask in [("first_10s", mid < ti[0] + 10), ("last_10s", mid > ti[-1] - 10)]:
            mask &= (mid >= ti[0]) & (mid <= ti[-1])
            report["reference_gyro_residuals"][name] = {
                "count": int(mask.sum()),
                "mean_rad_s": residual[mask].mean(axis=0).tolist(),
                "note": "Reference angular differences: diagnostic only, not a bias correction",
            }
        quality_path = reference_path.with_name("deviations.csv")
        dev = np.loadtxt(quality_path, delimiter=",")
        report["reference_quality"] = {
            "samples": len(dev),
            "pose_deviation_over_0p1m": int(np.sum(dev[:, 1] > 0.1)),
            "rotation_deviation_over_1deg": int(np.sum(dev[:, 2] > np.deg2rad(1))),
            "policy": "Raw reference retained; no validation estimator-dependent masking",
        }
        report["input_sha256"][str(reference_path)] = sha256(reference_path)
        report["input_sha256"][str(quality_path)] = sha256(quality_path)
    np.savez_compressed(
        output / "covariance.npz",
        time=t,
        covariance=cov,
        expanded_covariance=expanded,
        reference_error=errors,
        uncorrected_velocity=velocity,
        calibrated_velocity=variants["pilot_speed_dependent"],
    )
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for name, v in variants.items():
        axes[0].plot(t - t[0], v[:, 2] - truth[:, 2], label=name, lw=0.7)
    axes[0].set(xlabel="Elapsed time [s]", ylabel="Vertical velocity error [m/s]")
    axes[0].legend()
    for i, name in enumerate(("physical_covariance", "frozen_expanded_covariance")):
        axes[1].bar(
            np.arange(3) + i * 0.35, report[name]["component_95_coverage"], width=0.35, label=name
        )
    axes[1].axhline(0.95, color="k", ls="--")
    axes[1].set_xticks([0.175, 1.175, 2.175], ["x", "y", "z"])
    axes[1].set(ylabel="Validation component coverage", title="Pilot parameters unchanged")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output / "validation.png", dpi=140)
    plt.close(fig)
    report["runtime_s"] = time.perf_counter() - started
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
