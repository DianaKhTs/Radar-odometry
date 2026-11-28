"""Read-only checks of the assessment's principal tables against saved evidence.

Run with the existing project environment. Reuses research metrics; does not run
estimators, change protocols, write files, or certify the physical reference.
"""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.spatial.transform import Rotation

from dsp_project.baseline_study import outage_metrics
from dsp_project.evaluation import evaluate_trajectory

ROOT = Path(__file__).resolve().parent.parent
ASSESSMENT = Path(__file__).with_name("assessment.md").read_text()
RECORDINGS = (
    (
        "20231208",
        "20261116-snail-velocity-reference-10seeds/seed-00",
        "20261116-baseline-study-pilot-01",
    ),
    ("20240113", "20261116-validation-20240113-velocity-01", "20261116-baseline-study-january-01"),
    (
        "20231213",
        "20261116-heldout-20231213-velocity-01",
        "20261116-posttest-20231213-first-stop-01",
    ),
)


def read_report(relative: str) -> dict:
    return json.loads((ROOT / "results" / relative).read_text())


def check_row(row: str) -> None:
    if row not in ASSESSMENT:
        raise AssertionError(f"Assessment table differs from saved evidence:\n{row}")


def check_metrics(actual: dict, expected: dict) -> None:
    for key, value in expected.items():
        if isinstance(value, dict):
            check_metrics(actual[key], value)
        elif value is None:
            if actual[key] is not None:
                raise AssertionError(f"Expected no supported metric for {key}")
        else:
            assert_allclose(actual[key], value, rtol=1e-10, atol=1e-10, err_msg=key)


def check_velocity(label: str, run: str) -> None:
    report = read_report(f"{run}/metrics.json")
    errors = {name: {} for name in report["methods"]}
    with (ROOT / "results" / run / "velocity.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["status"] == "ok":
                error = np.array([float(row[f"v{a}"]) - float(row[f"ref_v{a}"]) for a in "xyz"])
                if not np.isfinite(error).all():
                    raise AssertionError("Nonfinite velocity/reference error")
                errors[row["method"]][row["time"]] = error
    common = sorted(set.intersection(*(set(rows) for rows in errors.values())))
    assert len(common) == report["common_support_count"]
    values = {}
    for method, rows in errors.items():
        error = np.array([rows[t] for t in common])
        norm = np.linalg.norm(error, axis=1)
        values[method] = float(np.sqrt(np.mean(norm**2)))
        check_metrics(
            {
                "vector_rmse_m_s": values[method],
                "mean_vector_error_m_s": float(norm.mean()),
                "component_rmse_m_s": np.sqrt(np.mean(error**2, axis=0)),
                "component_bias_m_s": error.mean(axis=0),
            },
            {
                k: report["methods"][method]["common"][k]
                for k in (
                    "vector_rmse_m_s",
                    "mean_vector_error_m_s",
                    "component_rmse_m_s",
                    "component_bias_m_s",
                )
            },
        )
    assert_allclose(values["ols"], values["wls_doppler"], atol=1e-12)
    check_row(
        f"| `{label}` | {len(common)} | {values['ols']:.5f} | "
        f"{values['cauchy']:.5f} | {values['welsch']:.5f} | {values['ransac']:.5f} |"
    )


def load_trajectory(path: Path) -> tuple[np.ndarray, np.ndarray, Rotation]:
    with np.load(path) as saved:
        t, p, q = (saved[k] for k in ("time", "position", "quaternion_xyzw"))
    if not np.isfinite(np.r_[t, p.ravel(), q.ravel()]).all() or np.any(np.diff(t) <= 0):
        raise AssertionError(f"Invalid saved trajectory: {path}")
    assert_allclose(np.linalg.norm(q, axis=1), 1, atol=1e-10)
    return t, p, Rotation.from_quat(q)


def check_trajectories(label: str, run: str) -> None:
    report = read_report(f"{run}/report.json")
    directory = ROOT / "results" / run
    t, gt, gr = load_trajectory(directory / "evaluation_reference.npz")
    trajectories, metrics = {}, {}
    for method in ("radar_gyro", "eskf", "eskf_all_x10"):
        time, p, r = load_trajectory(directory / f"{method}.npz")
        assert_array_equal(time, t)
        metrics[method], _ = evaluate_trajectory(t, p, r, gt, gr)
        check_metrics(metrics[method], report["methods"][method]["metrics"])
        trajectories[method] = p
    b, e, x = (metrics[k] for k in ("radar_gyro", "eskf", "eskf_all_x10"))
    suffix = " (post-test)" if label == "20231213" else ""
    check_row(
        f"| `{label}`{suffix} | {b['ate_se3_rmse_m']:.4f} | "
        f"{e['ate_se3_rmse_m']:.4f} | {x['ate_se3_rmse_m']:.4f} | "
        f"{b['rpe']['1']['translation_rmse_m']:.5f} | "
        f"{x['rpe']['1']['translation_rmse_m']:.5f} |"
    )
    for location, ordinal in enumerate(("first", "second")):
        values = {}
        for method in ("radar_gyro", "eskf_all_x10"):
            name = f"drop{location}_5s_{method}"
            record = report["dropouts"][name]
            time, p, r = load_trajectory(directory / f"{name}.npz")
            assert_array_equal(time, t)
            actual = outage_metrics(
                t,
                p,
                r,
                gt,
                gr,
                trajectories[method],
                record["outage"]["start"],
                record["outage"]["end"],
                report["study_config"]["dropout_recovery_s"],
            )
            check_metrics(actual, record["outage_metrics"])
            values[method] = actual["outage_displacement_error_m"]
        if label != "20231213":
            check_row(
                f"| `{label}` / {ordinal} | {values['radar_gyro']:.3f} | "
                f"{values['eskf_all_x10']:.3f} |"
            )


def main() -> None:
    for label, velocity_run, trajectory_run in RECORDINGS:
        check_velocity(label, velocity_run)
        check_trajectories(label, trajectory_run)
    repeat = "20261116-snail-velocity-reference-10seeds"
    summary = read_report(f"{repeat}/summary.json")
    values = [
        read_report(f"{repeat}/seed-{seed:02d}/metrics.json")["methods"]["ransac"]["common"][
            "vector_rmse_m_s"
        ]
        for seed in summary["seeds"]
    ]
    expected = summary["methods"]["ransac"]
    assert_allclose(np.mean(values), expected["vector_rmse_mean_m_s"], atol=1e-12)
    assert_allclose(np.std(values, ddof=1), expected["vector_rmse_std_m_s"], atol=1e-12)
    drift = read_report("20261116-vertical-drift-diagnosis-03/report.json")
    for (label, _, _), recording in zip(RECORDINGS, drift["recordings"], strict=True):
        assert label in recording["sequence"]
        m = recording["oracle_metrics"]
        suffix = " (post-test)" if label == "20231213" else ""
        check_row(
            f"| `{label}`{suffix} | {m['baseline']['final_vertical_error_m']:+.3f} | "
            f"{m['ORACLE_orientation']['final_vertical_error_m']:+.3f} | "
            f"{m['ORACLE_velocity']['final_vertical_error_m']:+.3f} |"
        )
    print("Verified 3 velocity CSV comparisons, 9 saved trajectories, 12 outage cases,")
    print("10-seed RANSAC statistics and the principal assessment table rows.")
    print("Oracle table checked against its report; no estimator or reference reacquisition.")
    digest = hashlib.sha256(Path(__file__).with_name("assessment.md").read_bytes()).hexdigest()
    print(f"Assessment SHA-256: {digest}")


if __name__ == "__main__":
    main()
