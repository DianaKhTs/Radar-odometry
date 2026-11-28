"""Verify saved trajectories and generate the brief's numerical tables."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from dsp_project.evaluation import evaluate_trajectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FILES = {}


def load(path: Path) -> dict:
    FILES[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return json.loads(path.read_text())


def main() -> None:
    study = ROOT / "results/20261116-compensated-tilt-01"
    report = load(study / "report.json")
    runs = [
        "20261116-baseline-study-pilot-01",
        "20261116-baseline-study-january-01",
        "20261116-posttest-20231213-first-stop-01",
    ]
    rows, height = [], []
    for label, rec, run in zip(
        ["2023-12-08", "2024-01-13", "2023-12-13*"], report["recordings"], runs, strict=True
    ):
        base = ROOT / "results" / run
        comparison = load(base / "report.json")
        with np.load(base / "evaluation_reference.npz") as ref:
            t, gt, gr = ref["time"], ref["position"], Rotation.from_quat(ref["quaternion_xyzw"])
        date = Path(rec["sequence"]).parent.name
        for method in ["baseline", "compensated", "uncompensated"]:
            path = study / f"{date}_{method}.npz"
            FILES[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
            with np.load(path) as saved:
                np.testing.assert_array_equal(t, saved["time"])
                m, _ = evaluate_trajectory(
                    t, saved["position"], Rotation.from_quat(saved["quaternion_xyzw"]), gt, gr
                )
            for key in ["ate_se3_rmse_m", "final_vertical_error_m"]:
                np.testing.assert_allclose(
                    m[key], rec["methods"][method]["metrics"][key], atol=1e-9
                )
        b, c, u = [
            rec["methods"][x]["metrics"] for x in ["baseline", "compensated", "uncompensated"]
        ]
        e = comparison["methods"]["eskf_all_x10"]["metrics"]
        np.testing.assert_allclose(b["duration_s"], e["duration_s"])
        gain = 100 * (1 - c["ate_se3_rmse_m"] / b["ate_se3_rmse_m"])
        rows.append(
            f"{label} & {b['ate_se3_rmse_m']:.3f} & {c['ate_se3_rmse_m']:.3f} & "
            f"{gain:.1f}\\% & {u['ate_se3_rmse_m']:.3f} & {e['ate_se3_rmse_m']:.3f} \\\\"
        )
        height.append(
            f"{label} & {b['final_vertical_error_m']:+.3f} & "
            f"{c['final_vertical_error_m']:+.3f} & "
            f"{b['rpe']['10']['translation_rmse_m']:.3f} & "
            f"{c['rpe']['10']['translation_rmse_m']:.3f} \\\\"
        )
    (HERE / "ate_table.tex").write_text(
        (
            "\\begin{tabular}{lrrrrr}\\toprule\n& \\multicolumn{2}{c}{ATE RMSE [m]"
            "} & Reduction & Uncompensated & ESKF $\\times10$\\\\\nRecording & Bas"
            "eline & Compensated & vs baseline & ATE [m] & ATE [m]\\\\\\midrule\n"
        )
        + "\n".join(rows)
        + "\n"
        + r"\bottomrule\end{tabular}"
    )
    (HERE / "height_table.tex").write_text(
        (
            "\\begin{tabular}{lrrrr}\\toprule\n& \\multicolumn{2}{c}{Signed endpoi"
            "nt height [m]} & \\multicolumn{2}{c}{10 s translation RPE [m]}\\\\\nR"
            "ecording & Baseline & Compensated & Baseline & Compensated\\\\\\midr"
            "ule\n"
        )
        + "\n".join(height)
        + "\n"
        + r"\bottomrule\end{tabular}"
    )
    (HERE / "evidence_manifest.json").write_text(json.dumps(FILES, indent=2) + "\n")
    print("Verified nine saved trajectories; generated both comparison tables.")


if __name__ == "__main__":
    main()
