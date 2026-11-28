"""Evaluation-only radar/reference lag screen; no estimator input is corrected."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from dsp_project.audit import sha256
from dsp_project.reference import Reference
from dsp_project.snail import load_transforms


def score(velocity: np.ndarray, reference: np.ndarray) -> dict:
    error = velocity - reference
    return {
        "vector_rmse_m_s": float(np.sqrt(np.mean(np.sum(error**2, axis=1)))),
        "component_rmse_m_s": np.sqrt(np.mean(error**2, axis=0)).tolist(),
        "bias_m_s": error.mean(axis=0).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs=2, help="Pilot then January development run")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # A small predeclared ±100 ms screen; optimum is a diagnostic, not a calibration.
    lags = np.linspace(-0.1, 0.1, 21)
    results = []
    for run in args.runs:
        manifest = json.loads((run / "manifest.json").read_text())
        paths = [Path(p) for p in manifest["input_sha256"]]
        reference_path = next(p for p in paths if p.name == "ref_tls_T_xt32.csv")
        velocity_path = next(p for p in paths if p.name == "velocity.csv")
        transform_path = next(p for p in paths if p.name == "tf_static.launch")
        ref = Reference.load(reference_path)
        transforms = load_transforms(transform_path)
        lr = np.linalg.solve(
            transforms["base_link_T_PandarXT-32"], transforms["base_link_T_ars548"]
        )
        with velocity_path.open() as stream:
            rows = [r for r in csv.DictReader(stream) if r["method"] == "cauchy"]
        t = np.array([float(r["time"]) for r in rows])
        v = np.array([[float(r["v" + a]) for a in "xyz"] for r in rows])
        # Compare every lag on exactly the same supported reference samples.
        use = np.logical_and.reduce([ref.valid_times(t + lag) for lag in lags])
        t, v = t[use], v[use]
        train = t < (t[0] + t[-1]) / 2
        scores = []
        for lag in lags:
            gt = ref.radar_velocity(t + lag, lr)
            scores.append(
                {
                    "lag_s": float(lag),
                    "first_half": score(v[train], gt[train]),
                    "second_half": score(v[~train], gt[~train]),
                }
            )
        best = min(range(len(lags)), key=lambda i: scores[i]["first_half"]["vector_rmse_m_s"])
        results.append(
            {
                "run": str(run),
                "input_sha256": {
                    str(p): sha256(p) for p in [reference_path, velocity_path, transform_path]
                },
                "samples": len(t),
                "selected_first_half_lag_s": float(lags[best]),
                "zero_lag": scores[10],
                "selected_lag": scores[best],
                "lag_grid": scores,
            }
        )
    pilot_lag = results[0]["selected_first_half_lag_s"]
    results[1]["frozen_pilot_lag"] = next(
        s for s in results[1]["lag_grid"] if np.isclose(s["lag_s"], pilot_lag)
    )
    report = {
        "interpretation": (
            "Evaluation-only diagnostic; compare v_radar(t) with reference(t+lag). "
            "First-half selection, second-half scoring. No timestamp or extrinsic "
            "correction deployed. Lag selection is confounded by differentiation, "
            "velocity biases, frame calibration and reference errors."
        ),
        "source_sha256": sha256(Path(__file__)),
        "recordings": results,
    }
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(
        json.dumps(
            {
                r["run"]: {
                    "lag_s": r["selected_first_half_lag_s"],
                    "zero_lag_second_half": r["zero_lag"]["second_half"],
                    "selected_lag_second_half": r["selected_lag"]["second_half"],
                }
                for r in results
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
