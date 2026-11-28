"""Recompute MSC metrics and regress checked radar/gyro controls without ESKF runs."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from dsp_project.audit import sha256
from dsp_project.evaluation import evaluate_positions
from dsp_project.mscrad4r import geodetic_enu, load_export
from dsp_project.protocol import load_inputs, run_method


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("study", type=Path)
    ap.add_argument("--sequence", type=Path, default=Path("data/raw/mscrad4r/URBAN_A0"))
    ap.add_argument("--frozen", type=Path)
    ap.add_argument("--raw-smoke", type=Path)
    ap.add_argument("--snail", action="store_true")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        raise ValueError("New validation receipt required")
    report = json.loads((args.study / "report.json").read_text())
    gt, fix = load_export(args.sequence / "4_NAVIGATION/RTK_GPS.txt", 6)
    ref = geodetic_enu(fix)
    forward = np.array(report["calibration"]["T_imu_radar"])[:3, :3] @ [0, 0, 1]
    verified = {
        "metric_recomputations": 0,
        "gap_checks": 0,
        "frozen_cases": 0,
        "regression": {},
        "source_sha256": {str(Path(__file__)): sha256(Path(__file__))},
    }
    for label, c in report["cases"].items():
        with np.load(args.study / f"{label}.npz") as z:
            assert np.isfinite(z["position"]).all()
            m, aligned = evaluate_positions(
                z["time"], z["position"], Rotation.from_quat(z["quaternion_xyzw"]), gt, ref, forward
            )
            error = aligned["initial_aligned"] - aligned["reference"]
            m["height_rmse_m"] = float(np.sqrt(np.mean(error[:, 2] ** 2)))
            m["height_peak_abs_m"] = float(abs(error[:, 2]).max())
            assert m == c["metrics"], label
            verified["metric_recomputations"] += 1
            if c["outage"]:
                start, end = c["outage"].values()
                for e in c["tilt_decisions"]:
                    if e["accepted"]:
                        assert e["window_end"] < start or e["window_start"] >= end
                        verified["gap_checks"] += 1
                if not z["age_support"].all():
                    first = np.flatnonzero(~z["age_support"])[0]
                    assert not z["continuous_support"][first:].any()
    for name, old in [("baseline", "cauchy"), ("legacy_tilt", "compensated")]:
        with (
            np.load(args.study / f"nominal__{name}.npz") as a,
            np.load(Path("results/20261116-msc-models-01") / f"{old}.npz") as b,
        ):
            assert np.array_equal(a["time"], b["time"])
            maximum = float(abs(a["position"] - b["position"]).max())
            assert maximum == 0
            assert np.array_equal(a["quaternion_xyzw"], b["quaternion_xyzw"])
            verified["regression"][name] = maximum
    if args.frozen:
        frozen = json.loads((args.frozen / "report.json").read_text())
        for label in frozen["cases"]:
            with (
                np.load(args.study / f"{label}.npz") as a,
                np.load(args.frozen / f"{label}.npz") as b,
            ):
                for key in a.files:
                    assert np.array_equal(a[key], b[key], equal_nan=True), (label, key)
            verified["frozen_cases"] += 1
    if args.raw_smoke:
        cached = Path("results/20261116-msc-models-01")
        with (
            np.load(args.raw_smoke / "velocity_covariance.npz") as a,
            np.load(cached / "velocity_covariance.npz") as b,
        ):
            assert len(a["time"]) == 300
            assert np.array_equal(a["covariance"], b["covariance"][:300])
        with (
            np.load(args.raw_smoke / "nominal__baseline.npz") as a,
            np.load(args.study / "nominal__baseline.npz") as b,
        ):
            assert np.array_equal(a["position"], b["position"][: len(a["position"])])
        verified["fresh_300_scan_fit_covariance_and_baseline_exact"] = True
    if args.snail:
        protocol = json.loads(Path("configs/candidate_protocol.json").read_text())
        runs = [
            "20261116-baseline-study-pilot-01",
            "20261116-baseline-study-january-01",
            "20261116-posttest-20231213-first-stop-01",
        ]
        for name in runs:
            data = load_inputs(Path("results") / name, protocol)
            for method in ["radar_gyro", "compensated"]:
                p, r, _, _ = run_method(data, protocol, method, np.ones(len(data["rt"]), bool))
                old = (
                    Path("results/20261116-candidate-v1-dropouts-01")
                    / data["root"].parent.name
                    / f"{method}.npz"
                )
                with np.load(old) as z:
                    maximum = float(abs(p - z["position"]).max())
                    assert maximum == 0, (name, method, maximum)
                    assert np.array_equal(r.as_quat(), z["quaternion_xyzw"])
                verified["regression"][name + "_" + method] = maximum
    args.output.write_text(json.dumps(verified, indent=2) + "\n")
    print(json.dumps(verified, indent=2))


if __name__ == "__main__":
    main()
