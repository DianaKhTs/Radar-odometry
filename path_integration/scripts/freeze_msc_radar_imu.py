"""Freeze a complete radar/raw-IMU candidate using checked predeclared gates."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from dsp_project.audit import sha256


def select_msc_candidate(report: dict) -> dict:
    """Apply predeclared development gates; collapse aliases to the physical control.

    A nominal ATE gain alone cannot promote aiding or inertial coasting. This
    function selects no biases/noise/calibration, and never uses unseen data.
    """
    if report.get("partial"):
        raise ValueError("Cannot freeze a smoke run")
    protocol = report["protocol"]
    limits = protocol["selection"]
    cases = report["cases"]
    base = cases["nominal__baseline"]["metrics"]
    decision = {
        "method": "baseline",
        "aiding_checks": {},
        "coasting_checks": [],
        "coasting_enabled": False,
    }
    for method in limits["priority"]:
        if method == "baseline":
            break
        c = cases[f"nominal__{method}"]
        m = c["metrics"]
        checks = {
            "distinct_aiding": any(e["accepted"] for e in c["tilt_decisions"]),
            "yaw_ate": m["ate_yaw_translation_rmse_m"]
            <= base["ate_yaw_translation_rmse_m"] * limits["yaw_ate_ratio_limit"],
            "local_1s": m["position_increment_rmse_m"]["1"]
            <= base["position_increment_rmse_m"]["1"] * limits["increment_1s_ratio_limit"],
            "height_rms": m["height_rmse_m"]
            <= base["height_rmse_m"] * limits["height_rms_ratio_limit"],
            "height_peak": m["height_peak_abs_m"]
            <= base["height_peak_abs_m"] * limits["height_peak_ratio_limit"]
            + limits["height_peak_allowance_m"],
            "endpoint": m["endpoint_error_m"]
            <= base["endpoint_error_m"] * limits["endpoint_ratio_limit"]
            + limits["endpoint_allowance_m"],
            "step": c["max_position_step_m"] <= limits["max_step_m"],
        }
        decision["aiding_checks"][method] = checks
        if all(checks.values()):
            decision["method"] = method
            break
    method = decision["method"]
    for label, held in cases.items():
        if held["method"] != method or held["outage"] is None:
            continue
        start, end = held["outage"].values()
        if not np.isclose(end - start, 2.0):
            continue
        coast_label = label + "_coast"
        if coast_label not in cases:
            raise ValueError(f"Missing coasting comparison: {coast_label}")
        coast = cases[coast_label]
        hm, cm = held["outage_metrics"], coast["outage_metrics"]
        checks = {
            "label": coast_label,
            "outage": cm["displacement_error_m"]
            <= hm["displacement_error_m"] * limits["coasting_outage_ratio_limit"]
            + limits["coasting_allowance_m"],
            "recovery": cm["recovery_5s_error_m"]
            <= hm["recovery_5s_error_m"] * limits["coasting_recovery_ratio_limit"]
            + limits["coasting_allowance_m"],
            "continuous_support": coast["operational_continuous_fraction"] == 1.0,
        }
        decision["coasting_checks"].append(checks)
    if len(decision["coasting_checks"]) != len(protocol["outages"]["moving_quantiles"]):
        raise ValueError("Complete two-second outage comparisons required before freeze")
    decision["coasting_enabled"] = all(
        all(c[k] for k in ["outage", "recovery", "continuous_support"])
        for c in decision["coasting_checks"]
    )
    return decision


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("study", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--receipt", type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists() or args.receipt.exists():
        raise ValueError("Freeze outputs must be new")
    path = args.study / "report.json"
    report = json.loads(path.read_text())
    # A recorded study remains valid after subsequent working-tree edits. Verify
    # the executed source archive, and separately retain this freeze tool's hash.
    with ZipFile(args.study / "source_snapshot.zip") as z:
        for source, digest in report["source_sha256"].items():
            if hashlib.sha256(z.read(source.lstrip("/"))).hexdigest() != digest:
                raise ValueError(f"Invalid executed source archive: {source}")
    decision = select_msc_candidate(report)
    cfg = copy.deepcopy(report["protocol"])
    cfg["version"] = "msc-radar-imu-candidate-v1"
    cfg["role"] = "Frozen after Urban A0 development; independent validation pending"
    method = decision["method"]
    default = method + "_coast" if decision["coasting_enabled"] else method
    cfg["methods"] = list(dict.fromkeys(["baseline", "legacy_tilt", method, default]))
    cfg["candidate_default_method"] = default
    cfg["candidate_operational_max_age_s"] = (
        cfg["coast_max_age_s"] if decision["coasting_enabled"] else cfg["base"]["max_radar_age_s"]
    )
    cfg["freeze"] = {
        "study_report_sha256": sha256(path),
        "decision": decision,
        "source_manifest_sha256": sha256(args.study / "frozen_manifest.json"),
        "validation_status": "development only; no claim of independent MSC validation",
    }
    args.receipt.mkdir(parents=True)
    with args.output.open("x") as stream:
        stream.write(json.dumps(cfg, indent=2) + "\n")
    receipt = {
        "candidate_path": str(args.output),
        "candidate_sha256": sha256(args.output),
        "selection": decision,
        "study": str(args.study),
        "report_sha256": sha256(path),
        "freeze_code_sha256": {
            str(p): sha256(p) for p in [Path(__file__), Path("src/dsp_project/protocol.py")]
        },
    }
    (args.receipt / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    (args.receipt / "frozen_protocol.json").write_text(args.output.read_text())
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
