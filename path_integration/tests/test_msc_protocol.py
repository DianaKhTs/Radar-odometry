"""Safety of candidate promotion when local/global metrics disagree."""

import copy
import json
import runpy
from pathlib import Path

import pytest

select = runpy.run_path("scripts/freeze_msc_radar_imu.py")["select_msc_candidate"]


def example_report():
    protocol = json.loads(Path("configs/msc_radar_imu_study.json").read_text())
    metric = dict(
        ate_yaw_translation_rmse_m=10.0,
        height_rmse_m=5.0,
        height_peak_abs_m=10.0,
        endpoint_error_m=5.0,
        position_increment_rmse_m={"1": 1.0},
    )
    cases = {}
    for method in ["baseline", "uncertainty_gain", "uncertainty_gate"]:
        cases[f"nominal__{method}"] = dict(
            method=method,
            metrics=copy.deepcopy(metric),
            tilt_decisions=[{"accepted": True}],
            max_position_step_m=0.1,
            outage=None,
        )
        for location in range(2):
            for coast in [False, True]:
                name = method + ("_coast" if coast else "")
                cases[f"drop{location}_2s__{name}"] = dict(
                    method=name,
                    outage={"start": 20.0, "end": 22.0},
                    outage_metrics=dict(
                        displacement_error_m=2.0 if coast else 1.0, recovery_5s_error_m=0.5
                    ),
                    operational_continuous_fraction=1.0,
                )
    return dict(protocol=protocol, cases=cases, partial=False)


def test_local_degradation_vetoes_better_ate_and_bad_coasting():
    report = example_report()
    for method in ["uncertainty_gain", "uncertainty_gate"]:
        metric = report["cases"][f"nominal__{method}"]["metrics"]
        metric["ate_yaw_translation_rmse_m"] = 1.0
        metric["position_increment_rmse_m"]["1"] = 2.0
    decision = select(report)
    assert decision["method"] == "baseline"
    assert not decision["coasting_enabled"]
    assert all(not c["outage"] for c in decision["coasting_checks"])


def test_aliases_are_not_promoted_and_incomplete_studies_cannot_freeze():
    report = example_report()
    for method in ["uncertainty_gain", "uncertainty_gate"]:
        report["cases"][f"nominal__{method}"]["tilt_decisions"] = [{"accepted": False}]
    assert select(report)["method"] == "baseline"
    report["partial"] = True
    with pytest.raises(ValueError, match="smoke"):
        select(report)
    report["partial"] = False
    del report["cases"]["drop1_2s__baseline_coast"]
    with pytest.raises(ValueError, match="Missing coasting"):
        select(report)
