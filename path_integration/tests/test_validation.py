import csv
import json
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose

from dsp_project.validation import apply_vertical_calibration, validate_recording


def test_frozen_calibration_uses_measured_speed_without_mutating_input() -> None:
    v = np.array([[2.0, 0.3, 0.04], [5.0, -0.2, 0.08]])
    prior = v.copy()
    coeff = np.array([0.01, 0.005])
    result = apply_vertical_calibration(v, coeff)
    assert_allclose(v, prior)
    assert_allclose(result[:, 2], [0.02, 0.045])
    assert_allclose(result[:, :2], v[:, :2])


def test_independent_validation_does_not_refit_frozen_model(tmp_path: Path) -> None:
    sequence = tmp_path / "sequence"
    radar = sequence / "ars548/points"
    radar.mkdir(parents=True)
    imu = sequence / "mti3dk"
    imu.mkdir()
    t = np.array([1.0, 1.01, 1.02])
    a = np.zeros((3, 11))
    a[:, 0] = t
    a[:, 3] = 9.81
    np.savetxt(imu / "imu.txt", a)
    (sequence / "tf_static.launch").write_text("<launch/>")
    header = (
        b"FIELDS x y z doppler doppler_std azimuth_std elevation_std\n"
        b"SIZE 4 4 4 4 4 4 4\nTYPE F F F F F F F\nWIDTH 6\nHEIGHT 1\nPOINTS 6\nDATA binary\n"
    )
    points = np.vstack([np.eye(3), -np.eye(3)])
    payload = (
        np.column_stack([points, np.zeros(6), np.full(6, 0.25), np.full((6, 2), 0.01)])
        .astype("<f4")
        .tobytes()
    )
    for stamp in t:
        (radar / f"{stamp}.pcd").write_bytes(header + payload)
    velocities = tmp_path / "velocity.csv"
    with velocities.open("w") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["time", "method", "status", "vx", "vy", "vz", "ref_vx", "ref_vy", "ref_vz"],
        )
        writer.writeheader()
        for stamp in t:
            writer.writerow(
                dict(
                    time=str(stamp),
                    method="cauchy",
                    status="ok",
                    vx=0,
                    vy=0,
                    vz=0,
                    ref_vx=0,
                    ref_vy=0,
                    ref_vz=0,
                )
            )
    cov_model = tmp_path / "cov.json"
    reg_model = tmp_path / "reg.json"
    config = tmp_path / "config.toml"
    cov_model.write_text(
        json.dumps(
            {
                "covariance": {
                    "floor_variance_m2_s2": [0.001, 0.002, 0.003],
                    "training_only_inflation": 1.2,
                }
            }
        )
    )
    reg_model.write_text(
        json.dumps(
            {
                "drift_diagnostics": {
                    "first_half_fit_regressions": {
                        "constant": {"coefficients": [0.01]},
                        "constant_forward_speed": {"coefficients": [0.01, 0.005]},
                    }
                }
            }
        )
    )
    config.write_text("accel_density=0.01\n")
    before = (cov_model.read_bytes(), reg_model.read_bytes())
    report = validate_recording(
        sequence, velocities, cov_model, reg_model, config, tmp_path / "result"
    )
    assert_allclose(report["frozen_model"]["floor_variance_m2_s2"], [0.001, 0.002, 0.003])
    assert report["calibration_transfer"]["uncorrected"]["vector_rmse_m_s"] == 0
    assert_allclose(
        report["calibration_transfer"]["pilot_constant"]["component_bias_m_s"], [0, 0, -0.01]
    )
    assert (cov_model.read_bytes(), reg_model.read_bytes()) == before
