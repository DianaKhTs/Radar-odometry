import tomllib
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from dsp_project.baseline_study import noise_cases, outage_metrics, run_baseline_study
from dsp_project.stationarity import baseline_stop_inputs
from dsp_project.trajectory import reconstruct


def test_noise_groups_change_only_the_declared_density():
    noise = np.arange(1, 13, dtype=float)
    cases = noise_cases(noise, 10)
    for i, name in enumerate(["accel", "gyro", "gyro_bias_rw", "accel_bias_rw"]):
        ratio = cases["eskf_" + name + "_x10"][0] / noise
        expected = np.ones(12)
        expected[3 * i : 3 * i + 3] = 10
        assert_allclose(ratio, expected)
    assert_allclose(cases["eskf"][0], noise)


def test_revised_initialization_cannot_be_mislabelled_frozen(tmp_path):
    with pytest.raises(ValueError, match="cannot be labelled"):
        run_baseline_study(*([tmp_path] * 8), frozen_test=True, first_stationary_init=True)


def test_stop_bias_refresh_is_causal_spaced_and_gated():
    config = tomllib.loads(Path("configs/stationarity.toml").read_text())
    time = np.arange(0, 5.01, 0.01)
    rt = np.array([0.005, 0.5, 2.005, 4.005])
    evidence = [
        dict(
            gyro_mean=[0, 0, mean],
            gyro_covariance=(np.eye(3) * 1e-6).tolist(),
            accel_mean=[0, 0, 9.80665],
        )
        for mean in [0.001, 0.1, 0.001, 1.0]
    ]
    history, tilt, updates = baseline_stop_inputs(
        time, rt, np.ones(4, bool), evidence, np.zeros(3), np.eye(3) * 1e-6, 1e-5, config
    )
    assert len(updates) == 3
    assert [u["accepted"] for u in updates] == [True, True, False]
    assert_allclose(history[0], 0)
    assert_allclose(history[1, 2], 0.0005, atol=1e-9)
    assert history[-1, 2] < 0.001
    assert np.isfinite(tilt[:, 0]).sum() == 3
    assert all(np.linalg.eigvalsh(u["covariance"]).min() > 0 for u in updates)
    shortened, _, _ = baseline_stop_inputs(
        time[:200], rt, np.ones(4, bool), evidence, np.zeros(3), np.eye(3) * 1e-6, 1e-5, config
    )
    assert_allclose(history[:200], shortened)


def test_bias_history_reduces_synthetic_heading_drift_without_rewriting_history():
    time = np.linspace(0, 10, 1001)
    gyro = np.tile([0, 0, 0.001], (len(time), 1))
    history = np.zeros_like(gyro)
    history[time >= 5, 2] = 0.001
    common = dict(radar_time=time, radar_velocity=np.zeros_like(gyro), imu_from_radar=np.eye(4))
    p, corrected, _ = reconstruct(
        time,
        np.zeros_like(gyro),
        gyro,
        Rotation.identity(),
        np.zeros(3),
        np.zeros(3),
        gyro_bias_history=history,
        **common,
    )
    _, baseline, _ = reconstruct(
        time, np.zeros_like(gyro), gyro, Rotation.identity(), np.zeros(3), np.zeros(3), **common
    )
    assert_allclose(p, 0)
    assert_allclose(corrected[:501].as_quat(), baseline[:501].as_quat())
    assert_allclose(corrected[-1].as_rotvec(), [0, 0, 0.005], atol=1e-12)


def test_tilt_correction_is_bounded_and_does_not_observe_pure_yaw():
    time = np.linspace(0, 1, 101)
    gyro = np.zeros((len(time), 3))
    measurements = np.full_like(gyro, np.nan)
    measurements[50] = [0, 0, 9.80665]
    common = dict(
        radar_time=time,
        radar_velocity=gyro,
        imu_from_radar=np.eye(4),
        tilt_measurements=measurements,
    )
    initial = Rotation.from_euler("x", 2, degrees=True)
    _, rotation, _ = reconstruct(time, gyro, gyro, initial, np.zeros(3), np.zeros(3), **common)
    assert_allclose(rotation[49].magnitude(), initial.magnitude())
    assert_allclose(np.rad2deg(rotation[-1].magnitude()), 1.6, atol=1e-10)
    yaw = Rotation.from_euler("z", 30, degrees=True)
    _, rotation, _ = reconstruct(time, gyro, gyro, yaw, np.zeros(3), np.zeros(3), **common)
    assert_allclose(rotation[-1].as_matrix(), yaw.as_matrix(), atol=1e-12)
    measurements[50] = [0, np.nan, 9.8]
    with pytest.raises(ValueError, match="tilt"):
        reconstruct(time, gyro, gyro, yaw, np.zeros(3), np.zeros(3), **common)


def test_outage_metrics_do_not_hide_bad_segments_by_alignment():
    t = np.linspace(0, 10, 1001)
    gt = np.column_stack([t, np.zeros_like(t), np.zeros_like(t)])
    bad = gt.copy()
    bad[:, 0] += np.clip(t - 3, 0, 2)
    rotations = Rotation.identity(len(t))
    metrics = outage_metrics(t, bad, rotations, gt, rotations, gt, 3, 5, 5)
    assert_allclose(metrics["outage_displacement_error_m"], 2)
    assert_allclose(metrics["recovery_displacement_error_m"], 0)
    assert_allclose(metrics["max_deviation_from_unmasked_m"], 2)
