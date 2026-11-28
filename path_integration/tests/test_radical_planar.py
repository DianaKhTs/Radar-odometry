"""Synthetic timing/support checks for the bounded real-data pilot."""

import io
import json
import runpy
import zipfile
from pathlib import Path

import numpy as np

api = runpy.run_path("scripts/evaluate_radical_planar.py")


def synthetic_consistency():
    time = np.arange(0, 50, 0.1)
    stamps = np.rint(time * 1e9).astype(np.int64)
    rows = np.zeros((len(time), 14))
    rows[:, 3] = 1  # Cauchy index.
    rows[:, 5] = 6 + 3 * np.sin(0.4 * time)
    rows[:, -1] = 1
    it = np.arange(-1, 51, 0.01)
    accel = np.zeros((len(it), 3))
    # Common IMU clock is 0.2 seconds behind the radar clock.
    accel[:, 2] = 1.2 * np.cos(0.4 * (it + 0.2)) + 0.3
    imu = {
        "gyro_ns": np.rint(it * 1e9).astype(np.int64),
        "gyro": np.zeros_like(accel),
        "accel_ns": np.rint(it * 1e9).astype(np.int64),
        "accel": accel,
    }
    config = {
        "supports": ["all"],
        "maximum_radar_gap_s": 0.25,
        "timing_offsets_s": [-0.2, -0.1, 0.0, 0.1, 0.2],
    }
    return rows, stamps, imu, config


def test_common_imu_clock_offset_applies_to_acceleration():
    rows, stamps, imu, config = synthetic_consistency()
    result = api["consistency_diagnostic"](rows, stamps, imu, config)["all"]
    best = result["best_training_hypothesis"]
    assert best["lag_s"] == 0.2
    assert best["doppler_sign_multiplier"] == 1
    assert best["test_rms_m_s2"] < 0.002


def test_masked_radar_values_do_not_leak_into_complete_windows():
    rows, stamps, imu, config = synthetic_consistency()
    rows[100, -1] = 0
    rows[100, 5:7] = np.nan
    first = api["consistency_diagnostic"](rows, stamps, imu, config)
    rows[100, 5:7] = 1e8
    second = api["consistency_diagnostic"](rows, stamps, imu, config)
    assert first == second


def test_temporal_split_smoothing_cannot_leak_test_acceleration_to_training():
    rows, stamps, imu, config = synthetic_consistency()
    first = api["consistency_diagnostic"](rows, stamps, imu, config)["all"]
    imu["accel"][imu["accel_ns"] >= 25 * 10**9, 2] += 10
    second = api["consistency_diagnostic"](rows, stamps, imu, config)["all"]
    for a, b in zip(first["hypotheses"], second["hypotheses"], strict=True):
        assert a["train_rms_m_s2"] == b["train_rms_m_s2"]
        assert a["training_offset_m_s2"] == b["training_offset_m_s2"]


def test_coherence_selection_preserves_coherent_zero_doppler(tmp_path):
    config = json.loads(Path("configs/radical_planar_coherence.json").read_text())
    buffer = io.BytesIO()
    np.savez(
        buffer,
        timestamp_ns=np.array(100),
        azimuth_deg=np.tile(np.linspace(-50, 50, 10), 2),
        radial_velocity_m_s=np.r_[np.zeros(10), np.ones(10) * 5],
        range_m=np.ones(20) * 10,
        angle_at_search_edge=np.zeros(20, bool),
        coherence=np.r_[np.ones(10), np.ones(10) * 0.1],
        range_bin=np.arange(20),
        doppler_bin=np.r_[np.ones(10) * 32, np.ones(10) * 42],
    )
    path = tmp_path / "known.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("cloud/frame_000000.npz", buffer.getvalue())
    rows, stamps, _ = api["cloud_fits"](path, config, tmp_path / "fits.npz", 1)
    assert (stamps == 100).all()
    assert (rows[rows[:, 2] == 0, 4] == 20).all()
    selected = rows[:, 2] > 0
    assert (rows[selected, 4] == 10).all()
    np.testing.assert_allclose(rows[selected, 5:7], 0, atol=1e-12)
    assert (rows[selected, 10] == 1).all()  # Selected detections are all zero Doppler.
