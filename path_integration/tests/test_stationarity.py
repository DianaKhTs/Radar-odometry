import tomllib
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from dsp_project.eskf import ESKF
from dsp_project.stationarity import (
    assess_window,
    detect_stops,
    initialize_first_stationary,
    initialize_stationary,
    stationary_prior,
)


def samples():
    cfg = tomllib.loads(Path("configs/stationarity.toml").read_text())
    t = np.arange(0, 12, 0.01)
    rt = np.arange(0, 12, 0.05)
    accel = np.tile([0.0, 0.0, 9.80665], (len(t), 1))
    accel[:, 2] += 0.32 * np.sin(2 * np.pi * 22 * t)
    gyro = np.tile([0.01, -0.02, 0.003], (len(t), 1))
    v = np.zeros((len(rt), 3))
    v[:, 2] = 0.10 * np.sin(2 * np.pi * rt)
    cov = np.tile(np.diag([0.025, 0.055, 0.17]) ** 2, (len(rt), 1, 1))
    return cfg, t, accel, gyro, rt, v, cov


def test_vibration_and_vertical_noise_do_not_prevent_initialization():
    cfg, t, a, g, rt, v, c = samples()
    assert np.linalg.norm(a.std(axis=0)) > 0.2
    _, bg, _, info = initialize_stationary(t, a, g, rt, v, c, cfg)
    assert info["evidence"]["candidate"]
    assert_allclose(bg, [0.01, -0.02, 0.003], atol=1e-12)


def test_motion_and_uninformative_covariance_are_rejected():
    cfg, t, a, g, rt, v, c = samples()
    v[:, 0] = 0.05
    assert not assess_window(10, t, a, g, rt, v, c, cfg)["candidate"]
    v[:, 0] = 0
    assert not assess_window(10, t, a, g, rt, v, c * 100, cfg)["candidate"]
    assert not assess_window(20, t, a, g, rt, v, c, cfg)["candidate"]


def test_causal_entry_and_release():
    cfg, t, a, g, rt, v, c = samples()
    cfg["initialization_end_s"] = 0.0  # Bias is supplied a priori in this detector-only test.
    before = assess_window(3, t, a, g, rt, v, c, cfg)
    v[rt > 4, 0] = 2
    after = assess_window(3, t, a, g, rt, v, c, cfg)
    assert before == after
    flags, _ = detect_stops(t, a, g, rt, v, c, np.array([0.01, -0.02, 0.003]), cfg)
    assert flags[(rt > 3) & (rt < 4)].all()
    assert not flags[rt > 6].any()


def test_stop_updates_correct_velocity_and_bias_but_not_reset_position():
    f = ESKF(Rotation.identity(), np.zeros(3), np.zeros(3), np.ones(12) * 0.001)
    f.position = np.array([10.0, 20.0, 3.0])
    f.velocity = np.array([0.05, -0.02, 0.01])
    f.zero_velocity_update(np.eye(3) * 0.01**2)
    f.zero_rate_update(np.array([0.001, -0.002, 0.001]), np.eye(3) * 1e-7)
    assert np.linalg.norm(f.velocity) < 0.003
    assert_allclose(f.position, [10, 20, 3])
    assert_allclose(f.gyro_bias, [0.001, -0.002, 0.001], atol=0.0001)
    assert np.linalg.eigvalsh(f.covariance).min() > 0


def test_stop_updates_use_only_fresh_nonoverlapping_windows():
    from dsp_project.fusion_experiment import filter_stream

    cfg, _, _, _, _, _, _ = samples()
    t = np.linspace(0, 2, 201)
    rt = np.array([0.0, 0.3, 0.6, 1.5, 2.0])
    info = [
        {"gyro_mean": [0, 0, 0.001], "gyro_covariance": (np.eye(3) * 1e-7).tolist()} for _ in rt
    ]
    _, _, diag = filter_stream(
        t,
        np.tile([0, 0, 9.80665], (201, 1)),
        np.tile([0, 0, 0.001], (201, 1)),
        rt,
        np.zeros((5, 3)),
        np.tile(np.eye(3) * 0.01, (5, 1, 1)),
        Rotation.identity(),
        np.zeros(3),
        np.zeros(3),
        np.eye(4),
        np.ones(12) * 0.001,
        np.eye(3) * 1e-6,
        16.266236,
        stop_flags=np.ones(5, bool),
        stop_evidence=info,
        stop_config=cfg,
        stop_mode="both",
    )
    assert len(diag["updates"]) == 0  # No Doppler/ZUPT arithmetic double counting.
    assert [(u["time"], u["kind"]) for u in diag["stop_updates"]] == [
        (0.0, "zero_velocity"),
        (0.0, "zero_rate"),
        (2.0, "zero_velocity"),
        (2.0, "zero_rate"),
    ]


def test_initialization_covariance_preserves_unobservable_tilt_bias_combination():
    from dsp_project.eskf import skew

    cfg, _, _, _, _, _, _ = samples()
    gravity = np.array([0.4, -0.8, 9.76])
    accel_cov = np.diag([0.01, 0.02, 0.03]) ** 2
    gyro_cov = np.diag([0.001, 0.002, 0.003]) ** 2
    p = stationary_prior(gravity, accel_cov, gyro_cov, cfg)
    h = np.zeros((3, 15))
    h[:, 6:9] = skew(gravity)
    h[:, 12:15] = np.eye(3)
    assert_allclose(h @ p @ h.T, accel_cov, atol=1e-14)
    direction = gravity / np.linalg.norm(gravity)
    assert_allclose(
        direction @ p[6:9, 6:9] @ direction,
        np.deg2rad(cfg["initial_yaw_std_deg"]) ** 2,
    )
    assert_allclose(p[9:12, 9:12], gyro_cov)
    assert np.linalg.eigvalsh(p).min() > 0
    assert np.linalg.norm(p[6:9, 12:15]) > 0


def test_first_stationary_policy_uses_early_window_before_vehicle_moves():
    import pytest

    cfg, t, a, g, rt, v, c = samples()
    v[rt > 8, 0] = 2
    with pytest.raises(ValueError, match="rejected"):
        initialize_stationary(t, a, g, rt, v, c, cfg)
    _, bias, _, info, actual = initialize_first_stationary(t, a, g, rt, v, c, cfg)
    assert actual["initialization_end_s"] == 5
    assert cfg["initialization_end_s"] == 10
    assert info["search_attempts"] == 1
    assert_allclose(bias, [0.01, -0.02, 0.003])
