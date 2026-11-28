import tomllib
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose

from dsp_project.tilt_aiding import gravity_observations


def test_acceleration_and_turn_compensation_and_causality():
    cfg = tomllib.loads(Path("configs/tilt_aiding.toml").read_text())
    t = np.arange(0, 8.01, 0.01)
    rt = t[::5]
    for rate, acceleration in [(0, 1), (0.2, 0)]:
        ir = np.eye(4)
        ir[:3, 3] = [0.1, 0, 0.3]
        gyro = np.tile([0, 0, rate], (len(t), 1))
        velocity = np.column_stack([2 + acceleration * rt, np.zeros_like(rt), np.zeros_like(rt)])
        velocity += np.cross([0, 0, rate], ir[:3, 3])
        force = np.column_stack(
            [np.full_like(t, acceleration), rate * (2 + acceleration * t), np.full_like(t, 9.80665)]
        )
        cov = np.tile(np.eye(3) * 0.01**2, (len(rt), 1, 1))
        obs, info = gravity_observations(
            t, force, gyro, np.zeros(3), np.zeros(3), rt, velocity, cov, ir, cfg
        )
        assert sum(p["accepted"] for p in info) > 0
        assert_allclose(
            obs[np.isfinite(obs[:, 0])],
            np.tile([0, 0, 9.80665], (np.isfinite(obs[:, 0]).sum(), 1)),
            atol=1e-5,
        )
        short, _ = gravity_observations(
            t[:401],
            force[:401],
            gyro[:401],
            np.zeros(3),
            np.zeros(3),
            rt[rt <= 4],
            velocity[rt <= 4],
            cov[rt <= 4],
            ir,
            cfg,
        )
        assert_allclose(short, obs[:401], equal_nan=True)


def test_dropouts_do_not_create_gravity_updates():
    cfg = tomllib.loads(Path("configs/tilt_aiding.toml").read_text())
    t = np.arange(0, 6, 0.01)
    rt = np.array([0.0, 0.1, 2.0, 4.0, 5.0])
    a = np.tile([0, 0, 9.80665], (len(t), 1))
    obs, info = gravity_observations(
        t,
        a,
        np.zeros_like(a),
        np.zeros(3),
        np.zeros(3),
        rt,
        np.zeros((5, 3)),
        np.tile(np.eye(3), (5, 1, 1)),
        np.eye(4),
        cfg,
    )
    assert not np.isfinite(obs).any()


def test_full_support_and_initialization_exclusion_after_masking():
    cfg = tomllib.loads(Path("configs/tilt_aiding.toml").read_text())
    t = np.arange(0, 8.01, 0.01)
    rt = np.arange(0.25, 8, 0.05)
    a = np.tile([0.0, 0.0, 9.80665], (len(t), 1))
    v = np.zeros((len(rt), 3))
    c = np.tile(np.eye(3) * 0.01**2, (len(rt), 1, 1))
    keep = ~((rt >= 3) & (rt < 4))
    obs, records = gravity_observations(
        t,
        a,
        np.zeros_like(a),
        np.zeros(3),
        np.zeros(3),
        rt[keep],
        v[keep],
        c[keep],
        np.eye(4),
        cfg,
        minimum_window_start=1.0,
    )
    for item in records:
        if item["accepted"]:
            assert item["window_start"] >= 1
            assert item["window_end"] - item["window_start"] >= 2 - 1e-7
            assert item["window_end"] < 3 or item["window_start"] >= 4
    assert not np.isfinite(obs[t < 3]).any()


def test_bias_uncertainty_is_not_averaged_away_and_jacobian_matches_physics():
    from dsp_project.tilt_aiding import gravity_uncertainty

    t = np.linspace(0, 2, 201)
    a = np.tile([0, 0, 9.80665], (len(t), 1))
    g = np.zeros_like(a)
    transport = np.tile(np.eye(3), (len(t), 1, 1))
    cfg = dict(
        gyro_bias_std_rad_s=0.01,
        accel_bias_std_m_s2=0.2,
        gyro_density=0.002,
        accel_density=0.009,
        bias_fd_step_rad_s=1e-5,
    )
    c, details = gravity_uncertainty(
        t, a, g, np.zeros((2, 3)), np.eye(4), np.zeros(3), transport, np.eye(3) * 0.01, cfg
    )
    j = np.array(details["gyro_bias_jacobian"])
    # A constant bias rotates transported gravity by bias*T/2 to first order.
    assert_allclose(abs(j), [[0, 9.80665, 0], [9.80665, 0, 0], [0, 0, 0]], atol=1e-8)
    assert_allclose(details["accel_bias_jacobian"], -np.eye(3), atol=1e-12)
    assert np.linalg.eigvalsh(c).min() >= 0.2**2
    assert_allclose(
        np.diag(details["bias_covariance_m2_s4"]),
        [0.2**2 + (9.80665 * 0.01) ** 2] * 2 + [0.2**2],
        atol=1e-9,
    )


def test_uncertainty_gating_is_causal_and_masks_full_windows():
    cfg = tomllib.loads(Path("configs/tilt_aiding.toml").read_text())
    cfg["max_tilt_std_deg"] = 5
    cfg["uncertainty"] = dict(
        gyro_bias_std_rad_s=0.01,
        accel_bias_std_m_s2=0.2,
        gyro_density=0.002,
        accel_density=0.009,
        bias_fd_step_rad_s=1e-5,
    )
    t = np.arange(0, 8.01, 0.01)
    rt = t[::5]
    a = np.tile([0, 0, 9.80665], (len(t), 1))
    v = np.zeros((len(rt), 3))
    c = np.tile(np.eye(3) * 0.01, (len(rt), 1, 1))
    keep = ~((rt >= 3) & (rt < 4))
    obs, events = gravity_observations(
        t, a, np.zeros_like(a), np.zeros(3), np.zeros(3), rt[keep], v[keep], c[keep], np.eye(4), cfg
    )
    for e in events:
        if e["accepted"]:
            assert e["window_end"] < 3 or e["window_start"] >= 4
            assert e["tilt_std_deg"] > e["legacy_tilt_std_deg"]
            assert 0 < e["gain_scale"] < 1
    short = rt[keep] <= 6
    cropped, _ = gravity_observations(
        t[:601],
        a[:601],
        np.zeros_like(a[:601]),
        np.zeros(3),
        np.zeros(3),
        rt[keep][short],
        v[keep][short],
        c[keep][short],
        np.eye(4),
        cfg,
    )
    assert_allclose(obs[:601], cropped, equal_nan=True)
