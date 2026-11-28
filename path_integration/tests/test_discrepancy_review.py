"""Exact kinematic decomposition and Unix-epoch gauge invariance."""

import runpy

import numpy as np

api = runpy.run_path("scripts/diagnose_msc_discrepancies.py")


def test_along_cross_decomposition_closes_at_endpoint_and_is_epoch_invariant():
    time = np.array([0.0, 1.0, 2.0, 3.0])
    reference = np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [4.0, 4.0, 0.0], [4.0, 8.0, 0.0]])
    velocity = np.tile([5.0, 1.0, 0.0], (4, 1))
    a = api["kinematic_decomposition"](time, velocity, 0.0, 3.0, time, reference, 0.0)
    b = api["kinematic_decomposition"](
        time + 1.7e9, velocity, 1.7e9, 1.7e9 + 3, time + 1.7e9, reference, 0.0
    )
    np.testing.assert_allclose(a["sum_xy_error_m"], [11.0, -5.0], atol=1e-12)
    np.testing.assert_allclose(
        a["endpoint_xy_error_contributions_m"]["along_track"], [1.0, -6.0], atol=1e-12
    )
    np.testing.assert_allclose(
        a["endpoint_xy_error_contributions_m"]["cross_track"], [10.0, 1.0], atol=1e-12
    )
    assert a == b


def test_stopped_tilt_check_exposes_orientation_or_accelerometer_bias(monkeypatch):
    from scipy.spatial.transform import Rotation

    worker = api["vertical_components"]
    time = np.linspace(0, 10, 2001)
    velocity = np.zeros((len(time), 3))
    gyro = np.zeros_like(velocity)
    for tilt, bias, expected in [
        (5.0, 0.0, 5.0),
        (0.0, 0.5, np.rad2deg(np.arctan(0.5 / 9.80665))),
        (0.0, 0.0, 0.0),
    ]:
        force = np.tile([bias, 0.0, 9.80665], (len(time), 1))
        monkeypatch.setitem(
            worker.__globals__, "load_raw_imu", lambda path, f=force: (time, f, gyro)
        )
        quaternion = np.tile(Rotation.from_euler("y", tilt, degrees=True).as_quat(), (len(time), 1))
        from pathlib import Path

        components, checks = worker(
            Path("."), time, velocity, time, quaternion, np.eye(4), 0.0, 10.0
        )
        assert len(checks) == 4
        np.testing.assert_allclose(
            [c["tilt_disagreement_deg"] for c in checks], expected, atol=1e-10
        )
        np.testing.assert_allclose(list(components.values()), 0, atol=1e-12)
