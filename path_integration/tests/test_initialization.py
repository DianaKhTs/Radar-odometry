import json
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

from dsp_project.initialization import prefix_initialization
from dsp_project.mscrad4r import moving_initialization


def inputs():
    t = np.arange(0, 45.005, 0.005)
    rt = np.arange(0, 45, 1 / 15)
    a = np.tile([0.1, 0.2, np.sqrt(9.80665**2 - 0.05)], (len(t), 1))
    g = np.zeros_like(a)
    rv = np.tile([4, 0, 0], (len(rt), 1))
    cov = np.tile(np.eye(3) * 0.0025, (len(rt), 1, 1))
    cfg = json.loads(Path("configs/msc_radar_imu_candidate.json").read_text())["base"]
    return t, a, g, rt, rv, cov, np.eye(4), cfg


def test_original_control_is_unchanged_and_startup_is_explicit():
    args = inputs()
    k, r, ev = prefix_initialization(*args, duration=5, mode="control")
    oldk, oldr, *_ = moving_initialization(*args)
    assert k == oldk
    assert_allclose(r.as_matrix(), oldr.as_matrix(), atol=0, rtol=0)
    assert ev["actual_startup_s"] >= 5


def test_long_bootstrap_is_causal_and_uses_the_same_available_prefix():
    args = list(inputs())
    k, r, _ = prefix_initialization(*args, duration=20, mode="full_prefix")
    args[1][k + 1 :] = 10000
    args[2][k + 1 :] = 10000
    args[4][args[3] > args[0][k]] = 10000
    kk, rr, _ = prefix_initialization(*args, duration=20, mode="full_prefix")
    assert kk == k
    assert_allclose(rr.as_matrix(), r.as_matrix(), atol=0, rtol=0)


def test_unexcited_tilt_bias_fit_is_rejected_not_reported_as_calibration():
    with pytest.raises(ValueError, match="Unusable conditional tilt fit"):
        prefix_initialization(*inputs(), duration=10, mode="nuisance")


def test_startup_cannot_be_manufactured_without_recording_support():
    with pytest.raises(ValueError, match="Insufficient startup"):
        prefix_initialization(*inputs(), duration=50, mode="full_prefix")
