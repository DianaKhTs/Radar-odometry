"""Bounded raw-sensor initial tilt experiments; no reference channel accepted."""

import copy

import numpy as np
from scipy.spatial.transform import Rotation

from dsp_project.gyro_calibration import integrate_gyro
from dsp_project.imu_bias import BiasWindows, fit_bias
from dsp_project.mscrad4r import moving_initialization


def prefix_initialization(
    t,
    accel,
    gyro,
    rt,
    velocity,
    covariance,
    ir,
    config,
    *,
    duration,
    mode,
    window=1.0,
    max_nfev=100,
    max_condition=1e4,
):
    """Return first causal IMU startup index, attitude and conditional diagnostics.

    All fitting inputs are sliced at startup; nuisance accelerometer offset is
    used only for gravity direction. No bias correction is applied in propagation.
    """
    if mode not in {"control", "full_prefix", "nuisance"} or duration < 5 or window <= 0:
        raise ValueError("Invalid bounded initializer")
    j = int(np.searchsorted(rt, rt[0] + duration))
    if j >= len(rt):
        raise ValueError("Insufficient startup radar support")
    k = int(np.searchsorted(t, rt[j]))
    if k >= len(t):
        raise ValueError("Insufficient startup IMU support")
    # Exact causal cutoff includes no radar or inertial measurement after startup.
    radar_use = rt <= t[k]
    tt, aa, gg = t[: k + 1], accel[: k + 1], gyro[: k + 1]
    rr, vv, cc = rt[radar_use], velocity[radar_use], covariance[radar_use]
    evidence = {
        "mode": mode,
        "requested_startup_s": duration,
        "actual_startup_s": float(t[k] - max(t[0], rt[0])),
        "startup_unix_s": float(t[k]),
        "window_s": window,
    }
    if mode in {"control", "full_prefix"}:
        cfg = copy.deepcopy(config)
        cfg["bootstrap_s"] = 5.0 if mode == "control" else duration
        ki, initial, *_, info = moving_initialization(tt, aa, gg, rr, vv, cc, ir, cfg)
        if ki < k:
            initial = initial * integrate_gyro(tt[ki:], gg[ki:], np.zeros(3))[-1]
        evidence["bootstrap"] = info
    else:
        start = max(tt[0], rr[0]) + 0.1
        n = int(np.floor((rr[-1] - start) / window))
        starts = start + np.arange(n) * window
        problem = BiasWindows(tt, aa, gg, rr, vv, ir, starts, starts + window)
        fit = fit_bias(problem, np.ones(n, bool), "zero_bg_free_ba", max_nfev=max_nfev)
        evidence["fit"] = fit
        s = np.array(fit["scaled_singular_values"])
        condition = float(s[0] / s[-1]) if s[-1] > 0 else float("inf")
        evidence["scaled_condition"] = condition
        if not fit["success"] or fit["bound_hit"] or condition > max_condition:
            raise ValueError(f"Unusable conditional tilt fit: {evidence}")
        grav = np.array(fit["gravity_gauge_m_s2"])
        align = Rotation.align_vectors([[0, 0, 1]], [grav / np.linalg.norm(grav)])[0]
        query = np.unique(np.r_[tt[tt >= start], start, starts, starts + window])
        w = np.column_stack([np.interp(query, tt, col) for col in gg.T])
        initial = align * integrate_gyro(query, w, np.zeros(3))[-1]
    evidence["initial_quaternion_xyzw"] = initial.as_quat().tolist()
    return k, initial, evidence
