"""Causal radar/IMU stationarity evidence, with explicit uncertainty limits."""

import numpy as np
from scipy.spatial.transform import Rotation

from dsp_project.eskf import skew


def stationary_prior(
    gravity_imu: np.ndarray, accel_mean_cov: np.ndarray, gyro_mean_cov: np.ndarray, config: dict
) -> np.ndarray:
    """Right-error prior retaining stationary tilt/accelerometer-bias ambiguity.

    With k=R.T g, stationary linearization is [k]x dtheta+dba=-n_a.
    A transverse latent bias b gives dtheta=[k]x(b+n_a)/g² and
    dba=P_perp b-P_parallel n_a. Yaw about k remains a prior, not observed.
    Mean-noise and latent bias are assumed independent; gyro cross terms are
    unmodeled. This conditional prior is not a calibrated full sensor model.
    """
    norm = np.linalg.norm(gravity_imu)
    direction = gravity_imu / norm
    parallel = np.outer(direction, direction)
    perpendicular = np.eye(3) - parallel
    lift = skew(gravity_imu) / norm**2
    transform = np.zeros((6, 6))
    transform[:3, :3] = lift
    transform[:3, 3:] = lift
    transform[3:, :3] = perpendicular
    transform[3:, 3:] = -parallel
    latent = np.zeros((6, 6))
    latent[:3, :3] = np.eye(3) * config["accel_bias_prior_std_m_s2"] ** 2
    latent[3:, 3:] = accel_mean_cov
    joint = transform @ latent @ transform.T
    joint[:3, :3] += parallel * np.deg2rad(config["initial_yaw_std_deg"]) ** 2
    prior = np.zeros((15, 15))
    prior[:3, :3] = np.eye(3) * 1e-8
    prior[3:6, 3:6] = np.eye(3) * 0.05**2
    indices = np.r_[6:9, 12:15]
    prior[np.ix_(indices, indices)] = joint
    prior[9:12, 9:12] = gyro_mean_cov
    return (prior + prior.T) / 2


def assess_window(
    t: float,
    imu_time: np.ndarray,
    accel: np.ndarray | None,
    gyro: np.ndarray,
    radar_time: np.ndarray,
    velocity: np.ndarray,
    covariance: np.ndarray,
    config: dict,
    gyro_bias: np.ndarray | None = None,
    window: float | None = None,
) -> dict:
    """Use only samples at/before t; never divide radar covariance by frame count.

    Failure to reject zero velocity is insufficient: independent mean-motion,
    uncertainty and angular-motion guards are also required. Passing None omits
    the accelerometer checks for a radar–gyro-only stop decision. Very slow
    motion below sensor resolution remains ambiguous; this is automotive evidence,
    not a universal proof of standstill.
    """
    width = config["window_s"] if window is None else window
    im = (imu_time > t - width) & (imu_time <= t)
    rm = (radar_time > t - width) & (radar_time <= t)
    if (
        im.sum() < 20
        or rm.sum() < 10
        or radar_time[rm][-1] - radar_time[rm][0] < 0.8 * width
        or t - radar_time[rm][-1] > config["max_radar_age_s"]
    ):
        return {"candidate": False, "reason": "insufficient_or_stale_data"}
    g = gyro[im]
    v = velocity[rm]
    c = covariance[rm]
    if not np.isfinite(np.r_[g.ravel(), v.ravel(), c.ravel()]).all():
        return {"candidate": False, "reason": "nonfinite_data"}
    if accel is not None and not np.isfinite(accel[im]).all():
        return {"candidate": False, "reason": "nonfinite_data"}
    if any(np.linalg.eigvalsh(x).min() <= 0 for x in c):
        return {"candidate": False, "reason": "invalid_covariance"}
    center = np.median(v, axis=0)
    mean_cov = c.mean(axis=0)
    mahal = np.einsum("ni,ni->n", v, np.linalg.solve(c, v[:, :, None])[:, :, 0])
    horizontal_bound = np.linalg.norm(center[:2]) + 1.96 * np.sqrt(
        np.linalg.eigvalsh(mean_cov[:2, :2]).max()
    )
    gmean = g.mean(axis=0)
    metrics = {
        "radar_mahal_p95": float(np.percentile(mahal, 95)),
        "radar_center": center.tolist(),
        "horizontal_upper_bound_m_s": float(horizontal_bound),
        "vertical_std_m_s": float(np.sqrt(mean_cov[2, 2])),
        "gyro_std_norm_rad_s": float(np.linalg.norm(g.std(axis=0))),
        "gyro_mean": gmean.tolist(),
        "gyro_covariance": (
            np.cov(g.T) / max(1, width / config["gyro_correlation_s"])
            + np.eye(3) * config["gyro_mean_std_floor_rad_s"] ** 2
        ).tolist(),
    }
    accel_passed = True
    if accel is not None:
        a = accel[im]
        # Block means remove high-frequency engine vibration, not gravity.
        bins = np.floor((imu_time[im] - (t - width)) / 0.2).astype(int)
        blocks = np.array(
            [a[bins == b].mean(axis=0) for b in np.unique(bins) if (bins == b).sum() >= 5]
        )
        if len(blocks) < 3:
            return {"candidate": False, "reason": "insufficient_imu_blocks"}
        block_std = float(np.linalg.norm(blocks.std(axis=0)))
        mean_accel = a.mean(axis=0)
        magnitude = float(np.linalg.norm(mean_accel))
        accel_passed = block_std <= config["accel_block_std_limit_m_s2"] and 9 <= magnitude <= 11
        accel_covariance = (
            np.cov(blocks.T) / max(1, width / config["gyro_correlation_s"])
            + np.eye(3) * config["accel_mean_std_floor_m_s2"] ** 2
        )
        metrics.update(
            accel_block_std_norm_m_s2=block_std,
            accel_magnitude_m_s2=magnitude,
            accel_mean=mean_accel.tolist(),
            accel_mean_covariance=accel_covariance.tolist(),
        )
    angular = np.linalg.norm(gmean - (gyro_bias if gyro_bias is not None else 0))
    angular_limit = config["mean_rate_limit_rad_s"] if gyro_bias is not None else 0.1
    passed = (
        metrics["radar_mahal_p95"] <= config["radar_chi2_gate"]
        and np.linalg.norm(center[:2]) <= config["max_mean_horizontal_speed_m_s"]
        and horizontal_bound <= config["horizontal_upper_bound_m_s"]
        and metrics["vertical_std_m_s"] <= config["max_vertical_std_m_s"]
        and metrics["gyro_std_norm_rad_s"] <= config["gyro_std_limit_rad_s"]
        and angular <= angular_limit
        and accel_passed
    )
    return {
        "candidate": bool(passed),
        "reason": "passed" if passed else "motion_or_uncertainty_guard",
        **metrics,
    }


def initialize_stationary(
    imu_time: np.ndarray,
    accel: np.ndarray,
    gyro: np.ndarray,
    radar_time: np.ndarray,
    velocity: np.ndarray,
    covariance: np.ndarray,
    config: dict,
) -> tuple[Rotation, np.ndarray, np.ndarray, dict]:
    """At 10 s, certify the latest 5 s; initialize tilt and bias from those raw samples.

    The earlier fixed-gate initializer remains available for regression. This
    revised initializer uses no reference and never fills missing motion data.
    """
    end = imu_time[0] + config["initialization_end_s"]
    width = config["initialization_window_s"]
    evidence = assess_window(
        end, imu_time, accel, gyro, radar_time, velocity, covariance, config, window=width
    )
    if not evidence["candidate"]:
        raise ValueError("Covariance-aware stationary initialization rejected: " + str(evidence))
    use = (imu_time > end - width) & (imu_time <= end)
    mean = accel[use].mean(axis=0)
    r = Rotation.align_vectors([[0.0, 0, 1.0]], [mean / np.linalg.norm(mean)])[0]
    bg = gyro[use].mean(axis=0)
    ba = mean - r.inv().apply([0, 0, 9.80665])
    prior = stationary_prior(
        r.inv().apply([0, 0, 9.80665]),
        np.array(evidence["accel_mean_covariance"]),
        np.array(evidence["gyro_covariance"]),
        config,
    )
    return (
        r,
        bg,
        ba,
        {
            "end_unix_s": float(end),
            "window_s": width,
            "evidence": evidence,
            "gyro_bias_rad_s": bg.tolist(),
            "accel_correction_m_s2": ba.tolist(),
            "state_covariance": prior.tolist(),
        },
    )


def detect_stops(
    imu_time: np.ndarray,
    accel: np.ndarray,
    gyro: np.ndarray,
    radar_time: np.ndarray,
    velocity: np.ndarray,
    covariance: np.ndarray,
    gyro_bias: np.ndarray,
    config: dict,
) -> tuple[np.ndarray, list[dict]]:
    """Delayed entry, immediate release; a decision expires without fresh radar."""
    flags = np.zeros(len(radar_time), bool)
    records = []
    candidate_since = None
    previous = None
    for i, t in enumerate(radar_time):
        if t < imu_time[0] + config["initialization_end_s"] + config["window_s"]:
            records.append(
                {
                    "time": float(t),
                    "stationary": False,
                    "candidate": False,
                    "reason": "initialization_or_overlapping_window",
                }
            )
            previous = t
            continue
        result = assess_window(
            float(t), imu_time, accel, gyro, radar_time, velocity, covariance, config, gyro_bias
        )
        if previous is not None and t - previous > config["max_radar_age_s"]:
            candidate_since = None
        if result["candidate"]:
            if candidate_since is None:
                candidate_since = float(t)
            flags[i] = t - candidate_since >= config["entry_duration_s"]
        else:
            candidate_since = None
        records.append({"time": float(t), "stationary": bool(flags[i]), **result})
        previous = t
    return flags, records


def initialize_first_stationary(
    imu_time: np.ndarray,
    accel: np.ndarray,
    gyro: np.ndarray,
    radar_time: np.ndarray,
    velocity: np.ndarray,
    covariance: np.ndarray,
    config: dict,
) -> tuple[Rotation, np.ndarray, np.ndarray, dict, dict]:
    """Revised policy: initialize at the first certified full window, using no reference.

    This changes initialization time/interval, not any evidence threshold. It must
    not be presented as passing a previously frozen fixed-time protocol.
    """
    width = config["initialization_window_s"]
    candidates = radar_time[(radar_time >= imu_time[0] + width) & (radar_time <= imu_time[-1])]
    for attempts, end in enumerate(candidates, start=1):
        evidence = assess_window(
            float(end),
            imu_time,
            accel,
            gyro,
            radar_time,
            velocity,
            covariance,
            config,
            window=width,
        )
        if evidence["candidate"]:
            actual = dict(config, initialization_end_s=float(end - imu_time[0]))
            rotation, bg, ba, info = initialize_stationary(
                imu_time, accel, gyro, radar_time, velocity, covariance, actual
            )
            info["policy"] = "First certified window; revised after fixed-time held-out failure"
            info["search_attempts"] = attempts
            info["requested_fixed_end_s"] = config["initialization_end_s"]
            return rotation, bg, ba, info, actual
    raise ValueError("No certified stationary initialization window in recording")


def baseline_stop_inputs(
    time: np.ndarray,
    radar_time: np.ndarray,
    flags: np.ndarray,
    evidence: list[dict],
    initial_bias: np.ndarray,
    initial_covariance: np.ndarray,
    bias_rw: float,
    config: dict,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Causal 3D gyro-bias filter and sparse gravity observations at confirmed stops.

    Mean gyro observes bias only under the detector's zero-rate assumption.
    Covariance is propagated as P+=sigma_rw² dt; updates use a NIS gate and
    Joseph form. No attitude/velocity residual can change the bias. Measurements
    take effect at the first IMU time at/after arrival, as in the radar baseline.
    """
    if (
        time.ndim != 1
        or len(time) < 2
        or not np.isfinite(time).all()
        or np.any(np.diff(time) <= 0)
        or np.any(np.diff(radar_time) <= 0)
        or flags.shape != radar_time.shape
        or len(evidence) != len(flags)
        or not np.isfinite(bias_rw)
        or bias_rw < 0
        or config["update_interval_s"] < config["window_s"]
    ):
        raise ValueError("Invalid stop-update stream or overlapping update windows")
    bias = np.asarray(initial_bias, float).copy()
    covariance = np.asarray(initial_covariance, float).copy()
    if (
        bias.shape != (3,)
        or covariance.shape != (3, 3)
        or not np.isfinite(bias).all()
        or not np.isfinite(covariance).all()
        or not np.allclose(covariance, covariance.T)
        or np.linalg.eigvalsh(covariance).min() <= 0
    ):
        raise ValueError("Invalid initial gyro-bias prior")
    history = np.tile(bias, (len(time), 1))
    tilt = np.full_like(history, np.nan)
    updates = []
    last = -np.inf
    previous = float(time[0])
    for j in np.flatnonzero(flags):
        stamp = float(radar_time[j])
        k = int(np.searchsorted(time, stamp))
        if stamp < time[0] or k >= len(time) or stamp - last < config["update_interval_s"]:
            continue
        last = stamp
        covariance += np.eye(3) * bias_rw**2 * (stamp - previous)
        previous = stamp
        measurement = np.asarray(evidence[j]["gyro_mean"])
        noise = np.asarray(evidence[j]["gyro_covariance"])
        if (
            measurement.shape != (3,)
            or noise.shape != (3, 3)
            or not np.isfinite(measurement).all()
            or not np.isfinite(noise).all()
            or not np.allclose(noise, noise.T)
            or np.linalg.eigvalsh(noise).min() <= 0
        ):
            raise ValueError("Invalid stop gyro measurement/covariance")
        residual = measurement - bias
        innovation = covariance + noise
        nis = float(residual @ np.linalg.solve(innovation, residual))
        accepted = nis <= config["radar_chi2_gate"]
        if accepted:
            gain = np.linalg.solve(innovation, covariance).T
            bias += gain @ residual
            ikh = np.eye(3) - gain
            covariance = ikh @ covariance @ ikh.T + gain @ noise @ gain.T
            covariance = (covariance + covariance.T) / 2
        history[k:] = bias
        tilt[k] = evidence[j]["accel_mean"]
        updates.append(
            {
                "time": stamp,
                "applied_time": float(time[k]),
                "nis": nis,
                "accepted": bool(accepted),
                "bias": bias.tolist(),
                "covariance": covariance.tolist(),
            }
        )
    return history, tilt, updates
