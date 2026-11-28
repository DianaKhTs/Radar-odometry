"""Causal window-integrated, acceleration-compensated gravity observations."""

import numpy as np
from scipy.spatial.transform import Slerp

from dsp_project.gyro_calibration import integrate_gyro


def gravity_observations(
    t: np.ndarray,
    accel: np.ndarray,
    gyro: np.ndarray,
    bg: np.ndarray,
    ba: np.ndarray,
    rt: np.ndarray,
    velocity: np.ndarray,
    covariance: np.ndarray,
    ir: np.ndarray,
    config: dict,
    *,
    compensate: bool = True,
    minimum_window_start: float | None = None,
) -> tuple[np.ndarray, list[dict]]:
    """Return sparse (N,3) tilt inputs and evidence; no reference is accepted.

    Transport to the current IMU axes with gyro increments. Integrating
    f_I-ba = dv_I/dt + omega cross v_I + g_up_I gives
    g_end = mean(D_end,s (f_s-ba)) - (v_end-D_end,start v_start)/duration.
    Thus turns/centripetal acceleration are included without differentiating radar
    scans. Endpoint covariance is not divided by scan count. Remaining IMU bias,
    gyro transport and temporal correlation make this an approximate observation.
    """
    if (
        len(t) < 2
        or accel.shape != (len(t), 3)
        or gyro.shape != accel.shape
        or velocity.shape != (len(rt), 3)
        or covariance.shape != (len(rt), 3, 3)
        or not np.isfinite(
            np.r_[t, rt, accel.ravel(), gyro.ravel(), velocity.ravel(), covariance.ravel()]
        ).all()
        or np.any(np.diff(t) <= 0)
        or np.any(np.diff(rt) <= 0)
        or config["update_interval_s"] < config["window_s"]
    ):
        raise ValueError("Invalid gravity-observation stream/configuration")
    uncertainty = config.get("uncertainty")
    if uncertainty is not None:
        required = [
            "gyro_bias_std_rad_s",
            "accel_bias_std_m_s2",
            "gyro_density",
            "accel_density",
            "bias_fd_step_rad_s",
        ]
        if any(not np.isfinite(uncertainty[x]) or uncertainty[x] <= 0 for x in required):
            raise ValueError("Positive finite gravity uncertainty parameters required")
    observations = np.full_like(accel, np.nan)
    if not np.allclose(covariance, covariance.transpose(0, 2, 1)) or np.any(
        np.linalg.eigvalsh(covariance) <= 0
    ):
        raise ValueError("Positive definite symmetric velocity covariances required")
    q = integrate_gyro(t, gyro, bg)
    interp = Slerp(t - t[0], q)
    last = -np.inf
    evidence = []
    rir, ell = ir[:3, :3], ir[:3, 3]
    for j, end in enumerate(rt):
        k = int(np.searchsorted(t, end))
        if k >= len(t) or end < t[0] or end - last < config["update_interval_s"]:
            continue
        first = int(np.searchsorted(rt, end - config["window_s"], side="right")) - 1
        if first < 0:
            continue
        start = rt[first]
        minimum = t[0] if minimum_window_start is None else minimum_window_start
        if first >= j or start < minimum or end - start < config["window_s"] - 1e-7:
            continue
        last = float(end)
        record = {
            "time": float(t[k]),
            "accepted": False,
            "window_start": float(start),
            "window_end": float(end),
            "radar_samples": j - first + 1,
        }
        if np.max(np.diff(rt[first : j + 1])) > config["max_radar_gap_s"] or np.any(
            np.diff(t[max(0, np.searchsorted(t, start) - 1) : k + 1]) > config["max_imu_gap_s"]
        ):
            evidence.append({**record, "reason": "gap"})
            continue
        query = np.r_[start, t[(t > start) & (t < end)], end]
        rotations = interp(query - t[0])
        end_from_samples = rotations[-1].inv() * rotations
        f = np.column_stack([np.interp(query, t, c) for c in accel.T]) - ba
        transported = end_from_samples.apply(f)
        mean = np.trapezoid(transported, query, axis=0) / (end - start)
        w = np.column_stack([np.interp([start, end], t, c) for c in gyro.T]) - bg
        v = velocity[[first, j]] @ rir.T - np.cross(w, ell)
        delta = v[-1] - end_from_samples[0].apply(v[0])
        gravity = mean - delta / (end - start) if compensate else mean
        transport = end_from_samples[0].as_matrix()
        c = (
            rir @ covariance[j] @ rir.T + transport @ rir @ covariance[first] @ rir.T @ transport.T
        ) / (end - start) ** 2
        c += np.eye(3) * config["force_floor_m_s2"] ** 2
        legacy_c = c.copy()
        if uncertainty is not None:
            query_gyro = np.column_stack([np.interp(query, t, channel) for channel in gyro.T])
            extra, details = gravity_uncertainty(
                query,
                f,
                query_gyro,
                velocity[[first, j]],
                ir,
                bg,
                end_from_samples.as_matrix(),
                c - np.eye(3) * config["force_floor_m_s2"] ** 2,
                uncertainty,
            )
            c += extra
            record.update(details)
        norm = np.linalg.norm(gravity)
        direction = gravity / max(norm, 1e-12)
        projection = np.eye(3) - np.outer(direction, direction)
        sd = np.rad2deg(
            np.sqrt(max(0, np.linalg.eigvalsh(projection @ c @ projection).max())) / 9.80665
        )
        old_sd = np.rad2deg(
            np.sqrt(max(0, np.linalg.eigvalsh(projection @ legacy_c @ projection).max())) / 9.80665
        )
        record.update(
            gravity_vector_end_imu_m_s2=gravity.tolist(),
            covariance_end_imu_m2_s4=c.tolist(),
            legacy_tilt_std_deg=float(old_sd),
            gain_scale=float(min(1.0, old_sd**2 / max(sd**2, 1e-16))),
        )
        passed = (
            abs(norm - 9.80665) <= config["gravity_tolerance_m_s2"]
            and sd <= config["max_tilt_std_deg"]
        )
        record.update(accepted=bool(passed), gravity_norm_m_s2=float(norm), tilt_std_deg=float(sd))
        if passed:
            # Observation is expressed at the first IMU arrival after the radar.
            gravity = (q[k].inv() * rotations[-1]).apply(gravity)
            observations[k] = gravity + ba
        evidence.append(record)
    return observations, evidence


def window_gravity(
    time: np.ndarray,
    force: np.ndarray,
    gyro: np.ndarray,
    endpoint_velocity_radar: np.ndarray,
    ir: np.ndarray,
    gyro_bias: np.ndarray,
) -> np.ndarray:
    """Integrated gravity in final IMU axes; force is already accel-bias corrected.

    Local integration makes constant gyro-bias finite differences independent of
    the arbitrary preceding gyro gauge. Endpoints include rotational lever speed.
    """
    q = integrate_gyro(time, gyro, gyro_bias)
    transport = q[-1].inv() * q
    v = endpoint_velocity_radar @ ir[:3, :3].T
    v -= np.cross(gyro[[0, -1]] - gyro_bias, ir[:3, 3])
    return np.trapezoid(transport.apply(force), time, axis=0) / (time[-1] - time[0]) - (
        v[-1] - transport[0].apply(v[0])
    ) / (time[-1] - time[0])


def gravity_uncertainty(
    time: np.ndarray,
    force: np.ndarray,
    gyro: np.ndarray,
    endpoint_velocity_radar: np.ndarray,
    ir: np.ndarray,
    bg: np.ndarray,
    transport: np.ndarray,
    endpoint_covariance: np.ndarray,
    config: dict,
) -> tuple[np.ndarray, dict]:
    """First-order bias propagation plus engineering white-noise/correlation bounds.

    The endpoint contribution is doubled: Var(X-Y) <= 2(Var(X)+Var(Y))
    in PSD order for arbitrary endpoint correlation with correct marginals.
    Constant accel/gyro bias priors are *not* divided by sample count. The gyro
    white term uses an isotropic transport bound; endpoint rate noise uses actual
    median period. Calibration error and contamination are not calibrated here.
    """
    duration = time[-1] - time[0]
    eps = config["bias_fd_step_rad_s"]
    jg = np.column_stack(
        [
            (
                window_gravity(time, force, gyro, endpoint_velocity_radar, ir, bg + axis * eps)
                - window_gravity(time, force, gyro, endpoint_velocity_radar, ir, bg - axis * eps)
            )
            / (2 * eps)
            for axis in np.eye(3)
        ]
    )
    ja = -np.trapezoid(transport, time, axis=0) / duration
    bias_cov = (jg @ jg.T) * config["gyro_bias_std_rad_s"] ** 2
    bias_cov += (ja @ ja.T) * config["accel_bias_std_m_s2"] ** 2
    white_a = config["accel_density"] ** 2 / duration
    v0 = ir[:3, :3] @ endpoint_velocity_radar[0]
    force_bound = np.max(np.linalg.norm(force, axis=1)) + np.linalg.norm(v0) / duration
    white_g = config["gyro_density"] ** 2 * duration * force_bound**2
    # Rate-to-lever endpoint uncertainty; independent-sample approximation plus
    # factor two for unknown endpoint correlation. It is not a calibrated jitter model.
    ell = ir[:3, 3]
    lever_shape = np.eye(3) * np.dot(ell, ell) - np.outer(ell, ell)
    rate_var = config["gyro_density"] ** 2 / np.median(np.diff(time))
    lever_cov = (
        2 * rate_var * (lever_shape + transport[0] @ lever_shape @ transport[0].T) / duration**2
    )
    extra = endpoint_covariance + bias_cov + np.eye(3) * (white_a + white_g) + lever_cov
    return extra, {
        "gyro_bias_jacobian": jg.tolist(),
        "accel_bias_jacobian": ja.tolist(),
        "bias_covariance_m2_s4": bias_cov.tolist(),
        "extra_covariance_m2_s4": extra.tolist(),
        "model": (
            "first-order bias + engineering white/correlation allowance; "
            "uncalibrated contamination/extrinsics"
        ),
    }
