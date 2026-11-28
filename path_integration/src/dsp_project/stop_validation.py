"""First-stop bias/tilt experiments built on the existing stationarity guards."""

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from dsp_project.gyro_calibration import integrate_gyro
from dsp_project.stationarity import assess_window


def stop_windows(
    time: NDArray,
    accel: NDArray | None,
    gyro: NDArray,
    radar_time: NDArray,
    body_velocity: NDArray,
    start: float,
    config: dict,
) -> list[dict]:
    """Causal decisions; engineering radar covariance is explicit, not fitted noise."""
    ends = np.arange(start + config["window_s"], time[-1] + 1e-6, config["step_s"])
    covariance = np.tile(np.eye(3) * config["radar_std_m_s"] ** 2, (len(radar_time), 1, 1))
    windows = []
    for end in ends:
        begin = end - config["window_s"]
        supported = True
        for clock, maximum_gap in [
            (time, config["maximum_imu_gap_s"]),
            (radar_time, config["max_radar_age_s"]),
        ]:
            # Only past timestamps may certify coverage. Include the last
            # sample before the left edge, and explicitly bound final age.
            left = max(0, int(np.searchsorted(clock, begin, side="right")) - 1)
            right = int(np.searchsorted(clock, end, side="right"))
            past = clock[left:right]
            supported = supported and bool(
                len(past) >= 2
                and past[0] <= begin
                and np.diff(np.r_[past, end]).max() <= maximum_gap
            )
        if not supported:
            windows.append(
                {
                    "start": float(begin),
                    "end": float(end),
                    "candidate": False,
                    "reason": "measurement_gap",
                }
            )
            continue
        evidence = assess_window(
            float(end),
            time,
            accel,
            gyro,
            radar_time,
            body_velocity,
            covariance,
            config,
            gyro_bias=np.zeros(3),
        )
        mask = (radar_time > begin) & (radar_time <= end)
        speed = float(np.percentile(np.linalg.norm(body_velocity[mask], axis=1), 95))
        evidence["candidate"] = bool(
            evidence["candidate"] and speed <= config["radar_speed_p95_limit_m_s"]
        )
        windows.append(
            dict(evidence, start=float(begin), end=float(end), radar_speed_p95_m_s=speed)
        )
    return windows


def first_stop_estimate(
    time: NDArray, accel: NDArray | None, gyro: NDArray, windows: list[dict], config: dict
) -> dict | None:
    """Estimate the first confirmed stop; without acceleration, return only the gyro mean."""
    detection = config["detection"]
    run = []
    for window in windows:
        if not window["candidate"]:
            run = []
            continue
        if run and window["start"] - run[-1]["end"] > 1e-5:
            run = []
        run.append(window)
        if window["end"] - run[0]["start"] + 1e-6 < detection["confirmation_s"]:
            continue
        begin = window["end"] - detection["confirmation_s"]
        end = window["end"]
        mask = (time > begin) & (time <= end)
        mean = gyro[mask].mean(axis=0)
        summary = {
            "start": float(begin),
            "end": float(end),
            "samples": int(mask.sum()),
            "full_bias_rad_s": mean.tolist(),
        }
        if accel is None:
            return summary
        force = accel[mask].mean(axis=0)
        direction = force / np.linalg.norm(force)
        projector = np.eye(3) - np.outer(direction, direction)
        blocks = []
        ablocks = []
        for left in np.arange(begin, end, detection["window_s"]):
            inside = (time > left) & (time <= left + detection["window_s"])
            blocks.append(gyro[inside].mean(axis=0))
            ablocks.append(accel[inside].mean(axis=0))
        cov = (
            np.cov(np.asarray(blocks).T) / len(blocks)
            + np.eye(3) * detection["gyro_mean_std_floor_rad_s"] ** 2
        )
        acov = (
            np.cov(np.asarray(ablocks).T) / len(ablocks)
            + np.eye(3) * detection["accel_mean_std_floor_m_s2"] ** 2
        )
        observation_variance = (
            np.trace(projector @ acov @ projector) / 2
            + config["transverse_accel_bias_std_m_s2"] ** 2
        ) / np.linalg.norm(force) ** 2
        prior_variance = np.deg2rad(config["initial_tilt_prior_std_deg"]) ** 2
        gain = prior_variance / (prior_variance + observation_variance)
        radial = (np.linalg.norm(force) - config["gravity_m_s2"]) * direction
        return {
            **summary,
            "perp_bias_rad_s": (projector @ mean).tolist(),
            "force_mean_m_s2": force.tolist(),
            "gyro_mean_covariance": cov.tolist(),
            "perp_bias_covariance": (projector @ cov @ projector).tolist(),
            "accel_mean_covariance": acov.tolist(),
            "tilt_gain": float(gain),
            "tilt_observation_std_deg": float(np.rad2deg(np.sqrt(observation_variance))),
            "effective_radial_accel_offset_m_s2": radial.tolist(),
            "uncertainty_role": "Block means and engineering floors; uncalibrated posterior",
        }
    return None


def correct_after_stop(
    time: NDArray,
    gyro: NDArray,
    baseline: Rotation,
    estimate: dict | None,
    method: str,
    config: dict,
) -> tuple[Rotation, NDArray, dict]:
    """Causal attitude change at activation only; reuse full SO(3) midpoint propagation."""
    history = np.zeros_like(gyro, float)
    if method == "control" or estimate is None:
        return baseline, history, {"applied": False}
    if method not in config["methods"]:
        raise ValueError("Unknown stop correction method")
    index = int(np.searchsorted(time, estimate["end"]))
    if index >= len(time):
        raise ValueError("No support after stop confirmation")
    bias = np.array(
        estimate["full_bias_rad_s"] if method.startswith("full") else estimate["perp_bias_rad_s"]
    )
    history[index:] = bias
    initial = baseline[index]
    gain = 0.0
    angle = 0.0
    if "tilt" in method:
        direction = initial.apply(np.array(estimate["force_mean_m_s2"]))
        direction /= np.linalg.norm(direction)
        up = np.array([0.0, 0.0, 1.0])
        axis = np.cross(direction, up)
        norm = np.linalg.norm(axis)
        angle = float(np.arctan2(norm, direction @ up))
        if np.rad2deg(angle) > config["maximum_tilt_correction_deg"]:
            raise ValueError("Tilt correction exceeds guard")
        gain = 1.0 if "fullgain" in method else estimate["tilt_gain"]
        if norm > 1e-15:
            initial = Rotation.from_rotvec(axis / norm * angle * gain) * initial
    corrected = initial * integrate_gyro(time[index:], gyro[index:], bias)
    return (
        Rotation.concatenate([baseline[:index], corrected]),
        history,
        {
            "applied": True,
            "activation_index": index,
            "activation_time": float(time[index]),
            "bias_rad_s": bias.tolist(),
            "tilt_gain": gain,
            "tilt_innovation_deg": float(np.rad2deg(angle)),
            "tilt_correction_deg": float(np.rad2deg(angle) * gain),
        },
    )
