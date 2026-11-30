"""Conditional measurement-noise propagation for Doppler velocity fits."""

import numpy as np


def bearing_jacobians(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit bearings and their azimuth/elevation derivatives (angles in radians)."""
    norm = np.linalg.norm(xyz, axis=1)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all() or np.any(norm <= 0):
        raise ValueError("Expected finite nonzero XYZ rows")
    u = xyz / norm[:, None]
    az = np.arctan2(u[:, 1], u[:, 0])
    el = np.arctan2(u[:, 2], np.hypot(u[:, 0], u[:, 1]))
    ja = np.column_stack([-np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.zeros(len(u))])
    je = np.column_stack([-np.cos(az) * np.sin(el), -np.sin(az) * np.sin(el), np.cos(el)])
    return u, ja, je


def conditional_covariance(
    xyz: np.ndarray,
    velocity: np.ndarray,
    sigma_d: np.ndarray,
    sigma_az: np.ndarray,
    sigma_el: np.ndarray,
    influence: np.ndarray,
) -> np.ndarray:
    """K diag(sigma_eff²) K.T, K=(U.T W U)^-1 U.T W.

    sigma_eff² = sigma_d² + (v·du/daz sigma_az)² + (v·du/del sigma_el)².
    W contains fixed estimator influence weights, NOT inverse variances.
    Assumes independent detection noise and frozen weights/bearings. Does not
    model shared calibration errors, robust-weight uncertainty, selection or
    temporal correlation. Units m²/s². Calibration floors must be separate.
    """
    u, ja, je = bearing_jacobians(xyz)
    for a in (sigma_d, sigma_az, sigma_el, influence):
        if a.shape != (len(u),) or not np.isfinite(a).all() or np.any(a < 0):
            raise ValueError("Nonnegative finite per-detection uncertainties/weights required")
    if np.asarray(velocity).shape != (3,) or not np.isfinite(velocity).all():
        raise ValueError("Velocity must be finite (3,)")
    gain = _velocity_gain(u, influence)
    variance = sigma_d**2 + (ja @ velocity * sigma_az) ** 2 + (je @ velocity * sigma_el) ** 2
    covariance = (gain * variance) @ gain.T
    return (covariance + covariance.T) / 2


def transport_covariance(
    covariance: np.ndarray,
    imu_from_radar_rotation: np.ndarray,
    lever_arm_imu: np.ndarray,
    gyro_sample_covariance: np.ndarray,
) -> np.ndarray:
    """IMU-origin velocity covariance under independent radar/gyro sample errors.

    v_I = R_IR v_R + [ell_IR]_x omega. Do not add gyro-bias state uncertainty
    here: it belongs in the filter measurement Jacobian/state covariance. Shared
    gyro noise in process and measurement requires separate cross-correlation
    handling; this transport alone does not justify a consistent Kalman update.
    """
    if (
        covariance.shape != (3, 3)
        or gyro_sample_covariance.shape != (3, 3)
        or imu_from_radar_rotation.shape != (3, 3)
        or lever_arm_imu.shape != (3,)
    ):
        raise ValueError("Invalid covariance/rotation/lever-arm shapes")
    for a in (covariance, gyro_sample_covariance):
        if (
            not np.isfinite(a).all()
            or not np.allclose(a, a.T)
            or np.linalg.eigvalsh(a).min() < -1e-12
        ):
            raise ValueError("Symmetric PSD covariance required")
    rotation = imu_from_radar_rotation
    if (
        not np.isfinite(rotation).all()
        or not np.isfinite(lever_arm_imu).all()
        or not np.allclose(rotation.T @ rotation, np.eye(3))
        or not np.isclose(np.linalg.det(rotation), 1)
    ):
        raise ValueError("Proper rotation and finite lever arm required")
    x, y, z = lever_arm_imu
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    out = rotation @ covariance @ rotation.T + cross @ gyro_sample_covariance @ cross.T
    return (out + out.T) / 2


def _velocity_gain(u: np.ndarray, influence: np.ndarray) -> np.ndarray:
    """Fixed-influence SVD sensitivity to per-detection Doppler perturbations."""
    a = -u
    sqrt_weight = np.sqrt(influence)
    design = a * sqrt_weight[:, None]
    if np.linalg.matrix_rank(design) < 3:
        raise ValueError("Rank-deficient covariance geometry")
    # SVD avoids squaring the condition number in a normal-equation inverse.
    left, s, right = np.linalg.svd(design, full_matrices=False)
    return ((right.T / s) @ left.T) * sqrt_weight[None, :]
