"""Geometry-conditioned Doppler velocity priors; no global height constraint.

Measurement means are existing converged Cauchy fits. Covariance and prior
hypotheses determine finite corrections, not semantic moving-target labels.
"""

import numpy as np

from dsp_project.uncertainty import _velocity_gain


def correlated_doppler_covariance(xyz, influence, groups, common_std):
    """K B diag(tau²) B.T K.T for shared Doppler offsets within angular tiles.

    A declared spatial-correlation hypothesis, not a covariance calibration.
    B is the one-hot tile membership matrix and K freezes robust influences.
    """
    xyz = np.asarray(xyz, float)
    if (
        xyz.ndim != 2
        or xyz.shape[1] != 3
        or not np.isfinite(xyz).all()
        or influence.shape != (len(xyz),)
        or not np.isfinite(influence).all()
        or np.any(influence < 0)
        or groups.shape != (len(xyz),)
        or not np.issubdtype(groups.dtype, np.integer)
        or not np.isfinite(common_std)
        or common_std < 0
    ):
        raise ValueError("Invalid shared-Doppler model")
    norm = np.linalg.norm(xyz, axis=1)
    if np.any(norm <= 0):
        raise ValueError("Undefined radar ray")
    gain = _velocity_gain(xyz / norm[:, None], influence)
    _, labels = np.unique(groups, return_inverse=True)
    grouped = np.zeros((int(labels.max()) + 1, 3))
    np.add.at(grouped, labels, gain.T)
    out = (grouped.T @ grouped) * common_std**2
    return (out + out.T) / 2


def fuse_velocity(velocity, covariance, design, target, prior_covariance):
    """Finite Gaussian-prior update of a robust-fit Gaussian approximation.

    Joseph covariance update with linear solves. These engineering covariances
    are not calibrated posterior confidence. Strong data can override the prior.
    """
    v = np.asarray(velocity, float)
    c = np.asarray(covariance, float)
    h = np.asarray(design, float)
    y = np.asarray(target, float)
    r = np.asarray(prior_covariance, float)
    if (
        v.shape != (3,)
        or c.shape != (3, 3)
        or h.ndim != 2
        or h.shape[1] != 3
        or y.shape != (len(h),)
        or r.shape != (len(h), len(h))
        or not np.isfinite(np.r_[v, c.ravel(), h.ravel(), y, r.ravel()]).all()
    ):
        raise ValueError("Invalid velocity/prior dimensions")
    for matrix in [c, r]:
        if not np.allclose(matrix, matrix.T) or np.linalg.eigvalsh(matrix).min() <= 0:
            raise ValueError("Positive definite covariance required")
    gain = np.linalg.solve(h @ c @ h.T + r, h @ c).T
    mean = v + gain @ (y - h @ v)
    residual = np.eye(3) - gain @ h
    post = residual @ c @ residual.T + gain @ r @ gain.T
    return mean, (post + post.T) / 2, gain


def transverse_prior(ir, vehicle_from_imu, point_imu, omega, gyro_covariance, speed, config, axes):
    """v_C^V = R_VI[R_IR v_R + omega x (r_IC-ell_IR)].

    r_IC is IMU-to-constraint-point in IMU coordinates; axes select lateral and/or
    normal *vehicle* components. Neither R_VI nor r_IC is estimated from RTK here.
    Unknown mounting/reference point contributes finite engineering uncertainty.
    """
    rotation = np.asarray(vehicle_from_imu, float)
    point = np.asarray(point_imu, float)
    if (
        rotation.shape != (3, 3)
        or point.shape != (3,)
        or not np.isfinite(rotation).all()
        or not np.isfinite(point).all()
        or not np.allclose(rotation.T @ rotation, np.eye(3))
        or not np.isclose(np.linalg.det(rotation), 1)
        or any(a not in [1, 2] for a in axes)
    ):
        raise ValueError("Proper vehicle frame and lateral/normal axes required")
    stds = np.array(
        [
            config["lateral_std_m_s"],
            config["normal_std_m_s"],
            config["frame_std_deg"],
            config["point_std_m"],
        ]
    )
    if (
        not len(axes)
        or len(set(axes)) != len(axes)
        or not np.isfinite(stds).all()
        or np.any(stds < 0)
        or min(stds[:2]) <= 0
        or stds[2] >= 45
        or np.asarray(omega).shape != (3,)
        or not np.isfinite(omega).all()
        or not np.isfinite(speed)
        or gyro_covariance.shape != (3, 3)
        or not np.isfinite(gyro_covariance).all()
        or not np.allclose(gyro_covariance, gyro_covariance.T)
        or np.linalg.eigvalsh(gyro_covariance).min() < 0
    ):
        raise ValueError("Invalid finite vehicle-prior uncertainty")
    select = np.eye(3)[list(axes)] @ rotation
    lever = ir[:3, 3] - point
    h = select @ ir[:3, :3]
    target = select @ np.cross(omega, lever)
    floor = np.array(
        [config["lateral_std_m_s"] if a == 1 else config["normal_std_m_s"] for a in axes]
    )
    angle = np.sin(np.deg2rad(config["frame_std_deg"]))
    uncertainty = np.diag(floor**2 + (abs(speed) * angle) ** 2)

    # Angular-rate and unknown reference-point contributions at the correct origin.
    def cross(x):
        return np.array([[0, -x[2], x[1]], [x[2], 0, -x[0]], [-x[1], x[0], 0]])

    uncertainty += select @ cross(lever) @ gyro_covariance @ cross(lever).T @ select.T
    uncertainty += config["point_std_m"] ** 2 * select @ cross(omega) @ cross(omega).T @ select.T
    return h, target, uncertainty


def temporal_velocity_prior(
    previous, previous_covariance, ir, current_from_previous, previous_omega, omega, dt, accel_std
):
    """One-step constant-world-velocity prior, using previous raw radar fit.

    No recursive posterior reuse: avoid silently accumulating confidence through
    correlated consecutive radar measurements. Q=(sigma_a dt)² I permits genuine
    acceleration/heave; no direction is pulled to zero. Shared time errors remain
    uncalibrated. Reset rather than bridge unsupported radar/gyro intervals.
    """
    if not np.isfinite([dt, accel_std]).all() or min(dt, accel_std) <= 0:
        raise ValueError("Positive time and acceleration uncertainty required")
    r = ir[:3, :3]
    ell = ir[:3, 3]
    d = current_from_previous
    mean = r.T @ (d @ (r @ previous - np.cross(previous_omega, ell)) + np.cross(omega, ell))
    transport = r.T @ d @ r
    covariance = transport @ previous_covariance @ transport.T + np.eye(3) * (accel_std * dt) ** 2
    return mean, covariance
