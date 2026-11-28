"""Conditional radar/IMU spatial and timing diagnostics using shared preintegrals.

R_IR'=Exp(delta_theta_I) R_IR, ell_IR'=ell_IR+delta_ell_I.
Positive tau assigns a radar sample stamped t_R to IMU time t_R+tau.
Rotation correction is about the radar origin; it does not rotate the lever.
"""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from dsp_project.gyro_calibration import supported_intervals
from dsp_project.imu_bias import BiasWindows


def _skew(x):
    return np.array([[0, -x[2], x[1]], [x[2], 0, -x[0]], [-x[1], x[0], 0]])


def corrected_transform(ir, rotation_delta, lever_delta):
    """Independent SO(3) and origin-displacement perturbations in IMU axes."""
    out = ir.copy()
    out[:3, :3] = Rotation.from_rotvec(rotation_delta).as_matrix() @ ir[:3, :3]
    out[:3, 3] = ir[:3, 3] + lever_delta
    return out


class CalibrationWindows:
    """Spatial/time-dependent endpoint velocities on full-rate IMU preintegrals."""

    def __init__(self, windows: BiasWindows, radar_time, velocity, max_lag=0.2):
        if (
            velocity.shape != (len(radar_time), 3)
            or not np.isfinite(velocity).all()
            or not supported_intervals(radar_time, windows.starts, windows.ends, max_lag, 0.2).all()
        ):
            raise ValueError("Full radar support for all candidate time offsets required")
        self.windows = windows
        self.origin = windows.time[0]
        self.rt = radar_time - self.origin
        self.velocity = velocity
        self.max_lag = max_lag
        self.index = np.column_stack([windows.left, windows.right])
        self.query = windows.time[self.index] - self.origin
        self.duration = windows.duration

    def radar_endpoints(self, lag):
        if not np.isfinite(lag) or abs(lag) > self.max_lag + 1e-9:
            raise ValueError("Time offset outside validated support")
        query = self.query - lag
        velocity = np.stack([np.interp(query, self.rt, c) for c in self.velocity.T], axis=-1)
        # Exact piecewise-linear timing derivative except at the original knots.
        segment = np.clip(np.searchsorted(self.rt, query, side="right") - 1, 0, len(self.rt) - 2)
        slope = (self.velocity[segment + 1] - self.velocity[segment]) / np.diff(self.rt)[
            segment, None
        ]
        return velocity, slope

    def gravity(self, bg, ba, rotation_delta=None, lever_delta=None, lag=0.0):
        rotation_delta = np.zeros(3) if rotation_delta is None else rotation_delta
        lever_delta = np.zeros(3) if lever_delta is None else lever_delta
        p = self.windows
        r, force, integral_r = p.integrals(tuple(bg))
        ir = corrected_transform(p.ir, rotation_delta, lever_delta)
        rv, _ = self.radar_endpoints(lag)
        vi = rv @ ir[:3, :3].T - np.cross(p.gyro[self.index] - bg, ir[:3, 3])
        world_v = np.einsum("nkij,nkj->nki", r[self.index], vi)
        impulse = (
            force[p.right]
            - force[p.left]
            - np.einsum("nij,j->ni", integral_r[p.right] - integral_r[p.left], ba)
            - (world_v[:, 1] - world_v[:, 0])
        )
        return impulse / self.duration[:, None]

    def calibration_jacobian(self, bg=None, lag=0.0):
        """At nominal extrinsics: d gravity/d[rotation_I,lever_I,tau], shape (3N,7)."""
        bg = np.zeros(3) if bg is None else bg
        p = self.windows
        r, _, _ = p.integrals(tuple(bg))
        rv, slope = self.radar_endpoints(lag)
        qi = r[self.index]
        body = rv @ p.ir[:3, :3].T
        w = p.gyro[self.index] - bg
        jrot = np.array(
            [
                (b @ _skew(vb) - a @ _skew(va)) / dt
                for (a, b), (va, vb), dt in zip(qi, body, self.duration, strict=True)
            ]
        )
        jlever = np.array(
            [
                (b @ _skew(wb) - a @ _skew(wa)) / dt
                for (a, b), (wa, wb), dt in zip(qi, w, self.duration, strict=True)
            ]
        )
        ds = slope @ p.ir[:3, :3].T
        jt = (
            np.einsum("nij,nj->ni", qi[:, 1], ds[:, 1])
            - np.einsum("nij,nj->ni", qi[:, 0], ds[:, 0])
        ) / self.duration[:, None]
        return np.concatenate([jrot, jlever, jt[:, :, None]], axis=2).reshape(-1, 7)

    def observability(self, mask, include_gyro_bias=False):
        """Scaled, nuisance-projected sensitivities; no probabilistic confidence claim."""
        p = self.windows
        r, _, ar = p.integrals((0.0, 0.0, 0.0))
        cal = self.calibration_jacobian().reshape(-1, 3, 7)[mask].reshape(-1, 7)
        ja = -(ar[p.right] - ar[p.left]) / self.duration[:, None, None]
        g = self.gravity(np.zeros(3), np.zeros(3))[mask].mean(axis=0)
        angles = Rotation.align_vectors([g / np.linalg.norm(g)], [[0, 0, 1]])[0].as_rotvec()[:2]

        def direction(x):
            return Rotation.from_rotvec([*x, 0.0]).apply([0, 0, 9.80665])

        jg = np.column_stack(
            [
                (direction(angles + axis * 1e-5) - direction(angles - axis * 1e-5)) / (2e-5)
                for axis in np.eye(2)
            ]
        )
        nuisance = np.column_stack([ja[mask].reshape(-1, 3), np.tile(-jg, (int(mask.sum()), 1))])
        if include_gyro_bias:
            jb = np.column_stack(
                [
                    (
                        (
                            self.gravity(axis * 1e-5, np.zeros(3))
                            - self.gravity(-axis * 1e-5, np.zeros(3))
                        )
                        / (2e-5)
                    )[mask].ravel()
                    for axis in np.eye(3)
                ]
            )
            nuisance = np.column_stack([nuisance, jb])
        scales = np.r_[np.full(3, np.deg2rad(1)), np.full(3, 0.1), 0.05]
        projected = cal - nuisance @ np.linalg.lstsq(nuisance, cal, rcond=None)[0]
        _, singular, vt = np.linalg.svd(projected * scales, full_matrices=False)
        return {
            "order": ["rot_x", "rot_y", "rot_z", "lever_x", "lever_y", "lever_z", "tau"],
            "scales": [float(x) for x in scales],
            "scaled_singular_values": singular.tolist(),
            "relative_modes_over_0p05": int(np.sum(singular > 0.05 * singular[0])),
            "scaled_column_norms": np.linalg.norm(projected * scales, axis=0).tolist(),
            "weakest_scaled_mode": vt[-1].tolist(),
            "gyro_bias_projected": include_gyro_bias,
            "warning": (
                "Units-scaled local sensitivity; not proof of physical identifiability "
                "or a confidence interval"
            ),
        }


def fit_calibration(problem: CalibrationWindows, mask, spec, max_nfev=30, initial=None):
    """Bounded robust diagnostic fit; no calibration prior or reference input."""
    fields = []
    scales = []
    bounds = []
    for key, size, scale, bound in [
        ("rotation", 3, np.deg2rad(1), np.deg2rad(2)),
        ("lever", 3, 0.1, 0.25),
        ("time", 1, 0.05, problem.max_lag),
        ("accel_bias", 3, 0.1, 1.0),
        ("gyro_bias", 3, 0.001, 0.02),
    ]:
        if spec.get(key, False):
            fields.append((key, slice(len(scales), len(scales) + size)))
            scales.extend([scale] * size)
            bounds.extend([bound] * size)
    fields.append(("gravity", slice(len(scales), len(scales) + 2)))
    scales.extend([0.05, 0.05])
    bounds.extend([0.3, 0.3])
    scales = np.array(scales)
    bounds = np.array(bounds)
    if mask.shape != problem.duration.shape or mask.sum() < 4:
        raise ValueError("Insufficient calibration windows")

    def unpack(x):
        d = {key: x[s] for key, s in fields}
        return (
            d.get("rotation", np.zeros(3)),
            d.get("lever", np.zeros(3)),
            float(d["time"][0]) if "time" in d else spec.get("fixed_lag_s", 0.0),
            d.get("accel_bias", np.zeros(3)),
            d.get("gyro_bias", np.zeros(3)),
            Rotation.from_rotvec([*d["gravity"], 0.0]).apply([0, 0, 9.80665]),
        )

    def residual(x):
        rot, lever, lag, ba, bg, grav = unpack(x)
        return (problem.gravity(bg, ba, rot, lever, lag)[mask] - grav).ravel()

    x = np.zeros(len(scales))
    g = problem.gravity(np.zeros(3), np.zeros(3), lag=spec.get("fixed_lag_s", 0.0))[mask].mean(
        axis=0
    )
    x[-2:] = np.clip(
        Rotation.align_vectors([g / np.linalg.norm(g)], [[0, 0, 1]])[0].as_rotvec()[:2], -0.29, 0.29
    )
    if initial is not None:
        seed = {
            "rotation": initial.get("rotation_delta_imu_rad", np.zeros(3)),
            "lever": initial.get("lever_delta_imu_m", np.zeros(3)),
            "time": [initial.get("radar_assignment_shift_s", 0.0)],
            "accel_bias": initial.get("accel_bias_m_s2", np.zeros(3)),
            "gyro_bias": initial.get("gyro_bias_rad_s", np.zeros(3)),
        }
        seed_lag = seed["time"][0] if spec.get("time") else spec.get("fixed_lag_s", 0.0)
        gravity = problem.gravity(np.zeros(3), np.zeros(3), lag=seed_lag)[mask].mean(axis=0)
        x[-2:] = np.clip(
            Rotation.align_vectors([gravity / np.linalg.norm(gravity)], [[0, 0, 1]])[0].as_rotvec()[
                :2
            ],
            -0.29,
            0.29,
        )
        for key, index in fields:
            if key in seed:
                x[index] = seed[key]
        if np.any(abs(x) >= bounds):
            raise ValueError("Calibration initialization outside search bounds")
    fit = least_squares(
        residual,
        x,
        bounds=(-bounds, bounds),
        x_scale=scales,
        loss="soft_l1",
        f_scale=0.1,
        max_nfev=max_nfev,
        ftol=1e-7,
        xtol=1e-7,
        gtol=1e-7,
    )
    rot, lever, lag, ba, bg, grav = unpack(fit.x)
    error = problem.gravity(bg, ba, rot, lever, lag) - grav

    def score(use):
        e = error[use]
        return {
            "windows": int(use.sum()),
            "rmse_m_s2": float(np.sqrt(np.mean(np.sum(e**2, axis=1)))),
            "mean_soft_l1_m2_s4": float(np.mean(2 * 0.1**2 * (np.sqrt(1 + (e / 0.1) ** 2) - 1))),
        }

    return {
        "success": bool(fit.success),
        "message": fit.message,
        "nfev": fit.nfev,
        "spec": spec,
        "rotation_delta_imu_rad": rot.tolist(),
        "rotation_angle_deg": float(np.rad2deg(np.linalg.norm(rot))),
        "lever_delta_imu_m": lever.tolist(),
        "radar_assignment_shift_s": lag,
        "accel_bias_m_s2": ba.tolist(),
        "gyro_bias_rad_s": bg.tolist(),
        "gravity_gauge_m_s2": grav.tolist(),
        "bound_hit": bool(
            np.any(abs(fit.x) > 0.99 * bounds) or np.linalg.norm(rot) > np.deg2rad(2)
        ),
        "fit": score(mask),
        "check": score(~mask) if (~mask).any() else None,
    }


def project_reflectors(xyz, camera_from_radar, intrinsics, distortion=None):
    """Project metric native radar XYZ into camera pixels, optional radtan k1/k2/p1/p2.

    Pixel-origin and rectification conventions must be checked against annotations;
    the pinhole option models already-undistorted image measurements.
    """
    points = np.asarray(xyz, float)
    transform = np.asarray(camera_from_radar, float)
    k = np.asarray(intrinsics, float)
    d = np.zeros(4) if distortion is None else np.asarray(distortion, float)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or transform.shape != (4, 4)
        or k.shape != (4,)
        or d.shape != (4,)
        or not np.isfinite(np.r_[points.ravel(), transform.ravel(), k, d]).all()
        or np.any(k[:2] <= 0)
    ):
        raise ValueError("Invalid camera projection inputs")
    cam = points @ transform[:3, :3].T + transform[:3, 3]
    if np.any(cam[:, 2] <= 0):
        raise ValueError("Reflector behind camera")
    xy = cam[:, :2] / cam[:, 2, None]
    x, y = xy.T
    r2 = x * x + y * y
    radial = 1 + d[0] * r2 + d[1] * r2 * r2
    xd = x * radial + 2 * d[2] * x * y + d[3] * (r2 + 2 * x * x)
    yd = y * radial + d[2] * (r2 + 2 * y * y) + 2 * d[3] * x * y
    return np.column_stack([xd * k[0] + k[2], yd * k[1] + k[3]])
