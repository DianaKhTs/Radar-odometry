"""Offline integrated radar/raw-IMU bias diagnostics; no reference channels.

For fixed gyro gauge Q(0)=I, integrate Q(f-ba) and compare changes in Q v_I:
  [int_a^b Q(f-ba)dt - (Q_b v_b-Q_a v_a)]/T = g_gauge.
A constant-norm unknown gravity vector removes privileged initial attitude.
A fitted bias is conditional on rigid extrinsics, timestamps and radar velocity.
"""

from functools import lru_cache

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from dsp_project.gyro_calibration import integrate_gyro


class BiasWindows:
    """Full-rate raw IMU preintegrals for non-overlapping supported windows."""

    def __init__(self, time, accel, gyro, radar_time, velocity, ir, starts, ends, lag=0.0):
        if (
            time.ndim != 1
            or accel.shape != (len(time), 3)
            or gyro.shape != accel.shape
            or velocity.shape != (len(radar_time), 3)
            or starts.shape != ends.shape
            or not len(starts)
            or np.any(ends <= starts)
            or np.any(np.diff(time) <= 0)
            or np.any(np.diff(radar_time) <= 0)
            or not np.isfinite(
                np.r_[
                    time,
                    accel.ravel(),
                    gyro.ravel(),
                    radar_time,
                    velocity.ravel(),
                    starts,
                    ends,
                    ir.ravel(),
                    lag,
                ]
            ).all()
            or min(starts.min(), ends.min()) < max(time[0], radar_time[0] + lag)
            or max(starts.max(), ends.max()) > min(time[-1], radar_time[-1] + lag)
        ):
            raise ValueError("Invalid or unsupported bias windows")
        for left, right in zip(starts, ends, strict=True):
            # Include bracketing samples: no gap may be hidden by interpolation.
            lo = max(0, np.searchsorted(time, left, side="right") - 1)
            hi = min(len(time) - 1, np.searchsorted(time, right))
            lr = max(0, np.searchsorted(radar_time + lag, left, side="right") - 1)
            hr = min(len(radar_time) - 1, np.searchsorted(radar_time + lag, right))
            if np.any(np.diff(time[lo : hi + 1]) > 0.03) or np.any(
                np.diff(radar_time[lr : hr + 1]) > 0.2
            ):
                raise ValueError("Unsupported measurement gap in bias window")
        # Add exact window endpoints once, retaining every intervening raw IMU sample.
        use = (time >= starts.min()) & (time <= ends.max())
        self.time = np.unique(np.r_[time[use], starts, ends])
        if np.any(np.diff(self.time) > 0.03):
            raise ValueError("Unsupported gyro gauge across an inter-window IMU gap")
        self.accel = np.column_stack([np.interp(self.time, time, c) for c in accel.T])
        self.gyro = np.column_stack([np.interp(self.time, time, c) for c in gyro.T])
        self.left = np.searchsorted(self.time, starts)
        self.right = np.searchsorted(self.time, ends)
        self.duration = ends - starts
        self.starts, self.ends = starts, ends
        self.radar_velocity = np.column_stack(
            [np.interp(self.time, radar_time + lag, c) for c in velocity.T]
        )
        self.ir = ir
        self.integrals = lru_cache(maxsize=4)(self._integrals)

    def _integrals(self, bias):
        q = integrate_gyro(self.time, self.gyro, np.array(bias))
        r = q.as_matrix()
        force = cumulative_trapezoid(q.apply(self.accel), self.time, axis=0, initial=0)
        rotation = cumulative_trapezoid(r, self.time, axis=0, initial=0)
        return r, force, rotation

    def gravity(self, bg, ba, radar_offset=None):
        """Gravity vectors in one arbitrary inertial gauge, one per full window."""
        r, force, rotation = self.integrals(tuple(bg))
        offset = np.zeros(3) if radar_offset is None else radar_offset
        vi = (self.radar_velocity + offset) @ self.ir[:3, :3].T
        vi -= np.cross(self.gyro - bg, self.ir[:3, 3])
        world_v = np.einsum("nij,nj->ni", r, vi)
        impulse = force - np.einsum("nij,j->ni", rotation, ba) - world_v
        return (impulse[self.right] - impulse[self.left]) / self.duration[:, None]


def fit_bias(problem: BiasWindows, fit_mask: np.ndarray, mode: str, max_nfev=25, warm_start=None):
    """Bounded diagnostic robust fit; no zero-centered bias regularizer or GT.

    Modes zero_bg/free_ba, free_bg/zero_ba and joint separate assumptions.
    Radar-offset nuisance is a confounding test, not a calibrated radar correction.
    """
    if (
        fit_mask.shape != problem.duration.shape
        or fit_mask.sum() < 4
        or mode not in ["zero_bg_free_ba", "free_bg_zero_ba", "joint", "joint_radar_offset"]
    ):
        raise ValueError("Invalid bias fit support or mode")
    free_bg = mode != "zero_bg_free_ba"
    free_ba = mode != "free_bg_zero_ba"
    free_offset = mode == "joint_radar_offset"
    scales = np.r_[
        np.full(3, 0.001) if free_bg else [],
        np.full(3, 0.1) if free_ba else [],
        np.full(3, 0.1) if free_offset else [],
        [0.05, 0.05],
    ]
    limits = np.r_[
        np.full(3, 0.02) if free_bg else [],
        np.ones(3) if free_ba else [],
        np.full(3, 0.5) if free_offset else [],
        [0.3, 0.3],
    ]

    def unpack(x):
        pos = 0
        bg = x[pos : pos + 3] if free_bg else np.zeros(3)
        pos += 3 * free_bg
        ba = x[pos : pos + 3] if free_ba else np.zeros(3)
        pos += 3 * free_ba
        offset = x[pos : pos + 3] if free_offset else np.zeros(3)
        gravity = Rotation.from_rotvec([*x[-2:], 0.0]).apply([0, 0, 9.80665])
        return bg, ba, offset, gravity

    def residual(x, mask=fit_mask):
        bg, ba, offset, gravity = unpack(x)
        return (problem.gravity(bg, ba, offset)[mask] - gravity).ravel()

    zero = np.zeros(len(scales))
    g = problem.gravity(np.zeros(3), np.zeros(3))[fit_mask].mean(axis=0)
    initial = Rotation.align_vectors([g / np.linalg.norm(g)], [[0, 0, 1]])[0].as_rotvec()
    zero[-2:] = np.clip(initial[:2], -0.29, 0.29)
    if warm_start is not None:
        gravity_seed = np.array(warm_start["gravity_gauge_m_s2"])
        angles = Rotation.align_vectors([gravity_seed / np.linalg.norm(gravity_seed)], [[0, 0, 1]])[
            0
        ].as_rotvec()[:2]
        zero = np.r_[
            warm_start["gyro_bias_rad_s"] if free_bg else [],
            warm_start["accel_bias_m_s2"] if free_ba else [],
            warm_start["radar_offset_native_m_s"] if free_offset else [],
            angles,
        ]
        if np.any(abs(zero) >= limits):
            raise ValueError("Warm start outside diagnostic bounds")
    fit = least_squares(
        residual,
        zero,
        x_scale=scales,
        bounds=(-limits, limits),
        loss="soft_l1",
        f_scale=0.1,
        max_nfev=max_nfev,
        ftol=1e-7,
        xtol=1e-7,
        gtol=1e-7,
    )
    bg, ba, offset, gravity = unpack(fit.x)
    # Unweighted physical Jacobian, scaled for comparability; not robust-cost Hessian.
    eps = 1e-5
    jac = np.column_stack(
        [
            (
                residual(fit.x + np.eye(len(scales))[j] * eps)
                - residual(fit.x - np.eye(len(scales))[j] * eps)
            )
            / (2 * eps)
            for j in range(len(scales))
        ]
    )
    singular = np.linalg.svd(jac * scales, compute_uv=False)
    projected = None
    if free_bg:
        nuisance = jac[:, 3:]
        jg = jac[:, :3] - nuisance @ np.linalg.lstsq(nuisance, jac[:, :3], rcond=None)[0]
        projected = np.linalg.svd(jg, compute_uv=False)
    errors = problem.gravity(bg, ba, offset) - gravity

    def score(mask):
        return {
            "windows": int(mask.sum()),
            "gravity_residual_rmse_m_s2": float(
                np.sqrt(np.mean(np.sum(errors[mask] ** 2, axis=1)))
            ),
            "component_mean_m_s2": errors[mask].mean(axis=0).tolist(),
        }

    return {
        "mode": mode,
        "success": bool(fit.success),
        "message": fit.message,
        "nfev": fit.nfev,
        "gyro_bias_rad_s": bg.tolist(),
        "accel_bias_m_s2": ba.tolist(),
        "radar_offset_native_m_s": offset.tolist(),
        "gravity_gauge_m_s2": gravity.tolist(),
        "bound_hit": bool(np.any(abs(fit.x) > 0.99 * limits)),
        "scaled_singular_values": singular.tolist(),
        "gyro_after_nuisance_singular_values": None if projected is None else projected.tolist(),
        "fit": score(fit_mask),
        "check": score(~fit_mask) if (~fit_mask).any() else None,
        "uncertainty_status": (
            "Conditional sensitivity only; correlation/systematic error "
            "prevent calibrated confidence intervals"
        ),
    }
