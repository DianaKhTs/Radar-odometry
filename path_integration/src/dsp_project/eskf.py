"""15-state right-multiplicative radar–IMU error-state Kalman filter.

Nominal state: world position/velocity, world-from-IMU rotation, gyro/accel bias.
Error ordering: [dp_W,dv_W,dtheta_I,dbg_I,dba_I], R_true=R_nom Exp(dtheta).
Radar model h=R_IR.T (R_WI.T v_W + (omega_m-bg) cross ell_IR).
No pose reference is accepted by this module.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation


def skew(v: np.ndarray) -> np.ndarray:
    x, y, z = v
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


@dataclass
class ESKF:
    rotation: Rotation
    gyro_bias: np.ndarray
    accel_bias: np.ndarray
    # Continuous noise densities: acceleration, angular rate, gyro/accel bias RW.
    noise: np.ndarray
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    covariance: np.ndarray = field(
        default_factory=lambda: np.diag(
            np.r_[
                np.full(3, 1e-8),
                np.full(3, 0.05**2),
                np.deg2rad([0.5, 0.5, 5.0]) ** 2,
                np.full(3, 0.002**2),
                np.full(3, 0.1**2),
            ]
        )
    )

    def propagate(self, accel: np.ndarray, gyro: np.ndarray, dt: float) -> None:
        """Midpoint nominal propagation; second-order Phi, PSD midpoint Qd.

        Continuous F: dp'=dv, dv'=-R[f]x dtheta-R dba,
        dtheta'=-[omega]x dtheta-dbg. dt must be <=0.03 seconds.
        """
        if not 0 < dt <= 0.030001 or not np.isfinite(np.r_[accel, gyro, self.noise]).all():
            raise ValueError("Invalid propagation sample/dt/noise")
        if self.noise.shape != (12,) or np.any(self.noise < 0):
            raise ValueError("Twelve nonnegative noise densities required")
        w = gyro - self.gyro_bias
        f = accel - self.accel_bias
        mid = self.rotation * Rotation.from_rotvec(w * dt / 2)
        rw = mid.as_matrix()
        a = mid.apply(f) + [0, 0, -9.80665]
        self.position += self.velocity * dt + 0.5 * a * dt**2
        self.velocity += a * dt
        self.rotation = self.rotation * Rotation.from_rotvec(w * dt)
        fmat = np.zeros((15, 15))
        fmat[:3, 3:6] = np.eye(3)
        fmat[3:6, 6:9] = -rw @ skew(f)
        fmat[3:6, 12:15] = -rw
        fmat[6:9, 6:9] = -skew(w)
        fmat[6:9, 9:12] = -np.eye(3)
        g = np.zeros((15, 12))
        g[3:6, :3] = -rw
        g[6:9, 3:6] = -np.eye(3)
        g[9:12, 6:9] = np.eye(3)
        g[12:15, 9:12] = np.eye(3)
        phi = np.eye(15) + fmat * dt + 0.5 * (fmat @ fmat) * dt**2
        b = (np.eye(15) + 0.5 * fmat * dt) @ g
        q = (b * self.noise**2) @ b.T * dt
        self.covariance = phi @ self.covariance @ phi.T + q
        self.covariance = (self.covariance + self.covariance.T) / 2

    def prediction(
        self, gyro: np.ndarray, imu_from_radar: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Radar-origin velocity in radar axes and analytic error-state Jacobian."""
        rir = imu_from_radar[:3, :3]
        ell = imu_from_radar[:3, 3]
        local = self.rotation.inv().apply(self.velocity)
        h = rir.T @ (local + np.cross(gyro - self.gyro_bias, ell))
        jac = np.zeros((3, 15))
        jac[:, 3:6] = rir.T @ self.rotation.as_matrix().T
        jac[:, 6:9] = rir.T @ skew(local)
        jac[:, 9:12] = rir.T @ skew(ell)
        return h, jac

    def update(
        self,
        measurement: np.ndarray,
        covariance: np.ndarray,
        gyro: np.ndarray,
        imu_from_radar: np.ndarray,
        gate: float = 16.266236,
    ) -> dict:
        """3-DOF 99.9% NIS gate, Joseph update, SO(3) injection and reset."""
        h, jac = self.prediction(gyro, imu_from_radar)
        return self._correct(measurement - h, covariance, jac, gate)

    def zero_velocity_update(self, covariance: np.ndarray) -> dict:
        """Finite-uncertainty physical standstill observation; no position reset."""
        jac = np.zeros((3, 15))
        jac[:, 3:6] = np.eye(3)
        return self._correct(-self.velocity, covariance, jac, 16.266236)

    def zero_rate_update(self, mean_gyro: np.ndarray, covariance: np.ndarray) -> dict:
        """Under detected standstill, mean gyro measures gyro bias (not yaw)."""
        jac = np.zeros((3, 15))
        jac[:, 9:12] = np.eye(3)
        return self._correct(mean_gyro - self.gyro_bias, covariance, jac, 16.266236)

    def _correct(
        self, residual: np.ndarray, covariance: np.ndarray, jac: np.ndarray, gate: float
    ) -> dict:
        """Shared Joseph/injection/reset path for independent 3D update models."""
        if covariance.shape != (3, 3) or not np.isfinite(covariance).all():
            raise ValueError("Invalid radar covariance")
        if not np.allclose(covariance, covariance.T) or np.linalg.eigvalsh(covariance).min() <= 0:
            raise ValueError("Positive definite symmetric radar covariance required")
        if residual.shape != (3,) or not np.isfinite(residual).all():
            raise ValueError("Invalid radar measurement")
        s = jac @ self.covariance @ jac.T + covariance
        nis = float(residual @ np.linalg.solve(s, residual))
        accepted = nis <= gate
        if accepted:
            gain = np.linalg.solve(s, jac @ self.covariance).T
            delta = gain @ residual
            ikh = np.eye(15) - gain @ jac
            self.covariance = ikh @ self.covariance @ ikh.T + gain @ covariance @ gain.T
            self.position += delta[:3]
            self.velocity += delta[3:6]
            self.rotation = self.rotation * Rotation.from_rotvec(delta[6:9])
            self.gyro_bias += delta[9:12]
            self.accel_bias += delta[12:15]
            # Right SO(3) Jacobian is the covariance-reset Jacobian.
            theta = delta[6:9]
            angle = np.linalg.norm(theta)
            cross = skew(theta)
            if angle < 1e-6:
                jr = np.eye(3) - 0.5 * cross + cross @ cross / 6
            else:
                jr = (
                    np.eye(3)
                    - (1 - np.cos(angle)) / angle**2 * cross
                    + (angle - np.sin(angle)) / angle**3 * (cross @ cross)
                )
            reset = np.eye(15)
            reset[6:9, 6:9] = jr
            self.covariance = reset @ self.covariance @ reset.T
            self.covariance = (self.covariance + self.covariance.T) / 2
        return {
            "innovation": residual,
            "innovation_covariance": s,
            "nis": nis,
            "accepted": accepted,
        }
