"""Past radar pooling and periodic Doppler continuity in a common rotation gauge."""

from collections import deque
from dataclasses import dataclass

import numpy as np

from .solvers import irls, ransac
from .types import Status, VelocityEstimate


@dataclass(frozen=True)
class ContinuityConfig:
    period: float = 30.725332027203554
    scale: float = 0.4800833129250555
    band: float = 0.6001041411563194
    pool_ns: int = 200_000_000
    window_ns: int = 1_000_000_000
    prior_age_ns: int = 150_000_000
    mode_age_ns: int = 500_000_000
    minimum_points: int = 8
    minimum_priors: int = 5
    maximum_condition: float = 20.0
    seed: int = 1729


def _location(values):
    center = np.median(values[:, :2], axis=0)

    for _ in range(100):
        weights = 1 / (1 + np.sum((values[:, :2] - center) ** 2, axis=1))
        updated = np.average(values[:, :2], axis=0, weights=weights)
        if np.linalg.norm(updated - center) <= 1e-6 * (1 + np.linalg.norm(center)):
            return np.average(values, axis=0, weights=weights)
        center = updated

    return None


class DopplerContinuity:
    """Planar radar, zero lever arm. rotation maps radar XYZ into world axes.

    History contains only earlier raw scans and past-pooled estimates. Pooled
    directions follow upstream azimuth projection after gyro rotation. Supply
    orientations from one consistent gauge, including startup attitude.
    """

    def __init__(self, config=None):
        self._config = config or ContinuityConfig()
        self._scans = deque()
        self._priors = deque()
        self._previous = None
        self._index = 0

    def estimate(self, cloud, rotation):
        cfg = self._config
        t = cloud.timestamp_ns

        while self._scans and self._scans[0][0] < t - cfg.pool_ns:
            self._scans.popleft()

        while self._priors and self._priors[0][0] < t - cfg.window_ns:
            self._priors.popleft()

        prior = self._pooled_prior(rotation) if len(cloud.doppler) else None
        self._index += 1
        self._scans.append((t, rotation, cloud.rays.copy(), cloud.doppler.copy()))

        if prior is not None:
            self._priors.append((t, rotation.apply(np.r_[prior, 0.0])))

        if len(self._priors) < cfg.minimum_priors or t - self._priors[-1][0] > cfg.prior_age_ns:
            return VelocityEstimate(
                None, Status.REJECTED, 0, np.empty(0), "insufficient past prior"
            )

        world = _location(np.array([v for _, v in self._priors]))

        if world is None:
            return VelocityEstimate(None, Status.REJECTED, 0, np.empty(0), "prior did not converge")

        prior = rotation.inv().apply(world)[:2]
        target = prior

        if self._previous and t - self._previous[0] <= cfg.mode_age_ns:
            target = rotation.inv().apply(self._previous[1])[:2]

        choices = [
            self._candidate(cloud, prior + [offset, 0], target)
            for offset in (0, cfg.period, -cfg.period)
        ]
        _, velocity, measured, residual = min(choices, key=lambda c: c[0])
        self._previous = (t, rotation.apply(np.r_[velocity, 0.0]))
        status = Status.RECOVERED if measured else Status.PREDICTED
        support = int((abs(residual) <= cfg.band).sum()) if measured else 0

        return VelocityEstimate(
            velocity, status, support, residual, "continuity" if measured else "prior"
        )

    def _pooled_prior(self, rotation):
        cfg = self._config

        if not self._scans:
            return None

        rays, doppler = [], []

        for _, previous, r, d in self._scans:
            rotated = (rotation.inv() * previous).apply(np.column_stack([r, np.zeros(len(r))]))
            angle = np.arctan2(rotated[:, 1], rotated[:, 0])
            rays.extend(np.column_stack([np.cos(angle), np.sin(angle)]))
            doppler.extend(d)

        design, doppler = -np.asarray(rays).reshape(-1, 2), np.asarray(doppler)

        if len(doppler) < cfg.minimum_points:
            return None

        fit = ransac(design, doppler, seed=cfg.seed + self._index, trials=48, threshold=cfg.band)

        if fit is None or fit.condition > cfg.maximum_condition:
            return None

        return (
            fit.velocity
            if (abs(doppler - design @ fit.velocity) <= cfg.band).sum() >= cfg.minimum_points
            else None
        )

    def _candidate(self, cloud, candidate, target):
        cfg = self._config
        design = -cloud.rays
        doppler = cloud.doppler + cfg.period * np.rint(
            (design @ candidate - cloud.doppler) / cfg.period
        )
        velocity, measured = candidate, False

        if len(doppler) >= cfg.minimum_points:
            fit, ok = irls(design, doppler, candidate, cfg.scale)
            if (
                ok
                and np.linalg.cond(design) <= cfg.maximum_condition
                and (abs(doppler - design @ fit) <= cfg.band).sum() >= cfg.minimum_points
            ):
                velocity, measured = fit, True

        residual = cloud.doppler - design @ velocity
        residual = (residual + cfg.period / 2) % cfg.period - cfg.period / 2
        cost = np.mean(np.minimum((residual / cfg.band) ** 2, 1)) if len(residual) else 1.0
        cost += 0.25 * min((np.linalg.norm(velocity - target) / 3) ** 2, 100)

        return cost, velocity, measured, residual
