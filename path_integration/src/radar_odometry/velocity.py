"""Robust Doppler fitting for planar and spatial scans."""

import numpy as np

from .solvers import irls
from .types import RadarPointCloud, Status, VelocityEstimate


def _rejected(reason):
    return VelocityEstimate(None, Status.REJECTED, 0, np.empty(0), reason)


def _fit(design, doppler, seed, scale, status):
    velocity, converged = irls(design, doppler, seed, scale)
    residual = doppler - design @ velocity
    inliers = np.abs(residual) <= 2 * scale
    support = int(inliers.sum())

    if not converged or support <= len(doppler) / 2:
        return None

    if np.linalg.matrix_rank(design[inliers]) < design.shape[1]:
        return None

    return VelocityEstimate(velocity, status, support, residual)


class DopplerVelocityEstimator:
    """Periodic Doppler needs a prior close enough to resolve the nearest alias."""

    def __init__(self, *, loss_scale=0.25, doppler_period=None):
        self.loss_scale = loss_scale
        self.doppler_period = doppler_period

    def estimate(self, cloud: RadarPointCloud, prior=None) -> VelocityEstimate:
        design = -cloud.rays
        doppler = cloud.doppler
        period = self.doppler_period

        if period is not None:
            if prior is None:
                return _rejected("ambiguous Doppler without prior")
            doppler = doppler + period * np.rint((design @ prior - doppler) / period)

        initial, _, rank, _ = np.linalg.lstsq(design, doppler, rcond=None)

        if rank < design.shape[1]:
            return _rejected("insufficient geometry")

        scale = self.loss_scale
        status = Status.MEASURED if period is None else Status.RECOVERED
        best = _fit(design, doppler, initial, scale, status)

        if prior is not None and (best is None or best.support < len(doppler)):
            recovered = _fit(design, doppler, prior, scale, Status.RECOVERED)
            if recovered and (best is None or recovered.support > best.support):
                best = recovered

        return best or _rejected("no supported fit")
