"""MSC recovery admission and spatial selection, independent of file formats."""

from dataclasses import dataclass

import numpy as np

from .solvers import irls, least_absolute
from .types import Status, VelocityEstimate


@dataclass(frozen=True)
class RecoveryConfig:
    scale: float = 0.25
    initial_iterations: int = 200
    maximum_iterations: int = 1000
    tolerance: float = 1e-7
    minimum_points: int = 20
    minimum_fraction: float = 0.1
    maximum_condition: float = 100.0
    doppler_std: float = 0.1
    bearing_std_deg: float = 1.0
    sigma_multiplier: float = 3.0
    l1_time_limit_s: float = 5.0


def inlier_mask(residual, velocity, config):
    """Account for bearing uncertainty at the fitted speed."""
    band = config.sigma_multiplier * np.hypot(
        config.doppler_std, np.sin(np.deg2rad(config.bearing_std_deg)) * np.linalg.norm(velocity)
    )

    return abs(residual) <= band


def supported(design, residual, velocity, config):
    mask = inlier_mask(residual, velocity, config)

    return (
        mask.sum() >= config.minimum_points
        and mask.mean() >= config.minimum_fraction
        and np.linalg.matrix_rank(design[mask]) == design.shape[1]
        and np.linalg.cond(design[mask]) <= config.maximum_condition
    )


def recover(cloud, config=None):
    """Keep converged initial fits. Extend, then LAD-seeded Cauchy, then LAD.

    Original first-stage admission deliberately differs from recovery admission,
    matching the research cascade. Neither rule establishes stationary-object identity.
    """
    config = config or RecoveryConfig()
    design, d = -cloud.rays, cloud.doppler
    seed, _, rank, _ = np.linalg.lstsq(design, d, rcond=None)

    if rank < design.shape[1]:
        return VelocityEstimate(None, Status.REJECTED, 0, np.empty(0), "insufficient geometry")

    value, ok = irls(design, d, seed, config.scale, config.initial_iterations, config.tolerance)
    stage = "initial"

    if not ok:
        value, ok = irls(
            design,
            d,
            value,
            config.scale,
            config.maximum_iterations - config.initial_iterations,
            config.tolerance,
        )
        ok = ok and supported(design, d - design @ value, value, config)
        stage = "extended"
        if not ok:
            lad = least_absolute(design, d, config.l1_time_limit_s)
            if lad is not None:
                value, ok = irls(
                    design, d, lad, config.scale, config.maximum_iterations, config.tolerance
                )
                ok = ok and supported(design, d - design @ value, value, config)
                stage = "lad_seed"
                if not ok:
                    value = lad
                    ok = supported(design, d - design @ value, value, config)
                    stage = "lad"

    if not ok:
        return VelocityEstimate(None, Status.REJECTED, 0, np.empty(0), "recovery exhausted")

    residual = d - design @ value
    status = Status.MEASURED if stage == "initial" else Status.RECOVERED

    return VelocityEstimate(value, status, int((abs(residual) <= 0.5).sum()), residual, stage)


def spatial_support(
    cloud,
    velocity,
    *,
    forward_axis,
    lateral_axis,
    band=0.5,
    azimuth_deg=10.0,
    range_m=10.0,
    minimum_tile_points=10,
):
    """Mean inlier fraction per occupied tile. Axis mapping must match the sensor."""
    p = cloud.points
    tile = np.column_stack(
        [
            np.floor(np.rad2deg(np.arctan2(p[:, lateral_axis], p[:, forward_axis])) / azimuth_deg),
            np.floor(np.linalg.norm(p, axis=1) / range_m),
        ]
    )
    _, ids = np.unique(tile, axis=0, return_inverse=True)
    counts = np.bincount(ids)
    support = np.bincount(ids, weights=abs(cloud.doppler + cloud.rays @ velocity) <= band)
    occupied = counts >= minimum_tile_points

    return float(np.mean(support[occupied] / counts[occupied])) if occupied.any() else 0.0


def select_spatial(cloud, baseline, seed, config=None, *, forward_axis=2, lateral_axis=0):
    """Retain baseline unless a converged, admissible, distinct candidate wins."""
    config = config or RecoveryConfig()
    value, ok = irls(
        -cloud.rays, cloud.doppler, seed, config.scale, config.maximum_iterations, config.tolerance
    )
    residual = cloud.doppler + cloud.rays @ value
    inliers = abs(residual) <= 0.5
    admissible = (
        ok
        and inliers.mean() >= 0.1
        and np.linalg.norm(value) <= 40
        and np.linalg.matrix_rank(cloud.rays[inliers]) == cloud.points.shape[1]
        and np.linalg.cond(cloud.rays[inliers]) <= 100
    )

    if not admissible or np.linalg.norm(value - baseline.velocity) < 0.5:
        return baseline

    axes = dict(forward_axis=forward_axis, lateral_axis=lateral_axis)

    if spatial_support(cloud, value, **axes) <= spatial_support(cloud, baseline.velocity, **axes):
        return baseline

    return VelocityEstimate(value, Status.RECOVERED, int(inliers.sum()), residual, "spatial")
