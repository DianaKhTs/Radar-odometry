"""Rectangular-ring CA-CFAR, skipped range edges, circular Doppler edges."""
from functools import lru_cache
import math
import numpy as np


@lru_cache(maxsize=128)
def threshold_factor(training_cells: int, looks: int, pfa: float) -> float:
    """
    Input:
        training_cells: ring cell count; looks: independent power looks;
        pfa: nominal per-cell false-alarm probability.

    Invert the Gamma-power ratio survival function by bisection.
    For one look this reduces to N*(pfa**(-1/N)-1).

    Output:
        Multiplicative CA-CFAR threshold factor.
    """
    if not isinstance(looks, int) or not isinstance(training_cells, int) or training_cells <= 0 or looks < 1 or not 0 < pfa < 1:
        raise ValueError("Require positive training cells/looks and 0 < Pfa < 1")
    n, total = training_cells, looks * (training_cells + 1) - 1

    def survival(alpha):
        x = alpha / (n + alpha)
        logs = [math.lgamma(total + 1) - math.lgamma(j + 1) - math.lgamma(total - j + 1)
                + j * math.log(x) + (total - j) * math.log1p(-x) for j in range(looks)]
        maximum = max(logs)
        return math.exp(maximum) * sum(math.exp(v - maximum) for v in logs)

    low, high = 0., 1.
    while survival(high) > pfa:
        high *= 2
    for _ in range(80):
        mid = (low + high) / 2
        if survival(mid) > pfa:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def box_sum(power, radius_range, radius_doppler):
    """
    Input:
        power: map [range, Doppler]; radius_range and radius_doppler:
        half-widths of the rectangular summation region.

    Use a summed-area table with zero padding in range and circular
    padding in Doppler to sum each rectangular neighbourhood.

    Output:
        Array of neighbourhood sums with the input map shape.
    """
    padded = np.pad(power, ((0, 0), (radius_doppler, radius_doppler)), mode="wrap")
    padded = np.pad(padded, ((radius_range, radius_range), (0, 0)))
    integral = np.pad(padded, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    height, width = 2 * radius_range + 1, 2 * radius_doppler + 1
    return integral[height:, width:] - integral[:-height, width:] - integral[height:, :-width] + integral[:-height, :-width]


def ca_cfar_2d(power, *, training=(8, 4), guard=(2, 1), pfa=1e-4,
               looks=8, group_peaks=True):
    """
    Input:
        power: nonnegative linear map [range, Doppler]; training and guard:
        per-side widths; pfa: nominal false-alarm probability; looks: power
        looks; group_peaks: enable 3x3 local-maximum grouping.

    Estimate noise from the outer rectangle minus the complete guard
    rectangle, threshold valid cells, and optionally retain local maxima.
    Skip range edges and wrap Doppler edges. Correlation, windows and
    clutter can invalidate the nominal independent-noise Pfa model.

    Output:
        Tuple of detection mask, noise map, threshold map, valid-cell mask
        and scalar threshold factor; maps match the input shape.
    """
    power = np.asarray(power, dtype=np.float64)
    if power.ndim != 2 or not np.isfinite(power).all() or np.any(power < 0):
        raise ValueError("CFAR requires finite nonnegative linear power [range,Doppler]")
    if any(not isinstance(v, int) or v < 0 for v in (*training, *guard)) or min(training) < 1:
        raise ValueError("Training widths must be positive; guards nonnegative integers")
    gr, gd = guard
    rr, rd = gr + training[0], gd + training[1]
    if 2 * rr + 1 > power.shape[0] or 2 * rd + 1 > power.shape[1]:
        raise ValueError("CFAR stencil exceeds map dimensions")
    count = (2 * rr + 1) * (2 * rd + 1) - (2 * gr + 1) * (2 * gd + 1)
    alpha = threshold_factor(count, looks, pfa)
    noise = np.maximum((box_sum(power, rr, rd) - box_sum(power, gr, gd)) / count, 0)
    valid = np.zeros(power.shape, dtype=bool)
    valid[rr:power.shape[0] - rr] = True
    noise[~valid] = np.nan
    threshold = noise * alpha
    mask = valid & (power > threshold)
    if group_peaks:
        # 3x3 maxima, circular Doppler; retain ties rather than arbitrarily deleting them.
        padded = np.pad(power, ((1, 1), (0, 0)), constant_values=-np.inf)
        peak = np.ones(power.shape, dtype=bool)
        for dr in (-1, 0, 1):
            for dd in (-1, 0, 1):
                peak &= power >= np.roll(padded[1 + dr:1 + dr + power.shape[0]], dd, axis=1)
        mask &= peak
    return mask, noise, threshold, valid, alpha
