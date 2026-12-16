"""Experimental MUSIC and ESPRIT for calibrated uniformly spaced arrays.

Snapshots use the project's [snapshot, TX, RX] channel ordering. The assumed
source count is explicit; neither routine estimates it from the measurements.
"""
import numpy as np

from .mvdr import CovarianceError


def _subspaces(snapshots, source_count):
    x = np.asarray(snapshots, dtype=np.complex128)
    if x.ndim != 3 or not np.isfinite(x).all():
        raise ValueError("Expected finite snapshots [snapshot, TX, RX]")
    k = len(x)
    x = x.reshape(k, -1)
    m = x.shape[1]
    if not isinstance(source_count, int) or not 1 <= source_count < m:
        raise ValueError("Source count must be between 1 and channels - 1")
    if k < m:
        raise CovarianceError(f"Need at least {m} snapshots, got {k}")
    covariance = x.T @ x.conj() / k
    covariance = (covariance + covariance.conj().T) / 2
    if not np.isfinite(covariance).all() or np.trace(covariance).real <= 0:
        raise CovarianceError("Invalid or zero covariance energy")
    values, vectors = np.linalg.eigh(covariance)
    return values, vectors[:, :-source_count], vectors[:, -source_count:]


def music(snapshots, steering, *, source_count=1):
    """Return MUSIC pseudospectrum over steering rows, largest peak first."""
    _, noise, _ = _subspaces(snapshots, source_count)
    a = np.asarray(steering, dtype=np.complex128)
    if a.ndim != 2 or a.shape[1] != noise.shape[0] or not np.isfinite(a).all():
        raise ValueError("Steering matrix must be [angle, channel]")
    denom = np.sum(np.abs(noise.conj().T @ a.T) ** 2, axis=0)
    return 1 / np.maximum(denom, np.finfo(float).tiny)


def esprit(snapshots, positions_m, wavelength_m, *, source_count=1,
           spatial_phase_sign=-1):
    """Return azimuths (degrees) for adjacent overlapping ULA subarrays.

    Requires uniform ordered positions and calibrated channels. A spacing above
    half a wavelength can be spatially ambiguous near endfire. Eigenvalues
    outside the physical angular domain raise
    CovarianceError instead of silently clipping the result.
    """
    _, _, signal = _subspaces(snapshots, source_count)
    pos = np.asarray(positions_m, dtype=float).ravel()
    if (len(pos) != signal.shape[0] or not np.isfinite(pos).all()
            or not np.isfinite(wavelength_m) or wavelength_m <= 0
            or spatial_phase_sign not in (-1, 1)):
        raise ValueError("Invalid array positions, wavelength or phase sign")
    spacing = np.diff(pos)
    if np.any(spacing <= 0) or not np.allclose(spacing, spacing[0], rtol=1e-6, atol=1e-12):
        raise ValueError("ESPRIT requires an ordered uniformly spaced array")
    if spacing[0] > wavelength_m:
        raise ValueError("Array spacing exceeds one wavelength")
    shift, _, rank, _ = np.linalg.lstsq(signal[:-1], signal[1:], rcond=None)
    if rank < source_count:
        raise CovarianceError("Rank-deficient ESPRIT subarray")
    phase = np.angle(np.linalg.eigvals(shift))
    sine = phase * wavelength_m / (spatial_phase_sign * 2 * np.pi * spacing[0])
    if not np.isfinite(sine).all() or np.any(np.abs(sine) > 1 + 1e-9):
        raise CovarianceError("ESPRIT phase lies outside physical angular domain")
    return np.sort(np.rad2deg(np.arcsin(np.clip(sine, -1, 1))))
