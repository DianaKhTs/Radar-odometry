"""Loaded Capon spectrum with explicit same-range, sub-CPI training snapshots."""
import numpy as np
from RangeFFT.range_fft import window_coefficients
from .beamforming import compensate_tx


class CovarianceError(ValueError):
    """Training data cannot support the requested Capon estimate."""


def reconstruct_slow_time(cube, loops):
    """
    Input:
        cube: shifted complex Doppler cube [range, Doppler, TX, RX];
        loops: acquired loop count before FFT padding.

    Undo the Doppler shift and FFT, then trim padded loops. Retain the
    applied window and mean removal; do not amplify noise by dewindowing.

    Output:
        Complex slow-time array [range, loop, TX, RX].
    """
    cube = np.asarray(cube)
    if cube.ndim != 4 or not np.iscomplexobj(cube) or not np.isfinite(cube).all() or not 1 <= loops <= cube.shape[1]:
        raise ValueError("Invalid complex Doppler cube or loop count")
    return np.fft.ifft(np.fft.ifftshift(cube, axes=1), axis=1)[:, :loops]


def training_snapshots(slow_time, frequency_hz, interval_s, tx_offsets_s,
                       correction, *, block_length=4, window="none"):
    """
    Input:
        slow_time: complex array [loop, TX, RX]; frequency_hz: target
        Doppler; interval_s: same-TX interval; tx_offsets_s: TX timing;
        correction: channel corrections [TX, RX]; block_length: loops per
        block; window: taper already applied to the input.

    Demodulate the target frequency, average disjoint loop blocks with
    window-sum normalization, then correct channel and TX timing phases.

    Output:
        Tuple of snapshots [snapshot, TX, RX] and conservative effective
        snapshot count; temporal independence is not established.
    """
    data = np.asarray(slow_time)
    if data.ndim != 3 or not np.iscomplexobj(data) or not np.isfinite(data).all():
        raise ValueError("Require finite complex [loop,TX,RX] training data")
    loops = data.shape[0]
    if not isinstance(block_length, int) or block_length < 1 or loops % block_length:
        raise ValueError("Block length must be positive and divide the loop count")
    if not np.isfinite([frequency_hz, interval_s]).all() or interval_s <= 0:
        raise ValueError("Invalid training frequency or interval")
    correction = np.asarray(correction)
    if correction.shape != data.shape[1:] or not np.isfinite(correction).all():
        raise ValueError("Invalid complex channel correction shape")
    weights = window_coefficients(loops, window).reshape(-1, block_length)
    sums = weights.sum(1)
    variances = np.sum(weights**2, axis=1) / np.maximum(sums**2, np.finfo(float).tiny)
    keep = sums > np.finfo(float).eps * loops
    if not keep.any():
        raise CovarianceError("No nonzero training blocks")
    demodulated = data * np.exp(-2j*np.pi*frequency_hz*interval_s*np.arange(loops))[:, None, None]
    snapshots = demodulated.reshape(-1, block_length, *data.shape[1:]).sum(1)[keep] / sums[keep, None, None]
    snapshots *= correction
    snapshots = compensate_tx(snapshots, np.full(len(snapshots), frequency_hz), tx_offsets_s)
    v = variances[keep]
    effective = min(float(len(v)), float(v.sum()**2 / np.sum(v**2)))
    return snapshots, effective


def capon(snapshots, steering, *, diagonal_loading=.01, max_condition=1e8,
          effective_snapshots=None):
    """
    Input:
        snapshots: complex training array [snapshot, TX, RX]; steering:
        array [angle, channel]; diagonal_loading:

    Estimate R=mean(x*x^H) without temporal mean subtraction, add
    loading*trace(R)/M to its diagonal, and solve with Cholesky for
    P(theta)=1/(a^H*R_loaded^-1*a). Require at least M effective
    snapshots

    Output:
        Tuple of angle spectrum [angle] and covariance diagnostics.
    """
    x, a = np.asarray(snapshots, np.complex128), np.asarray(steering, np.complex128)
    if x.ndim != 3 or a.ndim != 2 or a.shape[0] < 1 or a.shape[1] != x.shape[1]*x.shape[2]:
        raise ValueError("Invalid Capon snapshot/steering dimensions")
    if not np.isfinite(x).all() or not np.isfinite(a).all():
        raise ValueError("Nonfinite Capon input")
    if not np.isfinite([diagonal_loading, max_condition]).all() or diagonal_loading <= 0 or max_condition <= 1:
        raise ValueError("Require positive relative loading and max_condition > 1")
    k, m = x.shape[0], a.shape[1]
    effective = float(k) if effective_snapshots is None else float(effective_snapshots)
    if k < m or not np.isfinite(effective) or effective < m or effective > k + 1e-8:
        raise CovarianceError(f"Insufficient training snapshots: {k}, effective={effective:.3g}, channels={m}")
    x = x.reshape(k, m)
    covariance = x.T @ x.conj() / k
    covariance = (covariance + covariance.conj().T) / 2
    energy = float(np.trace(covariance).real / m)
    if not np.isfinite(energy) or energy <= 0:
        raise CovarianceError("Zero or nonfinite training energy")
    eigenvalues = np.linalg.eigvalsh(covariance)
    rank = int(np.count_nonzero(eigenvalues > eigenvalues[-1] * m * np.finfo(float).eps))
    raw_condition = float(eigenvalues[-1]/eigenvalues[0]) if eigenvalues[0] > 0 else np.inf
    loading = diagonal_loading * energy
    loaded = covariance + loading * np.eye(m)
    eig_loaded = np.linalg.eigvalsh(loaded)
    condition = float(eig_loaded[-1]/eig_loaded[0]) if eig_loaded[0] > 0 else np.inf
    if not np.isfinite(condition) or condition > max_condition:
        raise CovarianceError(f"Loaded covariance condition {condition:.3g} exceeds limit")
    try:
        chol = np.linalg.cholesky(loaded)
        whitened = np.linalg.solve(chol, a.T)
    except np.linalg.LinAlgError as exc:
        raise CovarianceError("Covariance solve failed") from exc
    denominator = np.sum(abs(whitened)**2, axis=0)
    if not np.isfinite(denominator).all() or np.any(denominator <= 0):
        raise CovarianceError("Invalid Capon denominator")
    return 1 / denominator, {"snapshot_count": k, "effective_snapshot_count": effective,
                            "covariance_rank": rank, "raw_condition": raw_condition,
                            "loaded_condition": condition, "absolute_loading": loading}
