"""Array geometry, TX phase compensation and planar coordinate helpers."""
import json
from pathlib import Path
import numpy as np
from RangeFFT.range_fft import SPEED_OF_LIGHT_M_S


def load_array(path: Path, cfg: dict, wavelength_m: float):
    """
    Input:
        path: array-model JSON; cfg: acquisition metadata; wavelength_m:
        processing wavelength in metres.

    Validate TX/RX ordering, nominal antenna geometry and nonzero
    complex corrections; convert fixed design spacings to metres.

    Output:
        Tuple of model dictionary, positions [TX, RX] in metres, and
        complex channel corrections [TX, RX].
    """
    model = json.loads(path.read_text())
    if tuple(model["tx_ids"]) != tuple(cfg["tx_ids"]) or tuple(model["rx_ids"]) != tuple(cfg["rx_ids"]):
        raise ValueError("Array TX/RX IDs do not match capture order")
    shape = (len(cfg["tx_ids"]), len(cfg["rx_ids"]))
    positions = np.asarray(model["virtual_lateral_positions_design_wavelengths"], float)
    real, imag = np.asarray(model["correction_real"], float), np.asarray(model["correction_imag"], float)
    if positions.shape != shape or real.shape != shape or imag.shape != shape:
        raise ValueError("Array positions and complex corrections must match [TX,RX]")
    if not np.isfinite([positions, real, imag]).all() or np.any(np.abs(real + 1j * imag) == 0):
        raise ValueError("Require finite positions and finite nonzero corrections")
    design_frequency = float(model["design_frequency_hz"])
    if not np.isfinite(design_frequency) or design_frequency <= 0 or wavelength_m <= 0:
        raise ValueError("Invalid design frequency or processing wavelength")
    if model["spatial_phase_sign"] not in (-1, 1):
        raise ValueError("spatial_phase_sign must be +/-1")
    # Physical spacing is fixed; do not rescale hardware dimensions with carrier.
    positions_m = positions * SPEED_OF_LIGHT_M_S / design_frequency
    return model, positions_m, real + 1j * imag


def compensate_tx(samples, doppler_hz, tx_offsets_s):
    """
    Input:
        samples: complex array [detection, TX, RX]; doppler_hz: frequency
        per detection; tx_offsets_s: timing offset per TX.

    Remove exp(+j*2*pi*fD*TX_offset) for the forward slow-time FFT.
    Frequencies must include the assumed Doppler ambiguity order.

    Output:
        Compensated complex array with the same shape as samples.
    """
    samples = np.asarray(samples)
    frequency, offsets = np.asarray(doppler_hz, float), np.asarray(tx_offsets_s, float)
    if samples.ndim != 3 or frequency.shape != (samples.shape[0],) or offsets.shape != (samples.shape[1],):
        raise ValueError("Inconsistent detection/TX shapes")
    if not np.isfinite(samples).all() or not np.isfinite(frequency).all() or not np.isfinite(offsets).all():
        raise ValueError("Nonfinite TX-compensation input")
    return samples * np.exp(-2j * np.pi * frequency[:, None, None] * offsets[None, :, None])


def steering_vectors(angles_deg, positions_m, wavelength_m, spatial_phase_sign=-1):
    """
    Input:
        angles_deg: azimuth grid; positions_m: virtual antenna positions;
        wavelength_m: processing wavelength; spatial_phase_sign: +1 or -1.

    Construct far-field, zero-elevation steering phases for each angle
    and flattened virtual channel.

    Output:
        Complex array [angle, virtual_channel].
    """
    angles = np.asarray(angles_deg, float)
    positions = np.asarray(positions_m, float).ravel()
    if (angles.ndim != 1 or not angles.size or not np.isfinite(angles).all()
            or np.any(np.abs(angles) >= 90) or not np.isfinite(positions).all()
            or not np.isfinite(wavelength_m) or wavelength_m <= 0 or spatial_phase_sign not in (-1, 1)):
        raise ValueError("Invalid steering geometry, wavelength, sign or angles (require -90<theta<90)")
    return np.exp(spatial_phase_sign * 2j * np.pi * np.sin(np.deg2rad(angles))[:, None]
                  * positions[None, :] / wavelength_m)


def polar_to_xy(range_m, azimuth_deg):
    angle = np.deg2rad(azimuth_deg)
    return np.asarray(range_m) * np.cos(angle), np.asarray(range_m) * np.sin(angle)
