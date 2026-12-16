import numpy as np
from RangeFFT.range_fft import window_coefficients, SPEED_OF_LIGHT_M_S


def doppler_axes(config: dict, n_fft: int) -> dict:
    """
    Input:
        config: acquisition metadata; n_fft: slow-time FFT length.

    Use same-TX timing and the sampled-ramp midpoint carrier to derive
    shifted Doppler frequencies, velocity bins and ambiguity limits.

    Output:
        Dictionary of Doppler/velocity arrays and scalar timing/scale values.
    """
    loops = int(config["loops"])
    if n_fft < loops or loops < 2:
        raise ValueError("Require Doppler FFT length >= loops >= 2")
    interval = float(config["same_tx_interval_s"])
    # RF frequency at the midpoint of the sampled ramp, including ADC start.
    carrier = float(config["start_frequency_hz"]) + float(config["slope_hz_per_s"]) * (
        float(config["adc_start_s"]) + float(config["adc_samples"]) / (2 * float(config["sample_rate_hz"])))
    if not np.isfinite([interval, carrier]).all() or min(interval, carrier) <= 0:
        raise ValueError("Invalid timing or carrier")
    wavelength = SPEED_OF_LIGHT_M_S / carrier
    frequency = np.fft.fftshift(np.fft.fftfreq(n_fft, d=interval))
    return {"doppler_frequency_hz": frequency,
            "fft_velocity_m_s": frequency * wavelength / 2,
            "same_tx_interval_s": interval, "carrier_frequency_hz": carrier,
            "wavelength_m": wavelength,
            "velocity_bin_spacing_m_s": wavelength / (2 * interval * n_fft),
            "nominal_unwindowed_velocity_resolution_m_s": wavelength / (2 * interval * loops),
            "max_unambiguous_speed_m_s": wavelength / (4 * interval)}


def compute_doppler(range_cube, *, n_fft=None, window="none", remove_clutter=False):
    """
    Input:
        range_cube: complex array [loop, TX, RX, range]; n_fft: optional
        padded length; window: taper; remove_clutter: slow-time mean removal.

    Optionally subtract the slow-time mean, window loops, compute and
    shift the Doppler FFT, and sum linear power across TX/RX channels.

    Output:
        Tuple of complex64 cube [range, Doppler, TX, RX] and float64
        power map [range, Doppler].
    """
    data = np.asarray(range_cube)
    if data.ndim != 4 or min(data.shape) < 1 or not np.iscomplexobj(data) or not np.isfinite(data).all():
        raise ValueError("Require finite complex [loop,TX,RX,range] cube")
    loops = data.shape[0]
    n_fft = loops if n_fft is None else n_fft
    if not isinstance(n_fft, int) or n_fft < loops:
        raise ValueError("Doppler FFT length must be integer >= loops")
    if remove_clutter:
        data = data - data.mean(axis=0, keepdims=True)
    weighted = data * window_coefficients(loops, window)[:, None, None, None]
    cube = np.fft.fftshift(np.fft.fft(weighted, n=n_fft, axis=0), axes=0)
    cube = cube.transpose(3, 0, 1, 2).astype(np.complex64)
    power = np.sum(np.abs(cube.astype(np.complex128)) ** 2, axis=(2, 3))
    return cube, power
