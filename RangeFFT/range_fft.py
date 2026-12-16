"""Range FFT along fast time, preserving loop, TX, RX and channel phases."""
import numpy as np

SPEED_OF_LIGHT_M_S = 299792458.0


def window_coefficients(samples: int, window: str) -> np.ndarray:
    """
    Input:
        samples: window length, at least two; window: none, hann or hamming.

    Construct rectangular or symmetric taper coefficients.

    Output:
        Float64 coefficient array [samples].
    """
    if samples < 2:
        raise ValueError("Require at least two ADC samples")
    if window == "none":
        return np.ones(samples, dtype=np.float64)
    if window == "hann":
        return np.hanning(samples)  # Symmetric, as in OpenRadar utils.windowing.
    if window == "hamming":
        return np.hamming(samples)
    raise ValueError(f"Unsupported window: {window}")


def compute_range_fft(adc: np.ndarray, *, n_fft: int | None = None, window: str = "none",
                      remove_sample_mean: bool = False) -> np.ndarray:
    """
    Input:
        adc: complex array [loop, TX, RX, sample]; n_fft: optional padded
        FFT length; window: taper; remove_sample_mean: fast-time mean removal.

    Optionally subtract each chirp/channel mean, apply the window and
    compute the forward FFT along fast time without normalization.

    Output:
        Complex64 array [loop, TX, RX, range_bin], unshifted.
    """
    data = np.asarray(adc)
    if data.ndim != 4 or min(data.shape) < 1 or not np.iscomplexobj(data):
        raise ValueError("Expected complex ADC array [loop, TX, RX, sample]")
    if not np.isfinite(data).all():
        raise ValueError("ADC contains NaN or infinity")
    samples = data.shape[-1]
    n_fft = samples if n_fft is None else n_fft
    if not isinstance(n_fft, int) or n_fft < samples:
        raise ValueError("n_fft must be an integer >= ADC sample count (no truncation)")
    coefficients = window_coefficients(samples, window)
    if remove_sample_mean:
        data = data - data.mean(axis=-1, keepdims=True)
    return np.fft.fft(data * coefficients, n=n_fft, axis=-1).astype(np.complex64)


def range_axes(samples: int, n_fft: int, sample_rate_hz: float, slope_hz_per_s: float) -> dict:
    """
    Input:
        samples: acquired sample count; n_fft: FFT length; sample_rate_hz
        and slope_hz_per_s: positive waveform parameters.

    Map all complex-1x FFT bins to unsigned beat frequency and range,
    and calculate signed frequencies, spacing and nominal resolution.
    Range uses c*k*fs/(2*slope*n_fft); motion bias is not corrected.

    Output:
        Dictionary of range/frequency arrays and scalar range scales.
    """
    if samples < 2 or n_fft < samples:
        raise ValueError("Require n_fft >= samples >= 2")
    if not np.isfinite([sample_rate_hz, slope_hz_per_s]).all() or min(sample_rate_hz, slope_hz_per_s) <= 0:
        raise ValueError("Require finite positive sampling rate and chirp slope")
    beat_hz = np.arange(n_fft, dtype=np.float64) * sample_rate_hz / n_fft
    return {
        "range_m": SPEED_OF_LIGHT_M_S * beat_hz / (2 * slope_hz_per_s),
        "beat_frequency_hz": beat_hz,
        "signed_fft_frequency_hz": np.fft.fftfreq(n_fft, d=1 / sample_rate_hz),
        "range_bin_spacing_m": SPEED_OF_LIGHT_M_S * sample_rate_hz / (2 * slope_hz_per_s * n_fft),
        "nominal_unwindowed_resolution_m": SPEED_OF_LIGHT_M_S * sample_rate_hz / (2 * slope_hz_per_s * samples),
        "sampled_range_period_m": SPEED_OF_LIGHT_M_S * sample_rate_hz / (2 * slope_hz_per_s),
    }
