"""Decode raw ADC; no filtering, windowing, calibration, or FFT is applied."""
import struct
import numpy as np
from .radar_config import RadarConfig


def decode_adc(values, config: RadarConfig) -> np.ndarray:
    """Return complex64 [loop, TX, RX, sample], matching exporter ros_bridge.py."""
    data = np.asarray(values)
    if data.ndim != 1 or data.size != config.expected_int16:
        raise ValueError(f"Expected {config.expected_int16} int16 values, got {data.shape}")
    if data.dtype.kind != "i" or data.dtype.itemsize != 2:
        raise ValueError("ADC input must contain signed 16-bit integers")
    groups = data.reshape(-1, 8)
    samples = groups[:, :4].astype(np.complex64)
    samples.imag = groups[:, 4:]
    loops, ntx, nrx, nsamples = config.shape
    return samples.reshape(loops, ntx, nsamples, nrx).transpose(0, 1, 3, 2).copy()


def payload_values(payload: bytes, config: RadarConfig) -> np.ndarray:
    """Validate ROS 1 serialization of the custom `int16[] data` message."""
    if len(payload) < 4:
        raise ValueError("Truncated ROS array length")
    count = struct.unpack_from("<I", payload)[0]
    if count != config.expected_int16 or len(payload) != 4 + count * 2:
        raise ValueError(f"Invalid radar payload: count={count}, bytes={len(payload)}")
    return np.frombuffer(payload, dtype="<i2", offset=4, count=count)
