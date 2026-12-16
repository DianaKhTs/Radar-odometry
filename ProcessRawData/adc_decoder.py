"""Decode raw ADC samples."""
import struct
import numpy as np
from .radar_config import RadarConfig


def decode_adc(values, config: RadarConfig) -> np.ndarray:
    """
    Input:
        values: flat signed int16 ADC array; config: capture dimensions.

    Validate sample count and dtype, combine real/imaginary RX groups, and
    restore acquisition axes without changing channel order.

    Output:
        Complex64 array [loop, TX, RX, sample].
    """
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


def validate_payload(payload: bytes, config: RadarConfig) -> np.ndarray:
    """
    Input:
        payload: serialized ROS int16[] message; config: expected capture size.

    Validate the array length and byte count, then view the payload as
    little-endian signed 16-bit samples.

    Output:
        One-dimensional NumPy view of the ADC values.
    """
    if len(payload) < 4:
        raise ValueError("Truncated ROS array length")
    count = struct.unpack_from("<I", payload)[0]
    if count != config.expected_int16 or len(payload) != 4 + count * 2:
        raise ValueError(f"Invalid radar payload: count={count}, bytes={len(payload)}")
    return np.frombuffer(payload, dtype="<i2", offset=4, count=count)
