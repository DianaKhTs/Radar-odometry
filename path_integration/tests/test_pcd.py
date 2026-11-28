import struct

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from dsp_project.pcd import _decompress_lzf, read_pcd


def test_compressed_scalar_fields_are_field_major(tmp_path):
    # Literal LZF stream, float + uint16 fields, deliberately different byte widths.
    x = np.array([1.25, -2.5], dtype="<f4")
    flags = np.array([2, 513], dtype="<u2")
    raw = x.tobytes() + flags.tobytes()
    packed = bytes([len(raw) - 1]) + raw
    header = (
        b"FIELDS x flags\nSIZE 4 2\nTYPE F U\nCOUNT 1 1\n"
        b"WIDTH 2\nHEIGHT 1\nPOINTS 2\nDATA binary_compressed\n"
    )
    path = tmp_path / "cloud.pcd"
    path.write_bytes(header + struct.pack("<II", len(packed), len(raw)) + packed)
    cloud = read_pcd(path)
    assert_array_equal(cloud["x"], x)
    assert_array_equal(cloud["flags"], flags)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="payload"):
        read_pcd(path)


def test_lzf_overlapping_short_and_extended_references():
    assert _decompress_lzf(b"\x00a\x20\x00", 4) == b"aaaa"
    assert _decompress_lzf(b"\x00b\xe0\x03\x00", 13) == b"b" * 13


@pytest.mark.parametrize(
    "data,size", [(b"\x01a", 2), (b"\x20\x00", 3), (b"\xe0", 9), (b"\x00a", 2), (b"\x00a", 0)]
)
def test_invalid_lzf_fails_explicitly(data, size):
    with pytest.raises(ValueError):
        _decompress_lzf(data, size)
