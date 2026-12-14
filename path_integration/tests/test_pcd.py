import struct

import numpy as np
from numpy.testing import assert_array_equal

from radar_odometry.pcd import _decompress_lzf, read_pcd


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


def test_lzf_overlapping_short_and_extended_references():
    assert _decompress_lzf(b"\x00a\x20\x00", 4) == b"aaaa"
    assert _decompress_lzf(b"\x00b\xe0\x03\x00", 13) == b"b" * 13
