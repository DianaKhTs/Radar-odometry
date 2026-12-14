"""Read trusted scalar binary and PCL binary-compressed radar PCD files."""

import struct
from pathlib import Path

import numpy as np


def _decompress_lzf(data: bytes, expected: int) -> bytes:
    """PCL field-major LZF, including overlapping back references."""
    out = bytearray()
    offset = 0

    while len(out) < expected:
        control = data[offset]
        offset += 1
        if control < 32:
            length = control + 1
            out.extend(data[offset : offset + length])
            offset += length
        else:
            length = control >> 5
            distance = (control & 31) << 8
            if length == 7:
                length += data[offset]
                offset += 1
            distance += data[offset] + 1
            offset += 1
            for _ in range(length + 2):
                out.append(out[-distance])

    return bytes(out)


def read_pcd(path: Path) -> np.ndarray:
    """Preserve named scalar fields and their dtypes. Assume a valid PCD header."""
    with Path(path).open("rb") as stream:
        header = {}
        for line in stream:
            tokens = line.decode("ascii").strip().split()
            if not tokens or tokens[0].startswith("#"):
                continue
            header[tokens[0]] = tokens[1:]
            if tokens[0] == "DATA":
                break
        kinds = {"F": "f", "U": "u", "I": "i"}
        dtype = np.dtype(
            [
                (name, f"<{kinds[kind]}{size}")
                for name, kind, size in zip(
                    header["FIELDS"], header["TYPE"], header["SIZE"], strict=True
                )
            ]
        )
        count = int(header["POINTS"][0])
        payload = stream.read()

    if header["DATA"] == ["binary"]:
        return np.frombuffer(payload, dtype=dtype, count=count)

    _, expected = struct.unpack_from("<II", payload)
    raw = _decompress_lzf(payload[8:], expected)
    cloud = np.empty(count, dtype=dtype)
    offset = 0

    for name in dtype.names:
        field_dtype = dtype.fields[name][0]
        cloud[name] = np.frombuffer(raw, dtype=field_dtype, count=count, offset=offset)
        offset += count * field_dtype.itemsize

    return cloud
