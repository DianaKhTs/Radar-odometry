"""Strict scalar PCD readers; PCL binary and field-major LZF layouts."""

import struct
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


def _decompress_lzf(data: bytes, expected: int) -> bytes:
    """Decode bounded LZF literals/back-references, including overlapping copies."""
    out = bytearray()
    i = 0
    try:
        while i < len(data):
            control = data[i]
            i += 1
            if control < 32:
                length = control + 1
                if i + length > len(data):
                    raise ValueError("Truncated LZF literal")
                out.extend(data[i : i + length])
                i += length
            else:
                length = control >> 5
                distance = (control & 31) << 8
                if length == 7:
                    length += data[i]
                    i += 1
                distance += data[i] + 1
                i += 1
                if distance > len(out):
                    raise ValueError("Invalid LZF back-reference")
                length += 2
                if len(out) + length > expected:
                    raise ValueError("LZF output exceeds declared size")
                for _ in range(length):
                    out.append(out[-distance])
            if len(out) > expected:
                raise ValueError("LZF output exceeds declared size")
    except IndexError as e:
        raise ValueError("Truncated LZF back-reference") from e
    if len(out) != expected:
        raise ValueError("LZF output length mismatch")
    return bytes(out)


def read_pcd(path: Path) -> NDArray:
    """Read binary or LZF-compressed scalar PCD, preserving names and dtypes.

    The published radar exports use little-endian scalar fields. Unsupported
    formats fail explicitly instead of guessing or silently truncating data.
    """
    with path.open("rb") as stream:
        header = {}
        for _ in range(100):
            line = stream.readline()
            if not line:
                raise ValueError(f"Missing PCD DATA header: {path}")
            tokens = line.decode("ascii").strip().split()
            if not tokens or tokens[0].startswith("#"):
                continue
            header[tokens[0]] = tokens[1:]
            if tokens[0] == "DATA":
                break
        if header.get("DATA") not in (["binary"], ["binary_compressed"]):
            raise ValueError(f"Only binary/binary_compressed PCD is supported: {path}")
        names = header["FIELDS"]
        sizes = list(map(int, header["SIZE"]))
        types = header["TYPE"]
        counts = list(map(int, header.get("COUNT", ["1"] * len(names))))
        if not len(names) == len(sizes) == len(types) == len(counts):
            raise ValueError("Inconsistent PCD field definitions")
        if len(set(names)) != len(names) or any(c != 1 for c in counts):
            raise ValueError("PCD requires unique scalar fields")
        kinds = {"F": "f", "U": "u", "I": "i"}
        dtype = np.dtype(
            [(n, f"<{kinds[t]}{s}") for n, t, s in zip(names, types, sizes, strict=True)]
        )
        count = int(header["POINTS"][0])
        if count < 0 or count != int(header["WIDTH"][0]) * int(header["HEIGHT"][0]):
            raise ValueError("Invalid PCD point count")
        payload = stream.read()
        expected = count * dtype.itemsize
        if expected > 256 * 1024**2:
            raise ValueError("PCD exceeds 256 MiB per-scan decompression limit")
        if header["DATA"] == ["binary_compressed"]:
            if len(payload) < 8:
                raise ValueError("Truncated compressed PCD payload")
            compressed, uncompressed = struct.unpack_from("<II", payload)
            if compressed != len(payload) - 8 or uncompressed != expected:
                raise ValueError("Compressed PCD payload length mismatch")
            raw = _decompress_lzf(payload[8:], expected)
            cloud = np.empty(count, dtype=dtype)
            offset = 0
            for name in names:
                field_dtype = dtype.fields[name][0]
                cloud[name] = np.frombuffer(raw, dtype=field_dtype, count=count, offset=offset)
                offset += count * field_dtype.itemsize
            return cloud
        if len(payload) != expected:
            raise ValueError(f"PCD payload length mismatch: {path}")
        return np.frombuffer(payload, dtype=dtype)
