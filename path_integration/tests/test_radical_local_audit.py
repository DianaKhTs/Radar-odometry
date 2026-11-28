"""Small known bags test the bounded index reader without ROS or real huge data."""

import io
import json
import runpy
import struct
import zipfile

import numpy as np
import pytest

api = runpy.run_path("scripts/audit_radical_local.py")


def encode(values):
    return b"".join(
        struct.pack("<I", len(k.encode()) + 1 + len(v)) + k.encode() + b"=" + v
        for k, v in values.items()
    )


def rec(h, data=b""):
    h = encode(h)
    return struct.pack("<I", len(h)) + h + struct.pack("<I", len(data)) + data


def known_bag(path):
    def u(n):
        return struct.pack("<I", n)

    def q(n):
        return struct.pack("<Q", n)

    stamp = struct.pack("<II", 123, 456)

    def header(index):
        return b"#ROSBAG V2.0\n" + rec(
            {"op": b"\x03", "index_pos": q(index), "conn_count": u(1), "chunk_count": u(1)}
        )

    position = len(header(0))
    message = rec({"op": b"\x02", "conn": u(0), "time": stamp}, u(0))
    chunk = rec({"op": b"\x05", "compression": b"none", "size": u(len(message))}, message)
    ind = rec({"op": b"\x04", "conn": u(0), "count": u(1), "ver": u(1)}, stamp + u(0))
    index = position + len(chunk) + len(ind)
    connection = rec(
        {"op": b"\x07", "conn": u(0), "topic": b"/radar_data"},
        encode({"type": b"mmWave/data_frame", "message_definition": b"int16[] data"}),
    )
    info = rec(
        {
            "op": b"\x06",
            "ver": u(1),
            "chunk_pos": q(position),
            "start_time": stamp,
            "end_time": stamp,
            "count": u(1),
        },
        u(0) + u(1),
    )
    path.write_bytes(header(index) + chunk + ind + connection + info)
    return len(header(index))


def test_exact_index_times_and_connection_counts(tmp_path):
    p = tmp_path / "known.bag"
    known_bag(p)
    d, chunks, times = api["bag_index"](p)
    assert d["complete_index"] and d["message_counts"] == {0: 1}
    assert d["connections"][0]["topic"] == "/radar_data"
    assert times["/radar_data"][0][0] == 123000000456 and len(chunks) == 1
    data = p.read_bytes()
    position = data.index(b"index_pos=") + len(b"index_pos=")
    p.write_bytes(data[:position] + bytes(8) + data[position + 8 :])
    with pytest.raises(ValueError, match="overlaps"):
        api["bag_index"](p)


def test_truncated_bag_is_reported_without_repair(tmp_path):
    p = tmp_path / "short.bag"
    end = known_bag(p)
    p.write_bytes(p.read_bytes()[:end])
    before = p.read_bytes()
    d, _, times = api["bag_index"](p)
    assert not d["complete_index"] and not times
    assert p.read_bytes() == before
    with pytest.raises(ValueError, match="Unbounded"):
        api["record"](io.BytesIO(struct.pack("<I", 2**30)))


def test_cloud_timestamp_matching_and_crc(tmp_path):
    p = tmp_path / "cloud.zip"
    buffer = io.BytesIO()
    np.savez(
        buffer,
        timestamp_ns=np.array(42),
        x_m=[1.0, 0.0],
        y_m=[0.0, 2.0],
        range_m=[1.0, 2.0],
        radial_velocity_m_s=[0.0, 0.5],
    )
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("points/frame_000000.npz", buffer.getvalue())
        z.writestr("points/metadata.json", json.dumps({"frames": 1, "points": 2}))
    result = api["archive_audit"](p, [42])
    assert result["all_timestamps_match_july_bag"] and result["all_zip_member_crc_verified"]
    assert result["bad_range_xy_rows"] == 0 and result["zero_doppler_fraction"] == 0.5
