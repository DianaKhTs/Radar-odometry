"""Bounded ROS1 index/ZIP audit and optional same-filesystem organization.

No ROS runtime, pickle loading, raw image unpacking or full huge-bag checksum.
Bag fingerprints cover headers/index, not every payload byte. Archives retain
all original files compressed; safe per-frame NPZ inspection avoids duplication.
"""

import argparse
import hashlib
import io
import json
import re
import struct
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np


def fields(data):
    out = {}
    i = 0
    while i < len(data):
        if i + 4 > len(data):
            raise ValueError("Truncated ROS field size")
        n = struct.unpack_from("<I", data, i)[0]
        i += 4
        if n < 2 or i + n > len(data):
            raise ValueError("Invalid ROS field")
        key, value = data[i : i + n].split(b"=", 1)
        out[key.decode()] = value
        i += n
    return out


def record(stream):
    begin = stream.tell()
    raw = stream.read(4)
    if not raw:
        return None
    if len(raw) != 4:
        raise ValueError("Truncated record length")
    length = struct.unpack("<I", raw)[0]
    if length > 1024 * 1024:
        raise ValueError("Unbounded ROS header")
    h = fields(stream.read(length))
    raw = stream.read(4)
    if len(raw) != 4:
        raise ValueError("Truncated record data length")
    return begin, h, struct.unpack("<I", raw)[0]


def integer(data):
    return int.from_bytes(data, "little")


def stamp(data):
    sec, nsec = struct.unpack("<II", data)
    if nsec >= 10**9:
        raise ValueError("Invalid ROS nanoseconds")
    return sec * 10**9 + nsec


def digest_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(8 * 1024 * 1024):
            h.update(block)
    return h.hexdigest()


def bag_index(path):
    size = path.stat().st_size
    with path.open("rb") as f:
        if f.read(13) != b"#ROSBAG V2.0\n":
            raise ValueError("Not ROS1 V2 bag")
        _, header, n = record(f)
        header_end = f.tell() + n
        index = integer(header["index_pos"])
        info = {
            "bytes": size,
            "index_offset": index,
            "declared_connections": integer(header["conn_count"]),
            "declared_chunks": integer(header["chunk_count"]),
            "complete_index": False,
            "fingerprint_scope": "SHA256(first1MiB + last1MiB); NOT a full-payload checksum",
        }
        f.seek(0)
        head = f.read(min(size, 1024**2))
        f.seek(max(0, size - 1024**2))
        tail = f.read(1024**2)
        info["edge_sha256"] = hashlib.sha256(head + tail).hexdigest()
        if index >= size:
            info["incomplete_reason"] = "Header index offset lies beyond EOF; original not repaired"
            return info, [], {}
        if index < header_end:
            raise ValueError("Index overlaps bag header")
        if size - index > 64 * 1024**2:
            raise ValueError("Index exceeds bounded64MiB audit")
        f.seek(index)
        index_bytes = f.read()
        info["index_sha256"] = hashlib.sha256(index_bytes).hexdigest()
        f.seek(index)
        connections = []
        chunks = []
        counts = Counter()
        while r := record(f):
            _, h, n = r
            if f.tell() + n > size:
                raise ValueError("Index record extends beyond EOF")
            if h["op"] == b"\x07":
                values = fields(f.read(n))
                connections.append(
                    {
                        "conn": integer(h["conn"]),
                        "topic": h["topic"].decode(),
                        "metadata": {k: v.decode(errors="replace") for k, v in values.items()},
                    }
                )
            elif h["op"] == b"\x06":
                data = f.read(n)
                count = integer(h["count"])
                if len(data) != count * 8:
                    raise ValueError("Chunk count payload mismatch")
                for cid, num in struct.iter_unpack("<II", data):
                    counts[cid] += num
                chunks.append(
                    {
                        "offset": integer(h["chunk_pos"]),
                        "start_ns": stamp(h["start_time"]),
                        "end_ns": stamp(h["end_time"]),
                    }
                )
            else:
                raise ValueError("Unexpected bag index operation")
        if (
            len(connections) != info["declared_connections"]
            or len(chunks) != info["declared_chunks"]
        ):
            raise ValueError("Incomplete bag index")
        info.update(
            complete_index=True,
            connections=connections,
            message_counts=dict(counts),
            first_record_ns=min(c["start_ns"] for c in chunks),
            last_record_ns=max(c["end_ns"] for c in chunks),
        )
        topic = {c["conn"]: c["topic"] for c in connections}
        times = {c["topic"]: [] for c in connections}
        for chunk in chunks:
            f.seek(chunk["offset"])
            _, h, n = record(f)
            if h["op"] != b"\x05" or f.tell() + n > index:
                raise ValueError("Invalid chunk extent")
            # Seeking over compressed payload reads no camera or ADC arrays.
            f.seek(n, 1)
            while f.tell() < index:
                pos = f.tell()
                r = record(f)
                if r is None:
                    raise ValueError("Missing chunk index")
                _, h, n = r
                if h["op"] != b"\x04":
                    f.seek(pos)
                    break
                data = f.read(n)
                cid = integer(h["conn"])
                cnt = integer(h["count"])
                if len(data) != cnt * 12:
                    raise ValueError("Message index length mismatch")
                for sec, ns, offset in struct.iter_unpack("<III", data):
                    times[topic[cid]].append((sec * 10**9 + ns, chunk["offset"], offset))
        for c in connections:
            rows = times[c["topic"]]
            rows.sort()
            if len(rows) != counts[c["conn"]]:
                raise ValueError("Connection/index count mismatch")
        info["topic_timing"] = {
            k: {
                "count": len(v),
                "first_ns": v[0][0],
                "last_ns": v[-1][0],
                "min_median_max_dt_s": np.percentile(
                    np.diff([x[0] for x in v]) * 1e-9, [0, 50, 100]
                ).tolist()
                if len(v) > 1
                else None,
                "non_increasing_record_times": int(np.sum(np.diff([x[0] for x in v]) <= 0)),
            }
            for k, v in times.items()
        }
    return info, chunks, times


def archive_audit(path, radar_stamps):
    report = {"bytes": path.stat().st_size, "sha256": digest_file(path)}
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        for n in names:
            p = Path(n)
            if p.is_absolute() or ".." in p.parts:
                raise ValueError("Unsafe archive path")
        metadata_name = next(n for n in names if n.endswith("/metadata.json"))
        meta = json.loads(z.read(metadata_name))
        frames = sorted(n for n in names if re.search(r"/frame_\d+\.npz$", n))
        timestamps = []
        zero = 0
        count = 0
        bounds = []
        bad_geometry = 0
        for j, n in enumerate(frames):
            if int(Path(n).stem.split("_")[1]) != j:
                raise ValueError("Frame index gap")
            with np.load(io.BytesIO(z.read(n)), allow_pickle=False) as a:
                ts = a["timestamp_ns"].item()
                x, y, r, v = a["x_m"], a["y_m"], a["range_m"], a["radial_velocity_m_s"]
                if (
                    any(k.shape != x.shape for k in [y, r, v])
                    or not np.isfinite(np.r_[x, y, r, v]).all()
                ):
                    raise ValueError("Invalid essential cloud fields")
                bad_geometry += int(np.sum(abs(np.hypot(x, y) - r) > 1e-8))
                count += len(x)
                zero += int((v == 0).sum())
                timestamps.append(ts)
                if j in [0, len(frames) - 1]:
                    bounds.append(
                        {"name": n, "timestamp_ns": ts, "points": len(x), "keys": a.files}
                    )
        expected = np.array(radar_stamps, dtype=np.int64)
        actual = np.array(timestamps, dtype=np.int64)
        matches = len(actual) == len(expected) and np.array_equal(actual, expected)
        report.update(
            frame_count=len(frames),
            points=count,
            zero_doppler_fraction=zero / count,
            zero_elevation_assumed=True,
            bad_range_xy_rows=bad_geometry,
            first_timestamp_ns=int(actual[0]),
            last_timestamp_ns=int(actual[-1]),
            all_timestamps_match_july_bag=bool(matches),
            schema_samples=bounds,
            metadata=meta,
            uncompressed_bytes=sum(x.file_size for x in z.infolist()),
            entries=len(names),
        )
        if count != meta["points"] or len(frames) != meta["frames"]:
            raise ValueError("Export count mismatch")
        print("Cloud schema/timestamps verified", path.name, flush=True)
        bad = z.testzip()
        if bad:
            raise ValueError(f"ZIP CRC failed {bad}")
        report["all_zip_member_crc_verified"] = True
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bags", type=Path, nargs="+", required=True)
    ap.add_argument("--archives", type=Path, nargs="+", required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument(
        "--organize",
        action="store_true",
        help="Move originals within filesystem, never overwrite/extract",
    )
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "report.json").exists():
        raise FileExistsError("Use a fresh audit output directory")
    report = {
        "bags": {},
        "archives": {},
        "moves": [],
        "scope": (
            "Read-only metadata and all cloud frame/CRC audit; "
            "no full huge-bag payload validation; archives kept compressed"
        ),
        "previous_acquisition_budget_gib": 40,
        "budget_note": (
            "User-supplied bags alone exceed historical40GiB scope. "
            "No copies/extraction/download; original files retained."
        ),
    }
    july_times = None
    for p in args.bags:
        info, _, times = bag_index(p)
        report["bags"][p.name] = info
        (args.output / (p.name + ".json")).write_text(json.dumps(info, indent=2) + "\n")
        if p.name == "2020-07-24-16-13-46.bag":
            july_times = [v[0] for v in times["/radar_data"]]
        print("Bag metadata/index verified", p.name, info["complete_index"], flush=True)
    if july_times is None:
        raise ValueError("July source bag required for source matching")
    for p in args.archives:
        report["archives"][p.name] = archive_audit(p, july_times)
        (args.output / "audit_checkpoint.json").write_text(json.dumps(report, indent=2) + "\n")
    if args.organize:
        targets = {}
        for p in args.bags:
            folder = (
                Path("data/raw/radical/bags")
                if report["bags"][p.name]["complete_index"]
                else Path("data/raw/unclassified/incomplete")
            )
            targets[p] = folder / p.name
        for p in args.archives:
            if not report["archives"][p.name]["all_timestamps_match_july_bag"]:
                raise ValueError("Cannot organize unmatched cloud as July data")
            targets[p] = Path("data/processed/radical/2020-07-24-16-13-46/team_exports") / p.name
        for target in targets.values():
            if target.exists():
                raise FileExistsError(target)
        for source, target in targets.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            before = source.stat()
            if before.st_dev != target.parent.stat().st_dev:
                raise ValueError("Only atomic same-filesystem moves authorized")
            source.rename(target)
            after = target.stat()
            if (before.st_ino, before.st_size, before.st_dev) != (
                after.st_ino,
                after.st_size,
                after.st_dev,
            ):
                raise ValueError("Identity changed during move")
            report["moves"].append(
                {
                    "from": str(source),
                    "to": str(target),
                    "bytes": after.st_size,
                    "inode_preserved": True,
                }
            )
    report["complete"] = True
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Audit/organization complete", flush=True)


if __name__ == "__main__":
    main()
