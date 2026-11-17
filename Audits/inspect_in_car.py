"""Sparse camera preview and independent IMU/timestamp checks (no odometry)."""
import argparse
import json
from pathlib import Path
import struct
import numpy as np
from PIL import Image, ImageDraw
from rosbags.rosbag1 import Reader


def ros_string(data, offset):
    length = struct.unpack_from("<I", data, offset)[0]
    begin = offset + 4
    return bytes(data[begin:begin + length]).decode(), begin + length


def header(data):
    seq, sec, nsec = struct.unpack_from("<III", data)
    frame, offset = ros_string(data, 12)
    return seq, sec * 1_000_000_000 + nsec, frame, offset


def inspect(bag, output, offsets=(0, 30, 60, 120, 240, 320)):
    output.mkdir(parents=True, exist_ok=False)
    previews, records = [], []
    with Reader(bag) as reader:
        topics = [{"topic": c.topic, "type": c.msgtype, "messages": c.msgcount} for c in reader.connections]
        rgb = [c for c in reader.connections if c.topic == "/camera/color/image_raw"]
        gyro = [c for c in reader.connections if c.topic == "/camera/gyro/sample"]
        accel = [c for c in reader.connections if c.topic == "/camera/accel/sample"]
        if not rgb:
            raise ValueError("Camera topic missing")
        start = reader.start_time
        for seconds in offsets:
            stamp = start + seconds * 1_000_000_000
            item = next(reader.messages(connections=rgb, start=stamp, stop=stamp + 1_000_000_000), None)
            if item is None:
                continue
            _, timestamp, data = item
            seq, sensor_stamp, frame, offset = header(data)
            height, width = struct.unpack_from("<II", data, offset)
            encoding, offset = ros_string(data, offset + 8)
            step, length = struct.unpack_from("<II", data, offset + 1)
            if encoding != "rgb8" or step < width * 3 or length != height * step:
                raise ValueError("Unsupported image layout")
            pixels = np.frombuffer(data, np.uint8, count=length, offset=offset + 9).reshape(height, step)
            pixels = pixels[:, :width * 3].reshape(height, width, 3)
            image = Image.fromarray(pixels).resize((512, 288))
            previews.append((image, f"+{(timestamp-start)/1e9:.2f} s"))
            records.append({"bag_timestamp_ns": timestamp, "sensor_timestamp_ns": sensor_stamp,
                            "seq": seq, "frame_id": frame, "offset_s": (timestamp-start)/1e9})
        # Inspect a selected 10-second interval; no axis/extrinsic assumptions.
        imu = {}
        for name, connections in (("gyro", gyro), ("accel", accel)):
            values, timestamps, frame_ids = [], [], set()
            for _, stamp, data in reader.messages(connections=connections, start=start+30_000_000_000,
                                                 stop=start+40_000_000_000) if connections else ():
                _, _, frame, offset = header(data)
                # Imu: quaternion(32), orientation covariance(72), gyro(24),
                # gyro covariance(72), accelerometer(24), accel covariance(72).
                vector_offset = offset + (104 if name == "gyro" else 200)
                values.append(struct.unpack_from("<3d", data, vector_offset))
                timestamps.append(stamp)
                frame_ids.add(frame)
            if values:
                data = np.asarray(values)
                imu[name] = {"samples": len(values), "frame_ids": sorted(frame_ids),
                             "mean_xyz": data.mean(0).tolist(), "std_xyz": data.std(0).tolist(),
                             "vector_norm_percentiles_5_50_95": np.percentile(np.linalg.norm(data, axis=1), [5,50,95]).tolist(),
                             "max_interval_ns": int(np.diff(timestamps).max())}
        summary = {"bag": str(bag.resolve()), "start_timestamp_ns": start,
                   "duration_s": reader.duration/1e9, "topics": topics,
                   "camera_samples": records, "imu_interval_s": [30,40], "imu": imu,
                   "integrity": "indexed sparse reads only; full-file MD5 not performed"}
    sheet = Image.new("RGB", (1024, max(1, (len(previews) + 1) // 2)*320), "#171c26")
    draw = ImageDraw.Draw(sheet)
    for i, (image, label) in enumerate(previews):
        x, y = (i % 2) * 512, (i // 2) * 320
        sheet.paste(image, (x, y))
        draw.text((x+10, y+294), label, fill="white")
    sheet.save(output / "camera_preview.png")
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bag", type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--offsets", type=float, nargs="+", default=[0,30,60,120,240,320])
    a = p.parse_args()
    inspect(a.bag, a.output, a.offsets)
