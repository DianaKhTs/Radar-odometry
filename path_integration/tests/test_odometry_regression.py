"""Full recording comparisons with the reviewed presentation."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from msc_reference import geodetic_enu, load_calibration
from recordings import baseline_available, capon_frames, radical_rotations

from radar_odometry import (
    Calibration,
    DopplerContinuity,
    ImuSample,
    Initialization,
    load_pcd,
    reconstruct_offline,
)

pytestmark = pytest.mark.regression


def stamps(rows):
    return rows[:, 1].astype(np.int64) * 10**9 + rows[:, 2].astype(np.int64)


@pytest.mark.parametrize(
    "drive,start,end,count,length,rms,endpoint",
    [
        ("URBAN_A0", 1680408823.295185, 1680408913.389573, 902, 772.783433, 2.531002, 4.309607),
        ("LOOP_A0", 1688636493.898668, 1688636828.574233, 3348, 2460.502453, 11.408690, 4.413085),
        ("LOOP_B0", 1688636930.076885, 1688637141.35528, 2114, 2129.778778, 11.111237, 16.247303),
    ],
)
def test_msc(root, drive, start, end, count, length, rms, endpoint):
    folder = root / "data/raw/mscrad4r" / drive
    ir = load_calibration(next(folder.glob("5_CALIBRATION_*")))
    cal = Calibration(ir[:3, :3], ir[:3, 3])
    raw = np.loadtxt(folder / "4_NAVIGATION/IMU.txt")
    times = stamps(raw)
    imu = (ImuSample(t, row[6:9], row[3:6]) for t, row in zip(times, raw, strict=True))
    radar = folder / "3_RADAR"
    scans = stamps(np.loadtxt(radar / "timestamp_radar.txt"))
    frames = (
        load_pcd(radar / f"PCD/{i:06d}.pcd", t)
        for i, t in enumerate(scans)
        if times[0] <= t <= times[-1]
    )

    manifest = json.loads(Path(__file__).with_name("upstream_manifest.json").read_text())
    startup = manifest["msc_initialization"]
    initial = startup[drive]
    initialization = Initialization(
        initial["timestamp_ns"],
        np.array(initial["orientation_xyzw"]),
        np.array(startup["gyro_bias"]),
    )
    states = reconstruct_offline(
        imu,
        frames,
        cal,
        initialization=initialization,
        bias_activation_ns=initial.get("bias_activation_ns"),
    )

    # Reference enters only after replay. Microsecond allowance for published epoch rounding.
    rtk = np.loadtxt(folder / "4_NAVIGATION/RTK_GPS.txt")
    t, fix = stamps(rtk) * 1e-9, rtk[:, 3:]
    mask = (t >= start - 1e-6) & (t <= end + 1e-6)
    t = t[mask]
    assert len(t) == count
    assert t[-1] - t[0] == pytest.approx(end - start, abs=2e-6)
    ref = geodetic_enu(fix)[mask, :2]
    assert np.linalg.norm(np.diff(ref, axis=0), axis=1).sum() == pytest.approx(length, abs=0.01)
    clock = np.array([s.timestamp_ns for s in states]) * 1e-9
    assert len(clock) and clock[0] <= t[0] and clock[-1] >= t[-1]
    xy = np.array([s.position[:2] for s in states])
    p = np.column_stack([np.interp(t, clock, c) for c in xy.T])
    p -= p[0]
    ref -= ref[0]
    early = t - t[0] <= 2.0
    u, _, vt = np.linalg.svd(p[early].T @ ref[early])
    rotation = u @ np.diag([1, np.linalg.det(u @ vt)]) @ vt
    error = np.linalg.norm(p @ rotation - ref, axis=1)
    # One centimetre is the published reporting resolution.
    np.testing.assert_allclose(
        [np.sqrt(np.mean(error**2)), error[-1]], [rms, endpoint], rtol=0, atol=0.01
    )


def test_radical(root, record_property):
    limit = 15.362666013601777
    solver = DopplerContinuity()
    rotations = radical_rotations(root)
    times = []
    speeds = []
    shared = []
    fallback = 0
    for i, cloud in enumerate(capon_frames(root)):
        times.append(cloud.timestamp_ns)
        fit = solver.estimate(cloud, rotations[i])
        speeds.append(np.nan if fit.velocity is None else np.linalg.norm(fit.velocity))
        shared.append(all(baseline_available(cloud, i, m) for m in ("ransac", "cauchy")))
        fallback += fit.status.value == "predicted"
    record_property("fallback_frames", fallback)
    groups = {}
    with (root / "communication/radical_helper_data/radar_aligned_camera_velocity.csv").open() as f:
        for i, (t, row) in enumerate(zip(times, csv.DictReader(f), strict=True)):
            assert t == int(row["radar_timestamp_ns"])
            if row["camera_valid"] == "True":
                a, b = int(row["camera_interval_start_ns"]), int(row["camera_interval_end_ns"])
                groups.setdefault((a, b), []).append(
                    (abs(2 * t - a - b), i, float(row["camera_speed_m_s"]))
                )
    pairs = [min(group) for group in groups.values()]
    eligible = [(i, s) for _, i, s in pairs if s < limit]
    available = [(i, s) for i, s in eligible if np.isfinite(speeds[i])]
    errors = [abs(speeds[i] - s) for i, s in available if shared[i]]
    assert (len(eligible), len(available), len(errors)) == (1488, 1486, 1367)
    assert np.mean(errors) == pytest.approx(0.719836326362858, abs=0.0005)
