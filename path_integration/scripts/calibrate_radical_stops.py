"""Screen July RaDICaL stop candidates and estimate stationary IMU offsets."""

import argparse
import io
import json
import subprocess
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from dsp_project.audit import sha256
from dsp_project.planar_velocity import fit_planar_velocity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    files = sorted(Path(".").glob("in_car_all_hann-*.zip"))
    if len(files) != 6:
        raise ValueError("Expected the six full-drive Hann archives")
    cfg_path = Path("configs/radical_planar_feasibility.json")
    cfg = json.loads(cfg_path.read_text())
    imu_path = Path("results/20261117-radical-planar-02/imu.npz")
    with np.load(imu_path) as z:
        imu = {k: z[k] for k in z.files}
    names = {}
    for p in files:
        with ZipFile(p) as z:
            for n in z.namelist():
                if "/points_capon/frame_" in n and n.endswith(".npz") and "(" not in n:
                    index = int(Path(n).stem[6:])
                    if index in names:
                        raise ValueError("Duplicate frame")
                    names[index] = (p, n)
    if set(names) != set(range(10030)):
        raise ValueError("Incomplete full-drive Capon archive")
    time_ns = np.empty(10030, np.int64)
    velocity = np.full((10030, 2), np.nan)
    zero_fraction = np.full(10030, np.nan)
    with __import__("contextlib").ExitStack() as stack:
        archives = {p: stack.enter_context(ZipFile(p)) for p in files}
        for i in range(10030):
            p, n = names[i]
            with np.load(io.BytesIO(archives[p].read(n)), allow_pickle=False) as z:
                time_ns[i] = z["timestamp_ns"]
                keep = (z["range_m"] >= cfg["minimum_range_m"]) & ~z["angle_at_search_edge"]
                theta = np.deg2rad(z["azimuth_deg"][keep])
                d = z["radial_velocity_m_s"][keep]
                if len(d) < cfg["minimum_points"]:
                    continue
                zero_fraction[i] = np.mean(d == 0)
                try:
                    fit = fit_planar_velocity(
                        theta,
                        d,
                        method="ransac",
                        scale=cfg["consensus_threshold_m_s"],
                        trials=cfg["ransac_trials"],
                        rng=np.random.default_rng(cfg["seed"] + i),
                    )
                except ValueError:
                    continue
                inliers = np.abs(fit.residuals) <= cfg["consensus_threshold_m_s"]
                if (
                    fit.condition <= cfg["maximum_condition"]
                    and inliers.sum() >= cfg["minimum_points"]
                ):
                    velocity[i] = fit.velocity
    if np.any(np.diff(time_ns) <= 0):
        raise ValueError("Nonmonotonic radar clock")
    t = (time_ns - time_ns[0]) * 1e-9
    speed = np.linalg.norm(velocity, axis=1)
    candidates = []
    # Non-overlapping one-second blocks provide an interpretable low-motion screen.
    for sec in range(int(t[-1])):
        mask = (t >= sec) & (t < sec + 1)
        valid = mask & np.isfinite(speed)
        gtime = (imu["gyro_ns"] - time_ns[0]) * 1e-9
        atime = (imu["accel_ns"] - time_ns[0]) * 1e-9
        g = imu["gyro"][(gtime >= sec) & (gtime < sec + 1)]
        a = imu["accel"][(atime >= sec) & (atime < sec + 1)]
        if valid.sum() < 20 or len(g) < 100 or len(a) < 100:
            continue
        if (
            np.quantile(speed[valid], 0.9) <= 0.24
            and np.linalg.norm(g.mean(axis=0)) <= 0.015
            and 9 <= np.linalg.norm(a.mean(axis=0)) <= 11
        ):
            candidates.append(sec)
    groups = []
    for x in candidates:
        if not groups or x != groups[-1][-1] + 1:
            groups.append([x])
        else:
            groups[-1].append(x)
    intervals = []
    for group in groups:
        if len(group) < 3:
            continue
        lo, hi = group[0], group[-1] + 1
        g = imu["gyro"][(gtime >= lo) & (gtime < hi)]
        a = imu["accel"][(atime >= lo) & (atime < hi)]
        sm = (t >= lo) & (t < hi) & np.isfinite(speed)
        blocks = np.array(
            [imu["gyro"][(gtime >= sec) & (gtime < sec + 1)].mean(axis=0) for sec in group]
        )
        intervals.append(
            {
                "start_s": lo,
                "end_s": hi,
                "duration_s": hi - lo,
                "gyro_bias_rad_s": g.mean(axis=0).tolist(),
                "gyro_one_second_mean_std_rad_s": blocks.std(axis=0).tolist(),
                "specific_force_mean_m_s2": a.mean(axis=0).tolist(),
                "specific_force_magnitude_m_s2": float(np.linalg.norm(a.mean(axis=0))),
                "radar_speed_p50_p90_m_s": np.quantile(speed[sm], [0.5, 0.9]).tolist(),
                "radar_fit_fraction": float(sm.sum() / ((t >= lo) & (t < hi)).sum()),
                "zero_doppler_median_fraction": float(np.nanmedian(zero_fraction[sm])),
            }
        )
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        args.output / "radar.npz", time_ns=time_ns, velocity=velocity, zero_fraction=zero_fraction
    )
    report = {
        "description": (
            "Candidate stationary intervals using Capon RANSAC and one-second IMU means; "
            "no independent ground truth."
        ),
        "screen": {
            "minimum_seconds": 3,
            "radar_speed_p90_max_m_s": 0.24,
            "gyro_mean_norm_max_rad_s": 0.015,
            "force_norm_m_s2": [9, 11],
        },
        "intervals": intervals,
        "gyro_sample_units": "rad/s in raw gyro optical axes",
        "accel_sample_units": "m/s^2 in raw accel axes",
        "limitations": (
            "Stationarity is provisional. Gyro and accelerometer axes have distinct frame IDs. "
            "A single stop cannot separate gravity direction from accelerometer bias. "
            "No extrinsics, Doppler scale, latency, or absolute yaw are estimated."
        ),
        "source_sha256": {str(p): sha256(p) for p in [*files, imu_path, cfg_path, Path(__file__)]},
        "revision": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        or None,
        "working_tree_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"])),
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
