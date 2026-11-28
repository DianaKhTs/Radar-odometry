"""Replay saved stop experiments using independent propagation/integration identities."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from dsp_project.audit import sha256
from dsp_project.mscrad4r import load_raw_imu
from dsp_project.offline_velocity import integrate_linear, smooth_velocity, timestamp_weights
from dsp_project.stop_validation import first_stop_estimate, stop_windows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = json.loads((args.output / "report.json").read_text())
    cfg = report["protocol"]
    for group in ["source_sha256", "saved_sources_sha256"]:
        for name, digest in report[group].items():
            assert sha256(Path(name)) == digest, name
    seq = "LOOP_A0" if "loop" in args.output.name else "URBAN_A0"
    tag = "loop" if seq == "LOOP_A0" else "urban"
    ti, accel, gyro = load_raw_imu(Path("data/raw/mscrad4r") / seq / "4_NAVIGATION/IMU.txt")
    with np.load(f"results/20261117-msc-recovery-{tag}-01/scan_velocities.npz") as z:
        rt, rv, accepted = z["radar_time"], z["cascade_velocity"], z["cascade_accepted"]
    with np.load(f"results/20261117-msc-hypothesis-{tag}-01/candidates.npz") as z:
        native, knots = z["native"], z["time"]
    with np.load(f"results/20261117-msc-hypothesis-{tag}-01/spatial_support.npz") as z:
        choice, oldp = z["choice"], z["position"]
    native = native[np.arange(len(knots)), choice]
    with np.load(f"results/20261117-msc-bridge-{tag}-01/observations.npz") as z:
        confidence = z["confidence"]
    previous = json.loads(Path(f"results/20261117-msc-bridge-{tag}-01/report.json").read_text())
    ir = np.array(report["calibration"]["T_imu_radar"])
    with np.load(args.output / "control.npz") as z:
        t = z["time"]
        base = z["quaternion_xyzw"]
        np.testing.assert_allclose(z["position"], oldp, atol=1e-10, rtol=0)
    ix = np.searchsorted(ti, t)
    np.testing.assert_array_equal(ti[ix], t)
    rr = rt[accepted]
    omega = np.column_stack([np.interp(rr, ti, row) for row in gyro.T])
    body = rv[accepted] @ ir[:3, :3].T - np.cross(omega, ir[:3, 3])
    windows = stop_windows(ti, accel, gyro, rr, body, t[0], cfg["detection"])
    estimate = first_stop_estimate(ti, accel, gyro, windows, cfg)
    assert estimate == report["estimate"]
    if estimate:
        # Replay at the first IMU-clock decision after confirmation.
        # No later values or timestamps may be available.
        im, rm = ti <= report["activation"], rr <= report["activation"]
        w = stop_windows(ti[im], accel[im], gyro[im], rr[rm], body[rm], t[0], cfg["detection"])
        assert first_stop_estimate(ti[im], accel[im], gyro[im], w, cfg) == estimate
    verification = {"causal_fit_replay": True, "cases": {}}
    for method, case in report["cases"].items():
        with np.load(args.output / f"{method}.npz") as z:
            q = Rotation.from_quat(z["quaternion_xyzw"])
            correction = case["correction"]
            bias = np.array(correction.get("bias_rad_s", [0, 0, 0]))
            early = t < report["activation"]
            if correction["applied"]:
                np.testing.assert_array_equal(z["quaternion_xyzw"][early], base[early])
            rate = gyro[ix].copy()
            rate[~early] -= bias
            expected = (rate[1:] + rate[:-1]) / 2 * np.diff(t)[:, None]
            actual = (q[:-1].inv() * q[1:]).as_rotvec()
            intervals = early[1:] == early[:-1]
            np.testing.assert_allclose(actual[intervals], expected[intervals], atol=3e-12, rtol=0)
            valid = (knots >= t[0]) & (knots <= t[-1])
            # Exclude interpolation across the deliberately instantaneous tilt update.
            before = np.searchsorted(t, knots, side="right") - 1
            before = np.clip(before, 0, len(t) - 2)
            valid &= early[before] == early[before + 1]
            k = knots[valid]
            orientations = Slerp(t - t[0], q)(k - t[0])
            omega = np.column_stack([np.interp(k, ti, row) for row in gyro.T])
            omega -= np.where((k >= report["activation"])[:, None], bias, 0)
            raw = orientations.apply(native[valid] @ ir[:3, :3].T - np.cross(omega, ir[:3, 3]))
            np.testing.assert_allclose(raw, z["radar_world_raw"][valid], atol=2e-10, rtol=0)
            weights = timestamp_weights(rt)[np.searchsorted(rt, knots)] * confidence
            profile = 0.3 + 0.7 * (1 - (confidence[:-1] + confidence[1:]) / 2)
            velocity, _ = smooth_velocity(
                knots,
                z["radar_world_raw"],
                weights,
                tau_s=0.3,
                order=1,
                loss="huber",
                derivative_scale=(profile / 0.3) ** 2,
                **previous["protocol"]["smoothing"],
            )
            np.testing.assert_allclose(velocity, z["velocity"], atol=1e-12, rtol=0)
            np.testing.assert_allclose(
                integrate_linear(knots, velocity, t), z["position"], atol=1e-10, rtol=0
            )
            ht = z["height_time"]
            hix = np.searchsorted(t, ht)
            force = q[hix].apply(accel[ix[hix]])[:, 2] - cfg["gravity_m_s2"]
            radial = (
                np.zeros(3)
                if estimate is None
                else np.array(estimate["effective_radial_accel_offset_m_s2"])
            )
            adjusted = force - q[hix].apply(radial)[:, 2]
            dt = np.diff(ht)
            for label, acceleration, initial in [
                ("accel_raw", force, case["primary_initial_vertical_velocity_m_s"]),
                ("accel_radial", adjusted, case["primary_initial_vertical_velocity_m_s"]),
                (
                    "accel_radial_radar_v0",
                    adjusted,
                    case["causal_radar_initial_vertical_velocity_m_s"],
                ),
                ("accel_radial_zero_v0", adjusted, 0.0),
            ]:
                dv = dt * (acceleration[:-1] + acceleration[1:]) / 2
                v = np.r_[initial, initial + np.cumsum(dv)]
                # Exact interval polynomial for piecewise linear acceleration.
                dh = v[:-1] * dt + dt**2 * (2 * acceleration[:-1] + acceleration[1:]) / 6
                height = np.r_[0, np.cumsum(dh)]
                np.testing.assert_allclose(v, z["vz_" + label], atol=1e-9, rtol=0)
                np.testing.assert_allclose(height, z["height_" + label], atol=1e-7, rtol=0)
            verification["cases"][method] = {
                "rotation_increments": True,
                "native_projection_scans": int(valid.sum()),
                "smoother_and_path": True,
                "independent_acceleration_polynomial": True,
            }
    verification["source_sha256"] = {str(Path(__file__)): sha256(Path(__file__))}
    (args.output / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    (args.output / "verification_source.py").write_text(Path(__file__).read_text())
    print(args.output, "verified", len(verification["cases"]), "cases")


if __name__ == "__main__":
    main()
