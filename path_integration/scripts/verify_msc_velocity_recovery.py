"""Independent metric, age support, selection and unchanged-output checks."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from dsp_project.audit import sha256
from dsp_project.evaluation import evaluate_positions, horizontal_metrics
from dsp_project.mscrad4r import geodetic_enu, load_export, load_raw_imu
from dsp_project.velocity_recovery import continuous_support


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("study", type=Path)
    ap.add_argument("sequence", type=Path)
    ap.add_argument("--audit", type=Path, required=True)
    ap.add_argument("--output", type=Path, help="Fresh receipt path")
    args = ap.parse_args()
    d = json.loads((args.study / "report.json").read_text())
    tg, fix = load_export(args.sequence / "4_NAVIGATION/RTK_GPS.txt", 6)
    ref = geodetic_enu(fix)
    ti, _, g = load_raw_imu(args.sequence / "4_NAVIGATION/IMU.txt")
    ir = np.array(d["calibration"]["T_imu_radar"])
    forward = ir[:3, :3] @ [0, 0, 1]
    with (args.audit / "velocity_audit.csv").open() as f:
        old = list(csv.DictReader(f))
    raw = np.array([[float(r[k]) for k in ["vx", "vy", "vz"]] for r in old])
    good = np.array([r["converged"] == "True" for r in old])
    check = {
        "source_sha256": sha256(Path(__file__)),
        "metric_recomputations": 0,
        "unchanged_converged_scans_per_method": {},
        "cases": {},
        "recovery_speed_proxies": {},
        "velocity_jump_diagnostics": {},
    }
    with np.load(args.study / "scan_velocities.npz") as scans:
        rt = scans["radar_time"]
        raw, good = raw[: len(rt)], good[: len(rt)]
        imu = ti[(ti >= d["initialization"]["end_unix_s"]) & (ti <= rt[-1])]
        common = None
        omega = np.column_stack([np.interp(rt, ti, col) for col in g.T])
        reference_v = np.column_stack(
            [(np.interp(rt + 1, tg, col) - np.interp(rt - 1, tg, col)) / 2 for col in ref.T]
        )
        reference_speed = np.linalg.norm(reference_v, axis=1)
        for name, c in d["cases"].items():
            mask = scans[f"{name}_accepted"]
            v = scans[f"{name}_velocity"]
            np.testing.assert_array_equal(v[good], raw[good])
            assert mask[good].all()
            assert np.isfinite(v[mask]).all() and np.isnan(v[~mask]).all()
            check["unchanged_converged_scans_per_method"][name] = int(good.sum())
            age, stop = continuous_support(imu, rt, mask, 0.6)
            assert c["continuous_fraction"] == stop / len(imu)
            with np.load(args.study / f"{name}.npz") as z:
                t, p, r = z["time"], z["position"], Rotation.from_quat(z["quaternion_xyzw"])
                np.testing.assert_array_equal(t, imu[:stop])
                np.testing.assert_array_equal(age[:stop], z["radar_age"])
            for label, selection in [
                ("native", np.ones(len(t), bool)),
                ("common", t <= d["common_end_unix_s"]),
            ]:
                m, a = evaluate_positions(
                    t[selection], p[selection], r[selection], tg, ref, forward
                )
                m.update(horizontal_metrics(a))
                e = a["initial_aligned"] - a["reference"]
                m["height_rmse_m"] = float(np.sqrt(np.mean(e[:, 2] ** 2)))
                assert m == c["metrics"][label], (name, label)
                if label == "common":
                    if common is not None:
                        np.testing.assert_array_equal(common, a["time"])
                    common = a["time"]
                check["metric_recomputations"] += 1
            check["cases"][name] = {
                "age_and_permanent_stop_verified": True,
                "original_prefix_bitwise_equal": c.get("original_prefix_bitwise_equal", False),
            }
            jumps = np.linalg.norm(np.diff(v[mask], axis=0), axis=1)
            gaps = np.diff(rt[mask])
            check["velocity_jump_diagnostics"][name] = {
                "native_velocity_step_p50_p95_p99_max_m_s": np.percentile(
                    jumps, [50, 95, 99, 100]
                ).tolist(),
                "sample_gap_at_max_step_s": float(gaps[np.argmax(jumps)]),
                "note": (
                    "Native radar-frame differences include turns and acceleration; "
                    "diagnostic only, no physical acceleration gate."
                ),
            }
            recovered = mask & ~good
            if recovered.any():
                vi = v[recovered] @ ir[:3, :3].T - np.cross(omega[recovered], ir[:3, 3])
                oldvi = raw[recovered] @ ir[:3, :3].T - np.cross(omega[recovered], ir[:3, 3])
                delta = np.linalg.norm(vi, axis=1) - reference_speed[recovered]
                olddelta = np.linalg.norm(oldvi, axis=1) - reference_speed[recovered]
                check["recovery_speed_proxies"][name] = {
                    "count": int(recovered.sum()),
                    "new_scalar_speed_rmse_m_s": float(np.sqrt(np.mean(delta**2))),
                    "old_scalar_speed_rmse_same_scans_m_s": float(np.sqrt(np.mean(olddelta**2))),
                    "limitation": (
                        "2-s RTK chord, unknown antenna lever/attitude; scalar speed "
                        "agreement not vector ego-motion truth. Different methods recover "
                        "different subsets."
                    ),
                }
    path = args.output or args.study / "verification.json"
    if path.exists():
        raise ValueError("Fresh verification receipt required")
    path.write_text(json.dumps(check, indent=2, allow_nan=False) + "\n")
    print(json.dumps(check, indent=2))


if __name__ == "__main__":
    main()
