"""Recompute adaptive fits with poisoned missing values and score local outage changes."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from dsp_project.inertial_velocity import gap_smoothing_profile
from dsp_project.mscrad4r import geodetic_enu, load_export
from dsp_project.offline_velocity import integrate_linear, smooth_velocity, timestamp_weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--offline", type=Path, required=True)
    parser.add_argument("--sequence", type=Path, required=True)
    args = parser.parse_args()
    root = args.experiment
    report = json.loads((root / "report.json").read_text())
    old = json.loads((args.offline / "report.json").read_text())
    with np.load(args.offline / "observations.npz") as z:
        rt, y, accepted = z["radar_time"], z["world_velocity"], z["accepted"]
    tg, fix = load_export(args.sequence / "4_NAVIGATION/RTK_GPS.txt", 6)
    ref = geodetic_enu(fix)
    yaw = old["fixed_scoring_yaw_rad"]
    rotation = Rotation.from_rotvec([0, 0, yaw])
    checked = 0
    local = {}
    for name, c in report["cases"].items():
        with np.load(root / f"{name}.npz") as z:
            knots, velocity, t, p = z["knots"], z["velocity"], z["time"], z["position"]
        keep = accepted.copy()
        if c["outage"]:
            o = c["outage"]
            keep &= ~((rt >= o["start"]) & (rt < o["end"]))
        ids = np.searchsorted(rt, knots)
        assert keep[ids].all()
        poisoned = y.copy()
        poisoned[~keep] = 1e12
        tau = 1.0 if c["method"] == "strong" else 0.3
        profile = gap_smoothing_profile(knots, **report["protocol"]["gap_smoothing"])
        settings = old["protocol"]
        recomputed, _ = smooth_velocity(
            knots,
            poisoned[ids],
            timestamp_weights(rt)[ids],
            tau_s=tau,
            order=1,
            loss="huber",
            sigma_m_s=settings["measurement_sigma_m_s"],
            huber_delta=settings["huber_delta"],
            maximum_iterations=settings["maximum_iterations"],
            tolerance_m_s=settings["tolerance_m_s"],
            derivative_scale=(profile / tau) ** 2 if c["method"] == "gap_adaptive" else None,
        )
        np.testing.assert_array_equal(recomputed, velocity)
        np.testing.assert_array_equal(integrate_linear(knots, recomputed, t), p)
        checked += 1
        if c["outage"]:
            start, end = c["outage"]["start"], c["outage"]["end"]
            metrics = {}
            for label, finish in [("outage", end), ("recovery5s", end + 5)]:
                if start < t[0] or finish > t[-1]:
                    metrics[label] = None
                    continue
                clock = np.array([start, finish])
                estimate = np.column_stack([np.interp(clock, t, x) for x in p.T])
                truth = np.column_stack([np.interp(clock, tg, x) for x in ref.T])
                error = rotation.apply(estimate[1] - estimate[0]) - (truth[1] - truth[0])
                metrics[label] = {
                    "xy_displacement_error_m": float(np.linalg.norm(error[:2])),
                    "z_displacement_error_m": float(abs(error[2])),
                }
            local[name] = metrics
    natural = {}
    with np.load(root / "innovations.npz") as z:
        for horizon in report["protocol"]["diagnostic_horizons_s"]:
            start, end = z[f"h{horizon}_start"], z[f"h{horizon}_end"]
            valid = z[f"h{horizon}_test"] & (start > tg[0] + 0.5) & (end < tg[-1] - 0.5)

            def ref_velocity(clock):
                before = np.column_stack([np.interp(clock - 0.25, tg, c) for c in ref.T])
                after = np.column_stack([np.interp(clock + 0.25, tg, c) for c in ref.T])
                return (after - before) / 0.5

            va, vb = ref_velocity(start), ref_velocity(end)
            ids = np.searchsorted(rt, end)
            # Magnitude avoids depending on trajectory heading alignment.
            speed_error = abs(np.linalg.norm(y[ids], axis=1) - np.linalg.norm(vb, axis=1))
            mismatch = speed_error > 3.0
            flag = (
                z[f"h{horizon}_score"]
                > report["diagnostics"][str(horizon)]["engineering_threshold_train_p99"]
            )
            dynamic = (np.linalg.norm((vb - va)[:, :2], axis=1) / (end - start) > 1.0) & ~mismatch
            natural[str(horizon)] = {
                "reference_speed_mismatch_threshold_m_s": 3.0,
                "reference_chord_s": 0.5,
                "valid_test_pairs": int(valid.sum()),
                "flagged": int((valid & flag).sum()),
                "speed_mismatch_pairs": int((valid & mismatch).sum()),
                "flagged_speed_mismatch_pairs": int((valid & mismatch & flag).sum()),
                "dynamic_nonmismatch_pairs": int((valid & dynamic).sum()),
                "flagged_dynamic_nonmismatch_pairs": int((valid & dynamic & flag).sum()),
                "warning": "Raw RTK speed/acceleration proxies; failure source is not certified",
            }
    result = {
        "recomputed_fit_and_path_count": checked,
        "poisoned_missing_value_replay_exact": True,
        "local_outage_metrics": local,
        "natural_failure_proxies": natural,
    }
    destination = root / "verification.json"
    if destination.exists():
        raise ValueError("Refusing overwrite")
    destination.write_text(json.dumps(result, indent=2) + "\n")
    print("Verified", checked, "fits/paths; saved local outage and recovery metrics", flush=True)


if __name__ == "__main__":
    main()
