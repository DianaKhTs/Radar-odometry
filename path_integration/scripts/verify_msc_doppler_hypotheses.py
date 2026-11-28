"""Replay hypothesis selection; recompute raw support and inspect reflection subsets."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from scipy.spatial.transform import Rotation

from dsp_project.doppler_hypotheses import (
    cauchy_derivatives,
    hypothesis_evidence,
    select_temporal_hypotheses,
)
from dsp_project.evaluation import evaluate_positions, horizontal_metrics
from dsp_project.mscrad4r import geodetic_enu, load_export
from dsp_project.offline_velocity import integrate_linear, smooth_velocity, timestamp_weights
from dsp_project.pcd import read_pcd
from dsp_project.velocity import fit_robust_velocity

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("experiment", type=Path)
    ap.add_argument("--bridge", type=Path, required=True)
    ap.add_argument("--cascade", type=Path, required=True)
    ap.add_argument("--sequence", type=Path, required=True)
    ap.add_argument("--offline", type=Path, required=True)
    ap.add_argument("--verification-name", default="verification.json")
    args = ap.parse_args()
    root = args.experiment
    r = json.loads((root / "report.json").read_text())
    cfg = r["protocol"]
    previous = json.loads((args.bridge / "report.json").read_text())
    with np.load(root / "candidates.npz") as z:
        t, v, native, ok, bal, cost, cond, frac, target = (
            z[k].copy()
            for k in [
                "time",
                "world",
                "native",
                "valid",
                "balanced",
                "cost",
                "condition",
                "fraction",
                "target",
            ]
        )
    with np.load(args.bridge / "observations.npz") as z:
        a, c = z["integrated_acceleration"], z["confidence"]
    with np.load(args.cascade / "scan_velocities.npz") as z:
        rt = z["radar_time"]
    with np.load(args.cascade / "cascade.npz") as z:
        baseq = z["quaternion_xyzw"]
    ids = np.searchsorted(rt, t)
    with np.load(root / "spatial_support.npz") as z:
        chosen = z["choice"]
        clock = z["time"]
    # Representatives chosen by radar hypotheses alone, not positional error.
    representatives = set()
    for event in previous["cases"]["inertial_bridge"]["intervals"]:
        candidates = np.flatnonzero((t >= event["start"]) & (t <= event["end"]) & (chosen != 0))
        if not len(candidates):
            continue
        separation = np.linalg.norm(
            native[candidates, chosen[candidates]] - native[candidates, 0], axis=1
        )
        representatives.add(int(candidates[np.argmax(separation)]))
    groups = []
    stationary_pairs = []
    fixed_point = []
    raw_checks = 0
    for i in np.flatnonzero(target):
        p = read_pcd(args.sequence / "3_RADAR/PCD" / f"{ids[i]:06d}.pcd")
        xyz = np.column_stack([p[k] for k in "xyz"])
        d = p["doppler"].astype(float)
        for k in np.flatnonzero(ok[i]):
            item = hypothesis_evidence(xyz, d, native[i, k], cfg)
            for key, array in [
                ("fraction", frac),
                ("balanced_fraction", bal),
                ("condition", cond),
                ("cauchy_mean_cost", cost),
            ]:
                np.testing.assert_allclose(item[key], array[i, k], atol=1e-12, rtol=0)
            raw_checks += 1
        if chosen[i] != 0:
            fit, _, _ = fit_robust_velocity(
                xyz,
                d,
                loss_scale=cfg["cauchy_scale_m_s"],
                max_iterations=1,
                tolerance=cfg["tolerance"],
                initial_velocity=native[i, chosen[i]],
            )
            delta = np.linalg.norm(fit.velocity - native[i, chosen[i]])
            assert delta <= 2 * cfg["tolerance"] * (1 + np.linalg.norm(native[i, chosen[i]]))
            fixed_point.append(float(delta))
            pair = []
            for k in [0, chosen[i]]:
                gradient, hessian = cauchy_derivatives(
                    xyz, d, native[i, k], cfg["cauchy_scale_m_s"]
                )
                pair.append(
                    {
                        "gradient_norm": float(np.linalg.norm(gradient)),
                        "minimum_hessian_eigenvalue": float(np.linalg.eigvalsh(hessian)[0]),
                    }
                )
            stationary_pairs.append({"native_scan": int(ids[i]), "solutions": pair})

        if i not in representatives:
            continue
        rays = xyz / np.linalg.norm(xyz, axis=1)[:, None]
        baseline = abs(d + rays @ native[i, 0]) <= cfg["support_band_m_s"]
        alternative = abs(d + rays @ native[i, chosen[i]]) <= cfg["support_band_m_s"]
        exclusive_a = baseline & ~alternative
        exclusive_b = alternative & ~baseline

        def group(mask, xyz=xyz, d=d):
            return {
                "points": int(mask.sum()),
                "median_range_m": float(np.median(np.linalg.norm(xyz[mask], axis=1)))
                if mask.any()
                else None,
                "zero_doppler_fraction": float(np.mean(d[mask] == 0)) if mask.any() else None,
            }

        entry = {
            "native_scan": int(ids[i]),
            "time_after_start_s": float(t[i] - clock[0]),
            "baseline_velocity_radar_m_s": native[i, 0].tolist(),
            "alternative_velocity_radar_m_s": native[i, chosen[i]].tolist(),
            "original_only": group(exclusive_a),
            "alternative_only": group(exclusive_b),
            "shared": group(baseline & alternative),
            "jaccard_support": float(
                np.sum(baseline & alternative) / np.sum(baseline | alternative)
            ),
        }
        groups.append(entry)
        category = np.zeros(len(d), int)
        category[baseline & alternative] = 1
        category[exclusive_a] = 2
        category[exclusive_b] = 3
        fig, ax = plt.subplots(figsize=(7, 5))
        for category_id, label, color in [
            (0, "neither", "lightgray"),
            (1, "both", "green"),
            (2, "original only", "orange"),
            (3, "alternative only", "blue"),
        ]:
            mask = category == category_id
            ax.scatter(xyz[mask, 0], xyz[mask, 2], s=2, c=color, label=label, rasterized=True)
        ax.set(
            xlabel="Radar lateral x (m)",
            ylabel="Radar forward z (m)",
            title=f"Scan {ids[i]}: competing inlier groups; band0.5m/s",
        )
        ax.legend()
        fig.tight_layout()
        fig.savefig(root / f"support_scan_{ids[i]:06d}.png", dpi=150)
        plt.close(fig)
    unary = (
        -2 * np.log(np.maximum(bal, 0.01))
        + cfg["cost_weight"] * cost
        + cfg["geometry_weight"] * np.log(np.maximum(cond, 1))
    )
    unary[~target, 0] = 0
    selection, dp = select_temporal_hypotheses(t, v, ok, unary, a, cfg)
    # Invalid candidates, including failed/duplicate solutions, cannot influence DP.
    poisoned = v.copy()
    poisoned[~ok] = 1e20
    again, _ = select_temporal_hypotheses(t, poisoned, ok, unary, a, cfg)
    np.testing.assert_array_equal(selection, again)
    choices = {
        "control": np.zeros(len(t), int),
        "minimum_cost": np.argmin(np.where(ok, cost, np.inf), axis=1),
        "spatial_support": np.argmax(np.where(ok, bal, -np.inf), axis=1),
        "temporal_spatial": selection,
    }
    sigma = previous["protocol"]["smoothing"]
    profile = 0.3 + 0.7 * (1 - (c[:-1] + c[1:]) / 2)
    tg, fix = load_export(args.sequence / "4_NAVIGATION/RTK_GPS.txt", 6)
    reference = geodetic_enu(fix)
    yaw = json.loads((args.offline / "report.json").read_text())["fixed_scoring_yaw_rad"]
    ir = np.array(previous["calibration"]["T_imu_radar"])
    heights = {}
    for label, choice in choices.items():
        with np.load(root / f"{label}.npz") as z:
            np.testing.assert_array_equal(choice, z["choice"])
            saved = z["velocity"]
            position = z["position"]
        selected = v[np.arange(len(t)), choice]
        smooth, _ = smooth_velocity(
            t,
            selected,
            timestamp_weights(rt)[ids] * c,
            tau_s=0.3,
            order=1,
            loss="huber",
            derivative_scale=(profile / 0.3) ** 2,
            **sigma,
        )
        np.testing.assert_array_equal(smooth, saved)
        np.testing.assert_array_equal(integrate_linear(t, smooth, clock), position)
        metrics, aligned = evaluate_positions(
            clock,
            position,
            Rotation.from_quat(baseq[: len(clock)]),
            tg,
            reference,
            ir[:3, :3] @ [0, 0, 1],
            initial_yaw_rad=yaw,
        )
        metrics.update(horizontal_metrics(aligned))
        for key in ["horizontal_rmse_m", "horizontal_yaw_ate_m", "horizontal_endpoint_m"]:
            np.testing.assert_allclose(
                metrics[key], r["cases"][label]["metrics"][key], rtol=0, atol=1e-12
            )
        heights[label] = float(
            np.sqrt(np.mean((aligned["initial_aligned"][:, 2] - aligned["reference"][:, 2]) ** 2))
        )
    result = {
        "raw_hypotheses_checked": raw_checks,
        "stationarity_comparisons": stationary_pairs,
        "selected_fixed_points_checked": len(fixed_point),
        "maximum_one_step_velocity_change_m_s": max(fixed_point, default=0),
        "replayed_paths_exact": len(choices),
        "invalid_candidate_poison_invariance": True,
        "spatial_equals_temporal_selection": bool(
            np.array_equal(choices["spatial_support"], selection)
        ),
        "height_rms_m": heights,
        "representative_reflection_groups": groups,
    }
    path = root / args.verification_name
    if path.exists():
        raise ValueError("Refusing overwrite")
    path.write_text(json.dumps(result, indent=2) + "\n")
    print("Verified", root, raw_checks, "raw hypotheses", flush=True)


if __name__ == "__main__":
    main()
