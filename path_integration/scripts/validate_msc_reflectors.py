"""Validate supplied camera/radar extrinsics against original reflector annotations.

The source set was used for calibration: it is not independent physical sensor
truth. Model, pixel-origin and held-capture sensitivities are reported explicitly.
"""

import argparse
import ast
import json
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
import numpy as np
from scipy.optimize import least_squares

from dsp_project.audit import sha256
from dsp_project.mscrad4r import load_calibration
from dsp_project.radar_calibration import corrected_transform, project_reflectors

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("--sequence", type=Path, default=Path("data/raw/mscrad4r/URBAN_A0"))
    ap.add_argument(
        "--driving-study", type=Path, default=Path("results/20261116-msc-calibration-01")
    )
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    xyz = []
    uv = []
    groups = []
    files = [
        args.source / "camchain-imucam.yaml",
        args.source / "RADAR_RESULTS.txt",
        args.source / "IMU_RESULTS.txt",
    ]
    for i in range(1, 16):
        p = args.source / f"PCD{i:03d}.xyz"
        q = args.source / f"IMG{i:03d}.xyz"
        x = np.loadtxt(p, ndmin=2)
        y = np.loadtxt(q, ndmin=2)
        if (
            x.shape != (3, 3)
            or y.shape != (3, 2)
            or not np.isfinite(np.r_[x.ravel(), y.ravel()]).all()
        ):
            raise ValueError(f"Unexpected reflector format in capture {i}")
        xyz.extend(x)
        uv.extend(y)
        groups.extend([i] * 3)
        files.extend([p, q])
    xyz = np.array(xyz)
    uv = np.array(uv)
    groups = np.array(groups)
    ir, cal = load_calibration(args.sequence / "5_CALIBRATION_URBAN")
    camera_radar = np.array(cal["T_camera0_radar"])
    camera_imu = np.array(cal["T_camera0_imu"])
    text = (args.source / "camchain-imucam.yaml").read_text().split("cam1:")[0]
    k = np.fromstring(re.search(r"intrinsics: \[([^]]+)\]", text).group(1), sep=",")
    d = np.fromstring(re.search(r"distortion_coeffs: \[([^]]+)\]", text).group(1), sep=",")
    rows = re.search(r"T_cam_imu:\n(.*?)  camera_model:", text, re.S).group(1)
    high = np.array([ast.literal_eval(line.strip()[2:]) for line in rows.strip().splitlines()])
    args.output.mkdir(parents=True, exist_ok=False)
    source = [
        Path(__file__),
        Path("src/dsp_project/radar_calibration.py"),
        Path("src/dsp_project/mscrad4r.py"),
        Path("uv.lock"),
    ]
    with ZipFile(args.output / "source_snapshot.zip", "x", compression=ZIP_DEFLATED) as z:
        for p in source:
            z.write(p, str(p))
    report = {
        "input_sha256": {str(p): sha256(p) for p in files},
        "source_sha256": {str(p): sha256(p) for p in source},
        "captures": 15,
        "pairs": len(xyz),
        "intrinsics": k.tolist(),
        "distortion": d.tolist(),
        "high_precision_camera_imu_max_difference": float(abs(high - camera_imu).max()),
        "centered_radar_point_singular_values": np.linalg.svd(
            xyz - xyz.mean(axis=0), compute_uv=False
        ).tolist(),
        "coordinate_status": (
            "Native optical radar XYZ; manual pixel-origin/rectification "
            "conventions not independently specified"
        ),
        "validation_status": (
            "Original calibration observations; "
            "not independent acquisition or in-drive mounting truth"
        ),
        "models": {},
        "driving_spatial_candidates": {},
    }

    def score(transform, dist, mask, origin=0.0):
        error = project_reflectors(xyz[mask], transform, k, dist) - (uv[mask] + origin)
        norms = np.linalg.norm(error, axis=1)
        return {
            "points": int(mask.sum()),
            "point_rmse_px": float(np.sqrt(np.mean(norms**2))),
            "point_p50_p95_max_px": np.percentile(norms, [50, 95, 100]).tolist(),
            "component_mean_px": error.mean(axis=0).tolist(),
        }

    def fit(mask, dist):
        def residual(x):
            tr = corrected_transform(camera_radar, x[:3], x[3:])
            return (project_reflectors(xyz[mask], tr, k, dist) - uv[mask]).ravel()

        bound = np.r_[np.full(3, np.deg2rad(5)), np.full(3, 0.5)]
        result = least_squares(
            residual,
            np.zeros(6),
            bounds=(-bound, bound),
            x_scale=[0.01] * 3 + [0.1] * 3,
            loss="soft_l1",
            f_scale=2.0,
            max_nfev=200,
        )
        transform = corrected_transform(camera_radar, result.x[:3], result.x[3:])
        return {
            "success": bool(result.success),
            "bound_hit": bool(np.any(abs(result.x) > 0.99 * bound)),
            "rotation_delta_camera_deg": np.rad2deg(result.x[:3]).tolist(),
            "translation_delta_camera_m": result.x[3:].tolist(),
            "camera_from_radar": transform.tolist(),
            "fit": score(transform, dist, mask),
            "check": score(transform, dist, ~mask) if (~mask).any() else None,
        }

    all_points = np.ones(len(xyz), bool)
    for name, dist in [("undistorted", None), ("raw_radtan", d)]:
        model = {
            "nominal": score(camera_radar, dist, all_points),
            "pixel_origin_sensitivity": {
                str(o): score(camera_radar, dist, all_points, o) for o in [-1.0, 0.0, 1.0]
            },
            "refit_all": fit(all_points, dist),
            "cross_capture": [],
        }
        for lo, hi in [(1, 3), (4, 6), (7, 9), (10, 12), (13, 15)]:
            mask = ~((groups >= lo) & (groups <= hi))
            result = fit(mask, dist)
            result["held_captures"] = [lo, hi]
            model["cross_capture"].append(result)
        report["models"][name] = model
    driving = json.loads((args.driving_study / "report.json").read_text())
    report["driving_report_sha256"] = sha256(args.driving_study / "report.json")
    for name, c in driving["fits"].items():
        candidate = corrected_transform(
            ir, np.array(c["rotation_delta_imu_rad"]), np.array(c["lever_delta_imu_m"])
        )
        cr = camera_imu @ candidate
        report["driving_spatial_candidates"][name] = {
            "undistorted": score(cr, None, all_points),
            "raw_radtan": score(cr, d, all_points),
            "driving_bound_hit": c["bound_hit"],
        }
    np.savez_compressed(
        args.output / "correspondences.npz", radar_xyz=xyz, image_uv=uv, capture=groups
    )
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    lines = [
        "# Original reflector calibration checks",
        "",
        "Original fitting observations; not independent in-drive calibration truth. "
        "Errors are 2D point RMSE.",
        "",
        "| Image model | Supplied RMSE px | All-point refit RMSE px | Held-capture RMSE range px |",
        "|---|---:|---:|---:|",
    ]
    for name, m in report["models"].items():
        errors = [c["check"]["point_rmse_px"] for c in m["cross_capture"]]
        lines.append(
            f"| {name} | {m['nominal']['point_rmse_px']:.3f} | "
            f"{m['refit_all']['fit']['point_rmse_px']:.3f} | {min(errors):.3f}–{max(errors):.3f} |"
        )
    (args.output / "summary.md").write_text("\n".join(lines) + "\n")
    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    nominal = project_reflectors(xyz, camera_radar, k)
    ax.scatter(uv[:, 0], uv[:, 1], label="Manual reflector annotations", s=20)
    ax.scatter(nominal[:, 0], nominal[:, 1], label="Supplied transform, pinhole", s=20, marker="+")
    for x, y in zip(uv, nominal, strict=True):
        ax.plot([x[0], y[0]], [x[1], y[1]], "k-", alpha=0.3)
    ax.set(xlabel="Pixel u", ylabel="Pixel v")
    ax.invert_yaxis()
    ax.legend()
    ax.set_aspect("equal")
    fig.savefig(args.output / "reflector_reprojection.png", dpi=160)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
