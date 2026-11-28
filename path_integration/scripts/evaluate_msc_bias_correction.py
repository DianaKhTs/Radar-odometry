"""Predictive correction check with first-block-calibrated attitude and gyro bias.

The 6–50-s fit is available before the common >=52-s start. Raw gyro propagation
from its 6-s gauge and fitted gravity define the corrected initial tilt. No RTK
enters this initialization; all scored outputs are saved before reference loading.
"""

import argparse
import csv
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from scipy.spatial.transform import Rotation

from dsp_project.audit import sha256
from dsp_project.evaluation import evaluate_positions
from dsp_project.gyro_calibration import integrate_gyro
from dsp_project.mscrad4r import geodetic_enu, load_calibration, load_export, load_raw_imu
from dsp_project.trajectory import reconstruct


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sequence", type=Path)
    ap.add_argument("--fits", type=Path, required=True)
    ap.add_argument("--models", type=Path, default=Path("results/20261116-msc-models-01"))
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    fits = json.loads(args.fits.read_text())
    for path, digest in fits["input_sha256"].items():
        if sha256(Path(path)) != digest:
            raise ValueError(f"Changed input: {path}")
    ti, a, g = load_raw_imu(args.sequence / "4_NAVIGATION/IMU.txt")
    ir, cal = load_calibration(args.sequence / "5_CALIBRATION_URBAN")
    with (args.models / "velocity.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["method"] == "cauchy"]
    rt = np.array([float(r["time"]) for r in rows])
    rv = np.array([[float(r[k]) for k in ["vx", "vy", "vz"]] for r in rows])
    k = np.searchsorted(ti, ti[0] + 52)
    use = (ti >= ti[k]) & (ti <= rt[-1])
    t = ti[use]
    with np.load(args.models / "cauchy.npz") as z:
        old_initial = Rotation.from_quat(z["quaternion_xyzw"][np.searchsorted(z["time"], t[0])])
    query = np.unique(
        np.r_[ti[(ti >= ti[0] + 6) & (ti <= t[0])], ti[0] + np.arange(6, 52.00001, 2), t[0]]
    )
    rawgyro = np.column_stack([np.interp(query, ti, c) for c in g.T])
    args.output.mkdir(parents=True, exist_ok=False)
    sources = [Path(__file__), *Path("src/dsp_project").glob("*.py"), Path("uv.lock")]
    with ZipFile(args.output / "source_snapshot.zip", "x", compression=ZIP_DEFLATED) as z:
        for p in sources:
            z.write(p, str(p))
    report = {
        "calibration": cal,
        "fit_report_sha256": sha256(args.fits),
        "input_sha256": fits["input_sha256"],
        "source_sha256": {str(p): sha256(p) for p in sources},
        "cases": {},
        "protocol": {
            "fit_interval_s": [6, 50],
            "test_start_s": 52,
            "role": "First-block conditional calibration, no independent bias truth; no promotion",
            "initialization": (
                "Baseline inherits old attitude; calibrated cases use fitted gravity "
                "and bias-corrected gyro gauge"
            ),
        },
    }
    names = ["baseline", "first_2s_zero_bg_free_ba", "first_2s_free_bg_zero_ba", "first_2s_joint"]
    for name in names:
        bg, ba = np.zeros(3), np.zeros(3)
        initial = old_initial
        if name != "baseline":
            fit = fits["fits"][name]
            if not fit["success"] or fit["bound_hit"]:
                raise ValueError(f"Invalid calibration fit: {name}")
            assert fit["spec"]["side"] == "first" and fit["spec"]["window_s"] == 2
            bg = np.array(fit["gyro_bias_rad_s"])
            ba = np.array(fit["accel_bias_m_s2"])
            grav = np.array(fit["gravity_gauge_m_s2"])
            align = Rotation.align_vectors([[0, 0, 1]], [grav / np.linalg.norm(grav)])[0]
            initial = align * integrate_gyro(query, rawgyro, bg)[-1]
        p, r, _ = reconstruct(
            t, a[use], g[use], initial, bg, ba, radar_time=rt, radar_velocity=rv, imu_from_radar=ir
        )
        np.savez_compressed(
            args.output / f"{name}.npz", time=t, position=p, quaternion_xyzw=r.as_quat()
        )
        report["cases"][name] = {
            "bg_rad_s": bg.tolist(),
            "ba_m_s2": ba.tolist(),
            "initial_quaternion_xyzw": initial.as_quat().tolist(),
        }
    (args.output / "inference_checkpoint.json").write_text(json.dumps(report, indent=2) + "\n")
    gt, fix = load_export(args.sequence / "4_NAVIGATION/RTK_GPS.txt", 6)
    ref = geodetic_enu(fix)
    lines = [
        "# Bias-corrected gyro and consistent initial tilt",
        "",
        "Additional first-block calibration, test-only RTK scoring; no confirmed sensor bias.",
        "",
        "| Case | Yaw ATE m | 1-s increment m | Height RMS m | Endpoint m | Course proxy deg |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, c in report["cases"].items():
        with np.load(args.output / f"{name}.npz") as z:
            m, aligned = evaluate_positions(
                t,
                z["position"],
                Rotation.from_quat(z["quaternion_xyzw"]),
                gt,
                ref,
                ir[:3, :3] @ [0, 0, 1],
            )
        error = aligned["initial_aligned"] - aligned["reference"]
        m["height_rmse_m"] = float(np.sqrt(np.mean(error[:, 2] ** 2)))
        c["metrics"] = m
        lines.append(
            f"| {name} | {m['ate_yaw_translation_rmse_m']:.3f} | "
            f"{m['position_increment_rmse_m']['1']:.3f} | {m['height_rmse_m']:.3f} | "
            f"{m['endpoint_error_m']:.3f} | {m['travel_course_proxy_rmse_deg']:.3f} |"
        )
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (args.output / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
