"""Evaluation-only local-gravity sensitivity; never feeds RTK into odometry."""

import argparse
import json
from pathlib import Path

import numpy as np

from dsp_project.audit import sha256
from dsp_project.mscrad4r import geodetic_enu, load_export

SOURCE = "https://stcorp.github.io/harp/doc/html/algorithms/derivations/gravity.html"


def normal_gravity(latitude_deg, altitude_m):
    """WGS84 Somigliana + normal-height expansion; ignores gravity anomalies."""
    a, f, gm, omega = 6378137.0, 1 / 298.257223563, 3.986004418e14, 7.292115e-5
    b = a * (1 - f)
    s2 = np.sin(np.deg2rad(latitude_deg)) ** 2
    surface = 9.7803253359 * (1 + 0.00193185265241 * s2) / np.sqrt(1 - 0.00669437999013 * s2)
    m = omega**2 * a**2 * b / gm
    return surface * (1 - 2 / a * (1 + f + m - 2 * f * s2) * altitude_m + 3 * altitude_m**2 / a**2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("sequence", type=Path)
    args = parser.parse_args()
    report = json.loads((args.experiment / "report.json").read_text())
    path = args.sequence / "4_NAVIGATION/RTK_GPS.txt"
    tg, fix = load_export(path, 6)
    ref = geodetic_enu(fix)
    gravity = normal_gravity(fix[0, 0], fix[0, 2])
    delta = report["protocol"]["gravity_m_s2"] - gravity
    result = {
        "role": (
            "Evaluation-only sensitivity, location from reference AFTER inference; "
            "not estimator input"
        ),
        "formula_source": SOURCE,
        "limitations": (
            "Normal gravity not local measurement; supplied altitude datum uncertain. "
            "Sensor scale/bias/tilt remain confounded."
        ),
        "latitude_deg": float(fix[0, 0]),
        "altitude_m": float(fix[0, 2]),
        "normal_gravity_m_s2": float(gravity),
        "standard_minus_normal_m_s2": float(delta),
        "reference_sha256": sha256(path),
        "report_sha256": sha256(args.experiment / "report.json"),
        "source_sha256": sha256(Path(__file__)),
        "cases": {},
    }
    estimate = report["estimate"]
    if estimate:
        norm = float(np.linalg.norm(estimate["force_mean_m_s2"]))
        result["stopped_force_norm_m_s2"] = norm
        result["stopped_force_minus_normal_m_s2"] = norm - float(gravity)
    for name in report["cases"]:
        with np.load(args.experiment / f"{name}.npz") as z:
            t = z["height_time"]
            elapsed = t - t[0]
            # Exact effect of a constant change in gravity on open-loop integration.
            height = z["height_accel_raw"] + 0.5 * delta * elapsed**2
            velocity = z["vz_accel_raw"] + delta * elapsed
            use = (t >= tg[0] + 0.5) & (t <= tg[-1] - 0.5)
            height = height[use] - height[use][0]
            truth = np.interp(t[use], tg, ref[:, 2])
            truth -= truth[0]
            error = height - truth
            chord = np.interp(t[use] + 0.5, tg, ref[:, 2]) - np.interp(t[use] - 0.5, tg, ref[:, 2])
            result["cases"][name] = {
                "height_rmse_m": float(np.sqrt(np.mean(error**2))),
                "height_endpoint_error_m": float(error[-1]),
                "vertical_velocity_chord_rmse_m_s": float(
                    np.sqrt(np.mean((velocity[use] - chord) ** 2))
                ),
                "initial_vertical_velocity_m_s": report["cases"][name][
                    "primary_initial_vertical_velocity_m_s"
                ],
            }
    (args.experiment / "local_gravity_diagnostic.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    (args.experiment / "local_gravity_source.py").write_text(Path(__file__).read_text())
    print(args.experiment, "normal g", gravity, "case", result["cases"]["full_bias_tilt"])


if __name__ == "__main__":
    main()
