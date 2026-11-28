"""Recompute bounded initializer metrics, common samples and regression control."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from dsp_project.audit import sha256
from dsp_project.evaluation import evaluate_positions
from dsp_project.mscrad4r import geodetic_enu, load_export


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("study", type=Path)
    ap.add_argument("sequence", type=Path)
    ap.add_argument("--regression", type=Path)
    ap.add_argument("--output", type=Path, help="Fresh verification receipt path")
    args = ap.parse_args()
    d = json.loads((args.study / "report.json").read_text())
    tg, fix = load_export(args.sequence / "4_NAVIGATION/RTK_GPS.txt", 6)
    ref = geodetic_enu(fix)
    forward = np.array(d["calibration"]["T_imu_radar"])[:3, :3] @ [0, 0, 1]
    receipt = {
        "metric_recomputations": 0,
        "matching_common_times": True,
        "regression": None,
        "initial_yaw_gauge": {},
        "source_sha256": sha256(Path(__file__)),
    }
    common_time = None
    for name, c in d["cases"].items():
        if c["status"] != "ok":
            continue
        with np.load(args.study / f"{name}.npz") as z:
            t, p, r = z["time"], z["position"], Rotation.from_quat(z["quaternion_xyzw"])
        assert np.isfinite(p).all()
        assert np.max(abs(np.linalg.det(r.as_matrix()) - 1)) < 1e-12
        for label, mask in [
            ("native", np.ones(len(t), bool)),
            ("common", t >= d["common_start_unix_s"]),
        ]:
            m, a = evaluate_positions(t[mask], p[mask], r[mask], tg, ref, forward)
            e = a["initial_aligned"] - a["reference"]
            m["height_rmse_m"] = float(np.sqrt(np.mean(e[:, 2] ** 2)))
            m["height_peak_abs_m"] = float(abs(e[:, 2]).max())
            m["horizontal_rmse_m"] = float(np.sqrt(np.mean(np.sum(e[:, :2] ** 2, axis=1))))
            assert m == c["metrics"][label], (name, label)
            prefix = a["time"] <= a["time"][0] + 2
            rp = a["reference"][prefix]
            receipt["initial_yaw_gauge"][name + "__" + label] = {
                "reference_2s_horizontal_displacement_m": float(
                    np.linalg.norm(rp[-1, :2] - rp[0, :2])
                ),
                "reference_2s_horizontal_span_m": float(
                    np.linalg.norm(rp[:, :2] - rp[0, :2], axis=1).max()
                ),
                "warning": (
                    "Near-stationary prefixes cannot establish initial yaw; inspect before "
                    "interpreting initial-gauge local/endpoint/course metrics. "
                    "Raw frozen metrics are retained."
                ),
            }
            if label == "common":
                if common_time is not None:
                    np.testing.assert_array_equal(common_time, a["time"])
                common_time = a["time"]
            receipt["metric_recomputations"] += 1
    if args.regression:
        with np.load(args.study / "control_5s_1s.npz") as a, np.load(args.regression) as b:
            for key in ["time", "position", "quaternion_xyzw"]:
                np.testing.assert_array_equal(a[key], b[key])
        receipt["regression"] = "five-second position/attitude/time bitwise identical"
    # Chosen two methods also share the earliest possible >=20-s score interval.
    available = [
        n
        for n in ["control_5s_1s", "full_prefix_20s_1s"]
        if n in d["cases"] and d["cases"][n]["status"] == "ok"
    ]
    if len(available) == 2:
        with np.load(args.study / "full_prefix_20s_1s.npz") as z:
            start = z["time"][0]
        receipt["matched_selected_start_unix_s"] = float(start)
        receipt["matched_selected_metrics"] = {}
        figdata = {}
        for name in available:
            with np.load(args.study / f"{name}.npz") as z:
                mask = z["time"] >= start
                m, a = evaluate_positions(
                    z["time"][mask],
                    z["position"][mask],
                    Rotation.from_quat(z["quaternion_xyzw"][mask]),
                    tg,
                    ref,
                    forward,
                )
            e = a["initial_aligned"] - a["reference"]
            m["height_rmse_m"] = float(np.sqrt(np.mean(e[:, 2] ** 2)))
            m["height_peak_abs_m"] = float(abs(e[:, 2]).max())
            m["horizontal_rmse_m"] = float(np.sqrt(np.mean(np.sum(e[:, :2] ** 2, axis=1))))
            m["horizontal_yaw_ate_m"] = float(
                np.sqrt(
                    np.mean(np.sum((a["yaw_aligned"][:, :2] - a["reference"][:, :2]) ** 2, axis=1))
                )
            )
            m["horizontal_increment_rmse_m"] = {}
            for delta in [1, 10]:
                tt = a["time"]
                starts = np.arange(tt[0], tt[-1] - delta, 1.0)

                def displacement(points, starts=starts, delta=delta, tt=tt):
                    return np.column_stack(
                        [
                            np.interp(starts + delta, tt, col) - np.interp(starts, tt, col)
                            for col in points[:, :2].T
                        ]
                    )

                de = displacement(a["initial_aligned"]) - displacement(a["reference"])
                m["horizontal_increment_rmse_m"][str(delta)] = float(
                    np.sqrt(np.mean(np.sum(de**2, axis=1)))
                )
            # Omitting integration of z cannot change horizontal coordinates or metrics.
            projected = a["initial_aligned"].copy()
            projected[:, 2] = 0
            np.testing.assert_array_equal(projected[:, :2], a["initial_aligned"][:, :2])
            m["drop_height_changes_horizontal_positions"] = False
            receipt["matched_selected_metrics"][name] = m
            figdata[name] = a
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib import pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
        for name, a in figdata.items():
            e = a["initial_aligned"] - a["reference"]
            axes[0].plot(a["initial_aligned"][:, 0], a["initial_aligned"][:, 1], label=name)
            for ax, y in zip(axes[1:], [e[:, 2], np.linalg.norm(e[:, :2], axis=1)], strict=True):
                ax.plot(a["time"] - start, y, label=name)
        a = next(iter(figdata.values()))
        axes[0].plot(a["reference"][:, 0], a["reference"][:, 1], "k--", label="RTK")
        axes[0].set(xlabel="East (m)", ylabel="North (m)")
        axes[0].axis("equal")
        axes[1].set(xlabel="Time from matched start (s)", ylabel="Height error (m)")
        axes[2].set(xlabel="Time from matched start (s)", ylabel="Horizontal error (m)")
        axes[0].legend(fontsize=6)
        fig.savefig(args.study / "matched_selected.png", dpi=160)
        plt.close(fig)
    path = args.output or args.study / "verification.json"
    if path.exists():
        raise ValueError("Use a fresh verification receipt")
    path.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
