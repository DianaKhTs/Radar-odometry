"""Recompute matched conditional paths and cloud-geometry diagnostics from a saved pilot."""

import argparse
import io
import json
import re
import shutil
import zipfile
from pathlib import Path

import matplotlib
import numpy as np
from scipy.integrate import cumulative_trapezoid

from dsp_project.planar_velocity import integrate_planar_segments

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    args = parser.parse_args()
    root = args.experiment
    output = root / "diagnostics"
    output.mkdir(exist_ok=False)
    shutil.copyfile(Path(__file__), output / "runner.py")
    report = json.loads((root / "report.json").read_text())
    config = report["config"]
    models, result = {}, {"geometry": {}, "matched_conditional_paths": {}}
    for label in ["bartlett", "capon"]:
        with np.load(root / f"{label}_fits.npz", allow_pickle=False) as a:
            rows, stamps = a["rows"], a["timestamp_ns"]
        models[label] = (rows, stamps)
        groups = {"zero": [], "nonzero": []}
        near_wrap, count = 0, 0
        implausible = {}
        for si, support in enumerate(config["supports"]):
            chosen = (rows[:, 2] == si) & (rows[:, 3] == 1) & (rows[:, -1] == 1)
            v = rows[chosen, 5:7]
            implausible[support] = {
                "accepted_frames": len(v),
                "over_40m_s": int(np.sum(np.linalg.norm(v, axis=1) > 40)),
                "median_abs_vx_vy_m_s": np.median(abs(v), axis=0).tolist(),
                "abs_lateral_gt_abs_forward_fraction": float(np.mean(abs(v[:, 1]) > abs(v[:, 0]))),
            }
        with zipfile.ZipFile(report["models"][label]["source"]) as archive:
            names = sorted(n for n in archive.namelist() if re.search(r"/frame_\d+\.npz$", n))
            for index in range(0, len(names), report["actual_stride"]):
                with np.load(io.BytesIO(archive.read(names[index])), allow_pickle=False) as a:
                    d, angle = a["radial_velocity_m_s"], a["azimuth_deg"]
                    good = (a["range_m"] >= config["minimum_range_m"]) & ~a["angle_at_search_edge"]
                    for key, mask in [("zero", d == 0), ("nonzero", d != 0)]:
                        groups[key].append(angle[good & mask])
                    count += int(np.sum(good & (d != 0)))
                    near_wrap += int(np.sum(good & (abs(d) >= 14.4)))
        result["geometry"][label] = {
            "bearing_quantiles_deg": {
                key: np.percentile(np.concatenate(arrays), [5, 25, 50, 75, 95]).tolist()
                for key, arrays in groups.items()
            },
            "near_wrap_among_nonzero_detections": near_wrap / count,
            "kinematic_warnings": implausible,
        }
    with np.load(root / "imu.npz", allow_pickle=False) as a:
        gyro_ns, gyro = a["gyro_ns"], a["gyro"]
    b, stamps = models["bartlett"]
    c, other_stamps = models["capon"]
    np.testing.assert_array_equal(stamps, other_stamps)
    gt = (gyro_ns - stamps.min()) * 1e-9
    yaw = cumulative_trapezoid(-gyro[:, 1], gt, initial=0)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    saved = {}
    for si, support in enumerate(config["supports"]):
        selection = (b[:, 2] == si) & (b[:, 3] == 1)
        bv, cv = b[selection], c[selection]
        t = (stamps[selection] - stamps.min()) * 1e-9
        valid = (bv[:, -1] == 1) & (cv[:, -1] == 1) & (t >= gt[0]) & (t <= gt[-1])
        # Match original gyro gap policy. This sequence has no gaps over the bound.
        gaps = np.flatnonzero(np.diff(gt) > config["maximum_gyro_gap_s"])
        if len(gaps):
            valid &= t <= gt[gaps[0]]
        psi = np.interp(t, gt, yaw)
        psi -= psi[0]
        paths = []
        for rows in [bv, cv]:
            p, seg = integrate_planar_segments(
                t, rows[:, 5:7], psi, valid, max_gap=config["maximum_radar_gap_s"]
            )
            paths.append(p)
        ids, counts = np.unique(seg[seg >= 0], return_counts=True)
        if not len(ids):
            result["matched_conditional_paths"][support] = {"status": "no common segment"}
            continue
        mask = seg == ids[np.argmax(counts)]
        bp, cp = paths[0][mask], paths[1][mask]
        for label, p in [("bartlett", bp), ("capon", cp)]:
            axes[si].plot(p[:, 0], p[:, 1], label=label)
            saved[f"{support}_{label}_xy"] = p
        saved[f"{support}_time"] = t[mask]
        axes[si].set(title=support, xlabel="x (m)", ylabel="y (m)")
        axes[si].axis("equal")
        axes[si].legend()
        result["matched_conditional_paths"][support] = {
            "frames": int(mask.sum()),
            "duration_s": float(np.ptp(t[mask])),
            "interval_s": [float(t[mask][0]), float(t[mask][-1])],
            "between_model_path_rms_difference_m": float(
                np.sqrt(np.mean(np.sum((bp - cp) ** 2, axis=1)))
            ),
            "bartlett_endpoint_m": bp[-1].tolist(),
            "capon_endpoint_m": cp[-1].tolist(),
            "warning": "Internal discrepancy, not ATE; signs/mounting/yaw bias remain unverified",
        }
    fig.suptitle("Matched conditional radar-origin segments; no trajectory ground truth")
    fig.tight_layout()
    fig.savefig(output / "matched_paths.png", dpi=150)
    plt.close(fig)
    np.savez_compressed(output / "matched_paths.npz", **saved)
    (output / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
