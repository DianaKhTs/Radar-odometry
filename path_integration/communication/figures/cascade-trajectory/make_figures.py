"""Plot the implemented lazy cascade, without new fits or estimator changes."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

from dsp_project.evaluation import evaluate_positions
from dsp_project.mscrad4r import geodetic_enu, load_export

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUN = ROOT / "results/20261117-msc-recovery-lazy-01"
C = "#087F8C"
REF = "#263943"
STAGES = [
    ("extend_cauchy", "Extended Cauchy", "#DB6A37", "^"),
    ("l1_cauchy", "L1-seeded Cauchy", "#7756A5", "s"),
    ("rejected", "Rejected scan (short hold)", "#B43C48", "x"),
]
plt.rcParams.update(
    {
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.15,
        "pdf.fonttype": 42,
        "savefig.bbox": "tight",
    }
)


def main():
    paths = [
        RUN / n
        for n in [
            "report.json",
            "cascade.npz",
            "cascade_native_evaluation.npz",
            "scan_status.csv",
            "scan_velocities.npz",
        ]
    ]
    paths += [
        ROOT / "configs/msc_velocity_recovery.json",
        ROOT / "data/raw/mscrad4r/LOOP_A0/4_NAVIGATION/RTK_GPS.txt",
        Path(__file__).resolve(),
    ]
    report = json.loads(paths[0].read_text())
    case = report["cases"]["cascade"]
    assert case["full_recording_support"] and case["continuous_fraction"] == 1
    with np.load(paths[1]) as z:
        t, p, r = z["time"], z["position"], Rotation.from_quat(z["quaternion_xyzw"])
        assert np.max(z["radar_age"]) <= 0.6
    tr, fix = load_export(paths[-2], 6)
    metrics, aligned = evaluate_positions(
        t,
        p,
        r,
        tr,
        geodetic_enu(fix),
        np.array(report["calibration"]["T_imu_radar"])[:3, :3] @ [0, 0, 1],
    )
    with np.load(paths[2]) as z:
        for key in ["time", "reference", "initial_aligned"]:
            np.testing.assert_array_equal(aligned[key], z[key])
    t, est, gt = [aligned[k] for k in ["time", "initial_aligned", "reference"]]
    error = est - gt
    horizontal = np.linalg.norm(error[:, :2], axis=1)
    for value, key in [
        (np.sqrt(np.mean(horizontal**2)), "horizontal_rmse_m"),
        (np.sqrt(np.mean(error[:, 2] ** 2)), "height_rmse_m"),
        (metrics["endpoint_horizontal_error_m"], "horizontal_endpoint_m"),
    ]:
        np.testing.assert_allclose(value, case["metrics"]["native"][key], atol=1e-8)
    with paths[3].open() as f:
        rows = list(csv.DictReader(f))
    counts = Counter(q["cascade"] for q in rows)
    assert dict(counts) == case["selection"]
    assert counts["extend_cauchy"] == 38 and counts["l1_cauchy"] == 17 and counts["rejected"] == 24
    origin = gt[0].copy()
    est, gt = est - origin, gt - origin
    elapsed = t - t[0]
    stamps = np.array([float(q["time"]) for q in rows])
    types = np.array([q["cascade"] for q in rows])
    visible = (stamps >= t[0]) & (stamps <= t[-1])

    def draw_xy(ax):
        ax.plot(gt[:, 0], gt[:, 1], ls="--", lw=2, color=REF, label="RTK reference")
        ax.plot(est[:, 0], est[:, 1], lw=1.7, color=C, label="Implemented cascade trajectory")
        ax.scatter(0, 0, color="black", s=30, label="Evaluation start", zorder=4)
        for stage, label, color, marker in STAGES:
            use = visible & (types == stage)
            q = stamps[use]
            x = np.interp(q, t, est[:, 0])
            y = np.interp(q, t, est[:, 1])
            ax.scatter(x, y, color=color, marker=marker, s=30, label=label, zorder=5)
        ax.scatter(
            est[-1, 0], est[-1, 1], color=C, marker="X", s=70, zorder=6, label="Estimated end"
        )
        ax.scatter(
            gt[-1, 0], gt[-1, 1], color=REF, marker="o", s=35, zorder=5, label="Reference end"
        )
        ax.set(
            xlabel="East relative to evaluation start [m]",
            ylabel="North relative to evaluation start [m]",
        )
        ax.set_aspect("equal", adjustable="datalim")
        ax.legend(frameon=False, fontsize=8, loc="lower left")

    def save(fig, name):
        for ext in ["png", "pdf", "svg"]:
            fig.savefig(HERE / f"{name}.{ext}", dpi=220)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 8), layout="constrained")
    draw_xy(ax)
    ax.set_title("Loop A0: implemented recovery cascade versus RTK", fontsize=14)
    fig.suptitle(
        "Full supported replay after 5 s startup; "
        "initial moving-yaw + translation alignment, no scale",
        fontsize=10,
    )
    save(fig, "loop_a0_cascade_xy")
    fig = plt.figure(figsize=(14, 9), layout="constrained")
    grid = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.55])
    xy = fig.add_subplot(grid[:2, 0])
    draw_xy(xy)
    xy.set_title("Horizontal trajectory (equal metre scales)")
    ax = fig.add_subplot(grid[0, 1])
    ax.plot(elapsed, gt[:, 2], ls="--", color=REF, label="RTK reference")
    ax.plot(elapsed, est[:, 2], color=C, label="Cascade")
    ax.set(
        xlabel="Time from evaluation start [s]",
        ylabel="Relative height [m]",
        title="Height is retained",
    )
    ax.legend(frameon=False, fontsize=9)
    ax = fig.add_subplot(grid[1, 1])
    ax.plot(elapsed, horizontal, color=C, label="Horizontal error norm")
    ax.plot(elapsed, error[:, 2], color="#DB6A37", label="Signed height error")
    ax.set(
        xlabel="Time from evaluation start [s]",
        ylabel="Error [m]",
        title="XY RMS 88.25 m; height RMS 66.16 m",
    )
    ax.legend(frameon=False, fontsize=9)
    ax = fig.add_subplot(grid[2, :])
    for index, (stage, _label, color, marker) in enumerate(STAGES):
        use = visible & (types == stage)
        ax.scatter(stamps[use] - t[0], np.full(use.sum(), index), s=20, color=color, marker=marker)
    ax.set(
        yticks=np.arange(3),
        yticklabels=[s[1] for s in STAGES],
        xlabel="Time from evaluation start [s]",
        xlim=(0, elapsed[-1]),
        ylim=(-0.6, 2.6),
        title="Recovery events; unchanged Cauchy scans omitted from this panel",
    )
    fig.suptitle(
        "Loop A0: existing Cauchy / L1 recovery cascade\n"
        "339.600 s, 2.526 km scored; 100% offline timestamp support, including held gaps",
        fontsize=14,
    )
    fig.supxlabel(
        "Initial 2 s yaw + translation alignment, no scale; "
        "accelerometer gravity startup only; hold limit 0.6 s",
        fontsize=10,
    )
    save(fig, "loop_a0_cascade_comparison")
    summary = {
        "run": str(RUN.relative_to(ROOT)),
        "method": "cascade",
        "selection_counts": dict(counts),
        "scored_duration_s": metrics["duration_s"],
        "reference_distance_m": metrics["reference_distance_m"],
        "metrics": case["metrics"]["native"],
        "full_replay_timestamp_support": True,
        "accelerometer_role": "5 s moving startup only; no accelerometer coasting",
        "hold_policy": "Rejected scans skipped; hold <=0.6 s; permanent stop beyond age limit",
        "alignment": (
            "Existing first-2-s moving-segment yaw + translation, no scale, no roll/pitch fit"
        ),
        "claim": "Development replay coverage, not accurate or real-time certified navigation",
    }
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (HERE / "evidence_manifest.json").write_text(
        json.dumps(
            {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            indent=2,
        )
        + "\n"
    )
    print(
        "Verified saved trajectory/reference arrays exactly, metrics, "
        "38/17/24 recovery counts and 0.6 s age bound."
    )


if __name__ == "__main__":
    main()
