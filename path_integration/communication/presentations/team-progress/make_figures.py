"""Presentation figures from saved research outputs; no estimator execution."""

import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation

from dsp_project.evaluation import evaluate_trajectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / "figures"
plt.rcParams.update(
    {
        "font.size": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
    }
)
colors = ["#176B9A", "#D07424", "#23866A"]
used = {}


def read(name):
    p = ROOT / "results" / name
    used[str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return json.loads(p.read_text())


def save(fig, name):
    fig.savefig(OUT / (name + ".pdf"))
    plt.close(fig)


labels = ["Dec 08", "Jan 13", "Dec 13*"]
runs = [
    "20261116-baseline-study-pilot-01",
    "20261116-baseline-study-january-01",
    "20261116-posttest-20231213-first-stop-01",
]
reports = [read(r + "/report.json") for r in runs]
vruns = [
    "20261116-snail-velocity-reference-10seeds/seed-00",
    "20261116-validation-20240113-velocity-01",
    "20261116-heldout-20231213-velocity-01",
]
v = [read(r + "/metrics.json") for r in vruns]
fig, ax = plt.subplots(figsize=(10, 3.9))
x = np.arange(3)
for i, (m, c) in enumerate(
    zip(["ols", "cauchy", "welsch", "ransac"], ["#8798A1", *colors], strict=True)
):
    ax.bar(
        x + (i - 1.5) * 0.19,
        [d["methods"][m]["common"]["vector_rmse_m_s"] for d in v],
        0.18,
        label=m.upper() if m == "ols" else m.capitalize(),
        color=c,
    )
ax.set(xticks=x, xticklabels=labels, ylabel="Velocity vector RMSE [m/s]", ylim=(0, 0.8))
ax.legend(ncol=4, frameon=False)
ax.grid(axis="y", alpha=0.18)
save(fig, "velocity")
fig, axes = plt.subplots(1, 2, figsize=(11, 3.7))
for i, (m, c, n) in enumerate(
    zip(
        ["radar_gyro", "eskf", "eskf_all_x10"],
        colors,
        ["Radar–gyro", "ESKF default", "ESKF ×10 densities"],
        strict=True,
    )
):
    vals = [d["methods"][m]["metrics"] for d in reports]
    for ax, ys in zip(
        axes,
        [[q["ate_se3_rmse_m"] for q in vals], [q["rpe"]["1"]["translation_rmse_m"] for q in vals]],
        strict=True,
    ):
        ax.bar(x + (i - 1) * 0.23, ys, 0.22, color=c, label=n)
for ax, title in zip(axes, ["SE(3) ATE [m]", "Translation RPE, 1 s [m]"], strict=True):
    ax.set(xticks=x, xticklabels=labels, ylabel=title)
    ax.grid(axis="y", alpha=0.18)
axes[0].legend(frameon=False, fontsize=10)
fig.tight_layout()
save(fig, "fusion")
fig, ax = plt.subplots(figsize=(10, 3.7))
x = np.arange(4)
for i, (m, c, n) in enumerate(
    [
        ("radar_gyro", colors[0], "Held radar–gyro"),
        ("eskf_all_x10", colors[2], "ESKF ×10 densities"),
    ]
):
    vals = [
        d["dropouts"][f"drop{j}_5s_{m}"]["outage_metrics"]["outage_displacement_error_m"]
        for d in reports[:2]
        for j in [0, 1]
    ]
    bars = ax.bar(x + (i - 0.5) * 0.32, vals, 0.3, color=c, label=n)
    ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=11)
ax.set(
    xticks=x,
    xticklabels=["Dec 08 / A", "Dec 08 / B", "Jan 13 / A", "Jan 13 / B"],
    ylabel="5 s displacement error [m]",
    ylim=(0, 8),
)
ax.legend(frameon=False)
save(fig, "outages")
d = read("20261116-vertical-drift-diagnosis-03/report.json")
fig, ax = plt.subplots(figsize=(10, 3.8))
x = np.arange(3)
for i, (key, c, n) in enumerate(
    zip(
        ["baseline", "ORACLE_orientation", "ORACLE_velocity"],
        colors,
        ["Measured radar + gyro", "Reference orientation", "Reference velocity"],
        strict=True,
    )
):
    ax.bar(
        x + (i - 1) * 0.23,
        [r["oracle_metrics"][key]["final_vertical_error_m"] for r in d["recordings"]],
        0.22,
        color=c,
        label=n,
    )
ax.axhline(0, color="black", lw=0.7)
ax.set(xticks=x, xticklabels=labels, ylabel="Signed endpoint height error [m]", ylim=(-6, 5))
ax.legend(frameon=False, ncol=3, fontsize=10)
save(fig, "oracles")
t = read("20261116-compensated-tilt-01/report.json")
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
x = np.arange(3)
for i, (m, c, n) in enumerate(
    zip(
        ["baseline", "uncompensated", "compensated"],
        colors,
        ["Radar–gyro", "Gravity without compensation", "Compensated tilt"],
        strict=True,
    )
):
    vals = [r["methods"][m]["metrics"] for r in t["recordings"]]
    for ax, ys in zip(
        axes,
        [[q["ate_se3_rmse_m"] for q in vals], [q["final_vertical_error_m"] for q in vals]],
        strict=True,
    ):
        ax.bar(x + (i - 1) * 0.23, ys, 0.22, color=c, label=n)
for ax, title in zip(axes, ["SE(3) ATE [m]", "Signed endpoint height error [m]"], strict=True):
    ax.set(xticks=x, xticklabels=labels, ylabel=title)
    ax.axhline(0, color="black", lw=0.6)
axes[0].legend(frameon=False, fontsize=9)
fig.tight_layout()
save(fig, "tilt")

# Reproduce the new study's metrics with the existing evaluator and saved reference.
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for index, (label, run) in enumerate(zip(["20231208", "20240113", "20231213"], runs, strict=True)):
    refpath = ROOT / "results" / run / "evaluation_reference.npz"
    used[str(refpath.relative_to(ROOT))] = hashlib.sha256(refpath.read_bytes()).hexdigest()
    with np.load(refpath) as ref:
        gt, gr = ref["position"], Rotation.from_quat(ref["quaternion_xyzw"])
        time = ref["time"]
    for method, color, name in [
        ("baseline", colors[0], "Radar–gyro"),
        ("compensated", colors[2], "Compensated tilt"),
    ]:
        path = ROOT / "results/20261116-compensated-tilt-01" / f"{label}_{method}.npz"
        used[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path) as data:
            np.testing.assert_array_equal(data["time"], time)
            metrics, aligned = evaluate_trajectory(
                time, data["position"], Rotation.from_quat(data["quaternion_xyzw"]), gt, gr
            )
        expected = t["recordings"][index]["methods"][method]["metrics"]
        for key in ["ate_se3_rmse_m", "final_vertical_error_m"]:
            np.testing.assert_allclose(metrics[key], expected[key], atol=1e-9)
        if label == "20240113":
            axes[0].plot(
                aligned[:, 0] - gt[0, 0], aligned[:, 1] - gt[0, 1], color=color, label=name
            )
            axes[1].plot(time - time[0], aligned[:, 2] - gt[:, 2], color=color, label=name)
    if label == "20240113":
        axes[0].plot(
            gt[:, 0] - gt[0, 0],
            gt[:, 1] - gt[0, 1],
            color="black",
            ls="--",
            lw=1,
            label="TLS reference",
        )
axes[0].set(xlabel="World x relative to start [m]", ylabel="World y relative to start [m]")
axes[0].set_aspect("equal", adjustable="datalim")
axes[0].legend(frameon=False, fontsize=9)
axes[1].set(xlabel="Elapsed time [s]", ylabel="Initial-pose height error [m]")
axes[1].axhline(0, color="black", lw=0.7, ls="--")
axes[1].legend(frameon=False, fontsize=9)
fig.tight_layout()
save(fig, "trajectory")

(HERE / "evidence_manifest.json").write_text(
    json.dumps(
        {
            "result_sha256": used,
            "figure_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "policy": "Saved outputs only. Dec 13 trajectories use post-test initialization.",
        },
        indent=2,
    )
    + "\n"
)
print("Generated six vector figures from", len(used), "saved evidence files.")
