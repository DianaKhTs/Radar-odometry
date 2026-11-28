"""MSC dataset graphics from immutable raw exports and saved audit results."""

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from dsp_project.mscrad4r import geodetic_enu, load_raw_imu
from dsp_project.pcd import read_pcd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / "figures"
C = ["#087F8C", "#DB6A37"]
NAVY = "#183B4E"
BG = "#FAFAF7"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 13,
        "axes.labelcolor": NAVY,
        "text.color": NAVY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.facecolor": BG,
        "figure.facecolor": BG,
        "axes.grid": True,
        "grid.alpha": 0.15,
        "pdf.fonttype": 42,
        "savefig.bbox": "tight",
    }
)
manifest = {}


def register(p):
    manifest[str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return p


def report(name):
    return json.loads(register(ROOT / "results" / name / "report.json").read_text())


def save(fig, name):
    fig.savefig(OUT / (name + ".pdf"))
    plt.close(fig)


labels = ["Urban A0", "Loop A0"]
runs = ["20261116-msc-urban-a0-audit-03", "20261117-msc-loop-audit-01"]
audits = [report(r) for r in runs]
raw = [ROOT / "data/raw/mscrad4r" / r for r in ["URBAN_A0", "LOOP_A0"]]
rtk = []
imus = []
scans = []
for path, run in zip(raw, runs, strict=True):
    p = register(path / "4_NAVIGATION/RTK_GPS.txt")
    d = np.loadtxt(p)
    time = d[:, 1] + d[:, 2] * 1e-9
    rtk.append((time, geodetic_enu(d[:, 3:])))
    p = register(path / "4_NAVIGATION/IMU.txt")
    time, a, g = load_raw_imu(p)
    imus.append(time)
    p = register(ROOT / "results" / run / "velocity_audit.csv")
    scans.append(np.genfromtxt(p, delimiter=",", names=True, dtype=None, encoding="utf8"))
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
for ax, (time, pos), label in zip(axes, rtk, labels, strict=True):
    seg = np.stack([pos[:-1, :2], pos[1:, :2]], axis=1)
    lc = LineCollection(seg, cmap="viridis", linewidth=2.7)
    lc.set_array(time[:-1] - time[0])
    ax.add_collection(lc)
    ax.autoscale()
    ax.set_aspect("equal", adjustable="datalim")
    ax.scatter(*pos[0, :2], s=75, color=C[0], marker="o", zorder=3, label="Start")
    ax.scatter(*pos[-1, :2], s=75, color=C[1], marker="X", zorder=3, label="End")
    ax.set(title=label, xlabel="East [m]", ylabel="North [m]")
    fig.colorbar(lc, ax=ax, pad=0.02, label="Elapsed time [s]")
    ax.legend(frameon=False, fontsize=10)
fig.tight_layout()
save(fig, "routes")
fig, axes = plt.subplots(2, 1, figsize=(11, 4.5))
for ax, d, label, c in zip(axes, scans, labels, C, strict=True):
    t = d["time"] - d["time"][0]
    ax.plot(t, d["speed"], color=c, lw=1.5)
    ax.set(ylabel="Radar speed [m/s]", title=label)
    ax.set_ylim(bottom=0)
axes[-1].set_xlabel("Elapsed time [s]")
fig.tight_layout()
save(fig, "speed")
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for time, label, c in zip(imus, labels, C, strict=True):
    dt = np.diff(time) * 1e3
    axes[0].hist(
        dt,
        bins=np.geomspace(
            min(np.diff(q).min() for q in imus) * 900,
            max(np.diff(q).max() for q in imus) * 1100,
            65,
        ),
        histtype="step",
        lw=2,
        color=c,
        label=label,
        density=True,
    )
axes[0].set(
    xscale="log",
    yscale="log",
    xlabel="Raw IMU timestamp increment [ms]",
    ylabel="Probability density [1/ms]",
)
axes[0].legend(frameon=False)
for d, label, c in zip(scans, labels, C, strict=True):
    axes[1].hist(
        np.diff(d["time"]) * 1e3,
        bins=np.linspace(
            min(np.diff(q["time"]).min() for q in scans) * 900,
            max(np.diff(q["time"]).max() for q in scans) * 1100,
            45,
        ),
        histtype="step",
        lw=2,
        color=c,
        label=label,
        density=True,
    )
axes[1].set(xlabel="Radar timestamp increment [ms]", ylabel="Probability density [1/ms]")
axes[1].legend(frameon=False)
fig.tight_layout()
save(fig, "timing")
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for d, label, c in zip(scans, labels, C, strict=True):
    axes[0].plot(d["time"] - d["time"][0], d["points"], lw=0.8, color=c, label=label)
    axes[1].hist(
        d["condition"],
        bins=np.geomspace(1, max(float(q["condition"].max()) for q in scans) * 1.01, 60),
        histtype="step",
        lw=2,
        color=c,
        label=label,
        density=True,
    )
axes[0].set(xlabel="Elapsed time [s]", ylabel="Detections per scan")
axes[0].legend(frameon=False)
axes[1].set(
    xlabel="IRLS-weighted LOS condition number", ylabel="Density", xscale="log", yscale="log"
)
axes[1].legend(frameon=False)
fig.tight_layout()
save(fig, "support")
p = register(raw[0] / "3_RADAR/PCD/000700.pcd")
cloud = read_pcd(p)
xyz = np.column_stack([cloud[k] for k in ["x", "y", "z"]]).astype(float)
d = cloud["doppler"].astype(float)
u = xyz / np.linalg.norm(xyz, axis=1)[:, None]
v = np.array([scans[0][700][a] for a in ["vx", "vy", "vz"]])
res = d + u @ v
fig = plt.figure(figsize=(12, 5.7), facecolor=NAVY)
ax = fig.add_subplot(111, projection="3d", facecolor=NAVY)
keep = np.linalg.norm(xyz, axis=1) < 100
im = ax.scatter(
    xyz[keep, 2],
    xyz[keep, 0],
    -xyz[keep, 1],
    c=d[keep],
    cmap="turbo",
    s=5,
    alpha=0.9,
    rasterized=True,
)
ax.set(xlabel="Native z [m]", ylabel="Native x [m]", zlabel="Native −y [m]")
ax.view_init(24, -63)
ax.set_box_aspect((2, 1, 0.65))
for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
    axis.label.set_color("white")
    axis.set_pane_color((0.09, 0.20, 0.27, 1))
    axis._axinfo["grid"]["color"] = (0.6, 0.7, 0.8, 0.18)
ax.tick_params(colors="white", labelsize=10)
bar = fig.colorbar(im, ax=ax, shrink=0.7, pad=0.08, label="Named Doppler [m/s]")
bar.ax.tick_params(colors="white")
bar.ax.yaxis.label.set_color("white")
fig.subplots_adjust(left=0, right=0.95, bottom=0, top=1)
save(fig, "cloud3d")
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
im = axes[0].scatter(
    xyz[keep, 0],
    xyz[keep, 2],
    c=np.abs(res[keep]),
    s=4,
    cmap="magma_r",
    vmin=0,
    vmax=2,
    rasterized=True,
)
axes[0].set(xlabel="Native x [m]", ylabel="Native z [m]")
axes[0].set_aspect("equal", adjustable="datalim")
fig.colorbar(im, ax=axes[0], label="Absolute static-model residual [m/s]")
axes[1].hist(res, bins=np.linspace(res.min(), res.max(), 140), color=C[0])
axes[1].axvline(-0.5, color=C[1], ls="--")
axes[1].axvline(0.5, color=C[1], ls="--")
axes[1].set(xlabel="d + uᵀv Cauchy [m/s]", ylabel="Detections")
fig.tight_layout()
save(fig, "residuals")
fig, ax = plt.subplots(figsize=(11, 4))
names = ["SNAIL Dec 08", "SNAIL Jan 13", "SNAIL Dec 13", "MSC Urban A0"]
vals = [2.658, 3.403, 2.899, 32.322]
bars = ax.barh(names, vals, color=["#B7C9CD"] * 3 + [C[1]], height=0.55)
ax.bar_label(bars, fmt="%.2f%%", padding=6)
ax.set(xlabel="Reflection-weighted residual proxy >0.5 m/s [%]", xlim=(0, 38))
ax.invert_yaxis()
save(fig, "outliers")
register(ROOT / "results/20261116-scene-statistics-01/report.json")
fig, axes = plt.subplots(2, 1, figsize=(11, 4.3), sharex=True)
loop = scans[1]
t = loop["time"] - loop["time"][0]
fail = (
    np.logical_not(loop["converged"])
    if loop["converged"].dtype.kind == "b"
    else loop["converged"] == "False"
)
# genfromtxt parses this CSV column as bool; preserve the exact saved status.
if loop["converged"].dtype.kind in "US":
    fail = loop["converged"] == "False"
assert fail.sum() == 79
axes[0].plot(t, loop["iterations"], color=C[0], lw=0.6)
axes[0].scatter(t[fail], loop["iterations"][fail], color=C[1], s=8)
axes[0].axhline(200, color=C[1], ls="--")
axes[0].set(ylabel="IRLS iterations")
axes[1].plot(t, loop["speed"], color=C[0])
axes[1].axvspan(
    t[np.flatnonzero(fail)[0]], t[-1], color=C[1], alpha=0.15, label="After first rejected scan"
)
axes[1].set(xlabel="Elapsed time [s]", ylabel="Radar speed [m/s]")
axes[1].legend(frameon=False)
fig.tight_layout()
save(fig, "admission")
fig, ax = plt.subplots(figsize=(11, 3.8))
x = np.arange(2)
width = 0.3
for shift, vals, c, name in [
    (-0.15, [20.239, 37.574], C[0], "Original 5 s"),
    (0.15, [17.083, 58.770], C[1], "Frozen 20 s"),
]:
    bars = ax.bar(x + shift, vals, width, color=c, label=name)
    ax.bar_label(bars, fmt="%.2f", padding=3)
ax.set(
    xticks=x,
    xticklabels=["Horizontal RMS", "Height RMS"],
    ylabel="Initial-gauge position RMS [m]",
    ylim=(0, 70),
)
ax.legend(frameon=False)
save(fig, "transfer")
closure = register(ROOT / "results/20261117-msc-study-closure-01/findings.md").read_text()
for value in ["20.239", "17.083", "37.574", "58.770"]:
    assert value in closure, f"Transfer value absent from closure findings: {value}"
scene = report("20261116-scene-statistics-01")
np.testing.assert_allclose(
    [q["point_weighted_percent"]["0.5"] for q in scene["recordings"]],
    [2.6580160561607458, 3.403, 2.899, 32.322],
    atol=0.001,
)
for p in (HERE / "assets").glob("*"):
    register(p)
register(HERE / "main.tex")
register(Path(__file__).resolve())
(HERE / "evidence_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print("Nine scientific figures; 79 failed Loop scans reproduced from saved status.")
