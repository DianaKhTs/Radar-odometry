"""Plot saved RaDICaL nonzero-Doppler paths without stitching unsupported gaps."""

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dsp_project.planar_velocity import integrate_planar_segments

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUN = ROOT / "results/20261117-radical-planar-02"
KEY = "nonzero_diagnostic"
COLORS = {"bartlett": "#087F8C", "capon": "#B56B38"}
plt.rcParams.update(
    {
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.15,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.bbox": "tight",
    }
)


def save(fig, name):
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(HERE / f"{name}.{ext}", dpi=220)
    plt.close(fig)


def decorate_xy(ax):
    ax.set(xlabel="Local world x [m]", ylabel="Local world y [m]")
    ax.set_aspect("equal", adjustable="datalim")


def main():
    source = [
        RUN / "report.json",
        RUN / "diagnostics/report.json",
        RUN / "diagnostics/matched_paths.npz",
        Path(__file__).resolve(),
        ROOT / "src/dsp_project/planar_velocity.py",
        ROOT / "scripts/diagnose_radical_planar.py",
    ]
    report = json.loads(source[0].read_text())
    expected = json.loads(source[1].read_text())["matched_conditional_paths"][KEY]
    cfg = report["config"]
    data, summary = {}, {}
    for model in COLORS:
        path = RUN / f"{model}_paths.npz"
        source.append(path)
        with np.load(path) as z:
            t, v, yaw, p, segments = [
                z[f"{KEY}_{k}"].copy() for k in ["time", "velocity", "yaw", "positions", "segment"]
            ]
        ok = segments >= 0
        again, ids = integrate_planar_segments(t, v, yaw, ok, max_gap=cfg["maximum_radar_gap_s"])
        np.testing.assert_array_equal(again, p)
        np.testing.assert_array_equal(ids, segments)
        assert ok.sum() == report["models"][model]["fits"][f"{KEY}/cauchy"]["accepted"]
        unique, counts = np.unique(segments[ok], return_counts=True)
        longest = segments == unique[np.argmax(counts)]
        np.testing.assert_array_equal(p[longest][0], [0, 0])
        data[model] = dict(t=t, v=v, yaw=yaw, p=p, segments=segments, ok=ok, longest=longest)
        summary[model] = {
            "accepted_frames": int(ok.sum()),
            "total_frames": len(t),
            "admission_fraction": float(ok.mean()),
            "segments": len(unique),
            "longest_interval_s": t[longest][[0, -1]].tolist(),
            "longest_duration_s": float(np.ptp(t[longest])),
            "longest_endpoint_m": p[longest][-1].tolist(),
        }
    b, c = data.values()
    np.testing.assert_array_equal(b["t"], c["t"])
    np.testing.assert_array_equal(b["yaw"], c["yaw"])
    common = b["ok"] & c["ok"]
    pair = {}
    for model, d in data.items():
        p, ids = integrate_planar_segments(
            d["t"], d["v"], d["yaw"], common, max_gap=cfg["maximum_radar_gap_s"]
        )
        unique, counts = np.unique(ids[ids >= 0], return_counts=True)
        longest = ids == unique[np.argmax(counts)]
        pair[model] = p[longest]
        clock = d["t"][longest]
    with np.load(source[2]) as z:
        np.testing.assert_array_equal(clock, z[f"{KEY}_time"])
        for model in data:
            np.testing.assert_array_equal(pair[model], z[f"{KEY}_{model}_xy"])
    separation = np.linalg.norm(pair["bartlett"] - pair["capon"], axis=1)
    rms = float(np.sqrt(np.mean(separation**2)))
    np.testing.assert_allclose(
        rms, expected["between_model_path_rms_difference_m"], rtol=0, atol=1e-12
    )
    np.testing.assert_allclose([clock[0], clock[-1]], expected["interval_s"], rtol=0, atol=1e-12)
    summary["common_segment"] = {**expected, "endpoint_separation_m": float(separation[-1])}

    fig, axes = plt.subplots(1, 2, figsize=(12, 6), layout="constrained")
    for model, p in pair.items():
        axes[0].plot(*p.T, color=COLORS[model], lw=2, label=model.title())
        axes[0].scatter(*p[-1], color=COLORS[model], marker="X", s=50)
    axes[0].scatter(0, 0, color="black", s=30, label="Local start")
    decorate_xy(axes[0])
    axes[0].set_title(
        f"Longest common segment: {clock[0]:.2f}-{clock[-1]:.2f} s\n"
        f"{np.ptp(clock):.2f} s, {len(clock)} matched radar frames"
    )
    axes[0].legend(frameon=False)
    axes[1].plot(clock - clock[0], separation, color="#7857A5", lw=2)
    axes[1].set(
        xlabel="Time from common segment start [s]",
        ylabel="Between-method position separation [m]",
        title=f"Internal agreement: RMS {rms:.3f} m\nEndpoint separation {separation[-1]:.3f} m",
    )
    axes[1].set_ylim(bottom=0)
    fig.suptitle("Restored RaDICaL exports | zero-Doppler-removal trajectory attempt", fontsize=16)
    fig.supxlabel(
        "Cauchy planar radar velocity + nominal raw-gyro yaw; local radar-origin paths.\n"
        "No trajectory ground truth; agreement is not an accuracy measurement. "
        "Mounting, yaw sign and bias remain unverified.",
        fontsize=10,
    )
    save(fig, "matched_nonzero_trajectories")

    fig = plt.figure(figsize=(13, 8), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 0.38])
    for col, (model, d) in enumerate(data.items()):
        ax = fig.add_subplot(grid[0, col])
        p, time = d["p"][d["longest"]], d["t"][d["longest"]]
        ax.plot(*p.T, color=COLORS[model], lw=2)
        ax.scatter(0, 0, color="black", s=30, label="Local start")
        ax.scatter(*p[-1], color=COLORS[model], marker="X", s=65, label="Segment end")
        decorate_xy(ax)
        ax.set_title(
            f"{model.title()} | longest individual segment\n"
            f"{time[0]:.2f}-{time[-1]:.2f} s ({np.ptp(time):.2f} s)"
        )
        ax.legend(frameon=False)
    ax = fig.add_subplot(grid[1, :])
    for row, (model, d) in enumerate(data.items()):
        for segment in np.unique(d["segments"][d["ok"]]):
            t = d["t"][d["segments"] == segment]
            ax.plot(
                t,
                np.full(len(t), row),
                color=COLORS[model],
                lw=6,
                solid_capstyle="butt",
                marker="|",
                markersize=7,
            )
    ax.set(
        yticks=[0, 1],
        yticklabels=["Bartlett", "Capon"],
        ylim=(-0.5, 1.5),
        xlim=(b["t"][0], b["t"][-1]),
        xlabel="Time from radar recording start [s]",
        title=f"Supported local segments over {b['t'][-1]:.2f} s; "
        f"frame admission {b['ok'].mean():.1%} / {c['ok'].mean():.1%}",
    )
    fig.suptitle(
        "Zero-Doppler removal | segmented reconstruction, not a complete route", fontsize=16
    )
    fig.supxlabel(
        "Top panels cover DIFFERENT intervals and have independent local position origins.\n"
        "Invalid fits or gaps >0.25 s split paths; no gap bridging or zero-velocity filling. "
        "No trajectory ground truth.",
        fontsize=10,
    )
    save(fig, "nonzero_segment_coverage")
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (HERE / "evidence_manifest.json").write_text(
        json.dumps(
            {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source},
            indent=2,
        )
        + "\n"
    )
    print(
        "PASS: both saved segmented trajectories replay exactly; common segment, "
        "admission and discrepancy match research outputs. No fits rerun."
    )


if __name__ == "__main__":
    main()
