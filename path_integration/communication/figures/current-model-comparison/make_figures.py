"""Compare saved offline reconstructions; reuse frozen research evaluation."""

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.spatial.transform import Rotation

from dsp_project.evaluation import evaluate_positions, horizontal_metrics
from dsp_project.mscrad4r import geodetic_enu, load_export

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
METHODS = {
    "control": ("Quality-adaptive control", "#D87336", "-"),
    "minimum_cost": ("Minimum Cauchy cost", "#7857A5", ":"),
    "spatial_support": ("Spatial support (= temporal + spatial)", "#087F8C", "-"),
}
REF = "#293D48"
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


def load_sequence(seq: str, sources: set[Path]) -> dict:
    run = ROOT / f"results/20261117-msc-hypothesis-{seq}-01"
    bridge = ROOT / f"results/20261117-msc-bridge-{seq}-01/report.json"
    offline = ROOT / f"results/20261117-msc-offline-{seq}-01/report.json"
    cascade = ROOT / f"results/20261117-msc-recovery-{seq}-01/cascade.npz"
    reference = ROOT / f"data/raw/mscrad4r/{seq.upper()}_A0/4_NAVIGATION/RTK_GPS.txt"
    sources.update(
        [run / "report.json", run / "verification.json", bridge, offline, cascade, reference]
    )
    report = json.loads((run / "report.json").read_text())
    verification = json.loads((run / "verification.json").read_text())
    calibration = json.loads(bridge.read_text())["calibration"]
    yaw = json.loads(offline.read_text())["fixed_scoring_yaw_rad"]
    with np.load(cascade) as z:
        quat = z["quaternion_xyzw"].copy()
    rt, fixes = load_export(reference, 6)
    ref = geodetic_enu(fixes)
    up = np.array(calibration["T_imu_radar"])[:3, :3] @ [0, 0, 1]
    data = {}
    for name in [*METHODS, "temporal_spatial"]:
        path = run / f"{name}.npz"
        sources.add(path)
        with np.load(path) as z:
            time, position, choice = z["time"], z["position"], z["choice"]
            metrics, aligned = evaluate_positions(
                time,
                position,
                Rotation.from_quat(quat[: len(time)]),
                rt,
                ref,
                up,
                initial_yaw_rad=yaw,
            )
            metrics.update(horizontal_metrics(aligned))
            saved = report["cases"][name]["metrics"]
            for key in ["horizontal_rmse_m", "horizontal_endpoint_m", "horizontal_yaw_ate_m"]:
                np.testing.assert_allclose(metrics[key], saved[key], rtol=0, atol=1e-12)
            np.testing.assert_allclose(
                metrics["horizontal_increment_rmse_m"]["1"],
                saved["horizontal_increment_rmse_m"]["1"],
                rtol=0,
                atol=1e-12,
            )
            error = aligned["initial_aligned"] - aligned["reference"]
            height_rms = float(np.sqrt(np.mean(error[:, 2] ** 2)))
            np.testing.assert_allclose(
                height_rms, verification["height_rms_m"][name], rtol=0, atol=1e-12
            )
            assert int(np.sum(choice != 0)) == report["cases"][name]["changed_frames"]
            data[name] = dict(
                aligned=aligned,
                error=error,
                metrics=metrics,
                height_rms_m=height_rms,
                position=position.copy(),
                choice=choice.copy(),
            )
    for key in ["position", "choice"]:
        np.testing.assert_array_equal(data["spatial_support"][key], data["temporal_spatial"][key])
        if seq == "urban":
            for name in METHODS:
                np.testing.assert_array_equal(data["control"][key], data[name][key])
    for name in data:
        for key in ["time", "reference"]:
            np.testing.assert_array_equal(
                data[name]["aligned"][key], data["control"]["aligned"][key]
            )
    return data


def handles(reference: bool = True) -> list:
    result = [Line2D([], [], color=REF, ls="--", lw=2, label="RTK reference")] if reference else []
    return result + [Line2D([], [], color=c, ls=s, lw=2, label=n) for n, c, s in METHODS.values()]


def save(fig, name: str):
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(HERE / f"{name}.{ext}", dpi=220)
    plt.close(fig)


def heading(fig, title: str):
    """Reserve a header band for separate title and shared legend."""
    fig.set_layout_engine("constrained", rect=(0, 0, 1, 0.86))
    fig.text(0.5, 0.99, title, ha="center", va="top", fontsize=17)
    fig.legend(
        handles=handles(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.95),
        ncols=2,
        frameon=False,
        fontsize=11,
    )


def main():
    sources = {
        Path(__file__).resolve(),
        ROOT / "src/dsp_project/evaluation.py",
        ROOT / "src/dsp_project/mscrad4r.py",
        ROOT / "configs/msc_doppler_hypotheses.json",
        ROOT / "configs/msc_velocity_bridge.json",
    }
    data = {s: load_sequence(s, sources) for s in ["loop", "urban"]}
    fig, axes = plt.subplots(1, 2, figsize=(13, 7.6), layout="constrained")
    for ax, (seq, models) in zip(axes, data.items(), strict=True):
        base = models["control"]["aligned"]
        origin = base["reference"][0]
        ref = base["reference"] - origin
        ax.plot(ref[:, 0], ref[:, 1], color=REF, ls="--", lw=2)
        for name, (_, color, style) in METHODS.items():
            p = models[name]["aligned"]["initial_aligned"] - origin
            ax.plot(p[:, 0], p[:, 1], color=color, ls=style, lw=1.8)
            ax.scatter(p[-1, 0], p[-1, 1], color=color, marker="X", s=45, zorder=5)
        ax.scatter(0, 0, color="black", s=26, zorder=6)
        ax.scatter(ref[-1, 0], ref[-1, 1], facecolor="white", edgecolor=REF, s=45, zorder=6)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set(
            xlabel="East relative to evaluation start [m]",
            ylabel="North relative to evaluation start [m]",
        )
        m = models["spatial_support"]["metrics"]
        ax.set_title(
            f"{seq.title()} A0 | {m['duration_s']:.2f} s, {m['reference_distance_m'] / 1000:.3f} km"
        )
        if seq == "loop":
            note = "Horizontal RMS: 32.51 -> 26.17 m\n221 velocity observations changed"
        else:
            note = "All four model trajectories coincide exactly\nHorizontal RMS: 3.44 m"
        ax.text(
            0.03,
            0.04,
            note,
            transform=ax.transAxes,
            fontsize=11,
            bbox=dict(facecolor="white", alpha=0.9, edgecolor="none"),
        )
    heading(fig, "MSC-RAD4R | offline trajectory reconstruction versus RTK")
    fig.supxlabel(
        "Frozen initial 2 s yaw + translation scoring gauge; no scale fit. "
        "Black dot: start; X: estimated end; open circle: RTK end.\n"
        "Both recordings are development data; "
        "temporal + spatial is exactly equal to spatial support.",
        fontsize=10,
    )
    save(fig, "trajectory_overlays")

    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    for row, (seq, models) in enumerate(data.items()):
        aligned = models["control"]["aligned"]
        t = aligned["time"]
        elapsed = t - t[0]
        ref = aligned["reference"]
        axes[row, 1].plot(elapsed, ref[:, 2] - ref[0, 2], color=REF, ls="--", lw=2)
        for name, (_, color, style) in METHODS.items():
            e = models[name]["error"]
            axes[row, 0].plot(elapsed, np.linalg.norm(e[:, :2], axis=1), color=color, ls=style)
            axes[row, 1].plot(
                elapsed,
                models[name]["aligned"]["initial_aligned"][:, 2] - ref[0, 2],
                color=color,
                ls=style,
            )
            starts = np.arange(t[0], t[-1] - 1, 1.0)
            delta = np.column_stack(
                [np.interp(starts + 1, t, c) - np.interp(starts, t, c) for c in e[:, :2].T]
            )
            norms = np.linalg.norm(delta, axis=1)
            np.testing.assert_allclose(
                np.sqrt(np.mean(norms**2)),
                models[name]["metrics"]["horizontal_increment_rmse_m"]["1"],
                rtol=0,
                atol=1e-12,
            )
            axes[row, 2].plot(starts - t[0], norms, color=color, ls=style)
        b, s = models["control"], models["spatial_support"]
        titles = [
            f"{seq.title()} | horizontal position error\n"
            f"RMS {b['metrics']['horizontal_rmse_m']:.2f} -> "
            f"{s['metrics']['horizontal_rmse_m']:.2f} m",
            f"{seq.title()} | relative height\n"
            f"Height RMS {b['height_rms_m']:.2f} -> {s['height_rms_m']:.2f} m",
            f"{seq.title()} | 1 s horizontal increment error\n"
            f"RMS {b['metrics']['horizontal_increment_rmse_m']['1']:.3f} -> "
            f"{s['metrics']['horizontal_increment_rmse_m']['1']:.3f} m",
        ]
        for col, ax in enumerate(axes[row]):
            ax.set(
                xlabel="Time from evaluation start [s]",
                title=titles[col],
                ylabel="Relative height [m]" if col == 1 else "Error norm [m]",
            )
    heading(fig, "Accuracy diagnostics | horizontal gains, remaining vertical drift")
    fig.supxlabel(
        "Title values: quality-adaptive control -> spatial support. "
        "All Urban curves coincide; temporal + spatial equals spatial support.\n"
        "Same frozen scoring alignment and interval for every model; "
        "1 s increments sampled at 1 s spacing.",
        fontsize=10,
    )
    save(fig, "trajectory_diagnostics")
    summary = {
        seq: {
            name: {
                "metrics": d["metrics"],
                "height_rms_m": d["height_rms_m"],
                "changed_observations": int(np.sum(d["choice"] != 0)),
            }
            for name, d in models.items()
        }
        for seq, models in data.items()
    }
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (HERE / "evidence_manifest.json").write_text(
        json.dumps(
            {
                str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(sources)
            },
            indent=2,
        )
        + "\n"
    )
    print(
        "PASS: 8 saved trajectory evaluations, metrics, height, intervals, "
        "1 s errors and coincident-model assertions. No estimators run."
    )


if __name__ == "__main__":
    main()
