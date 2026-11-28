"""Plot saved gyro calibration replays in their original scoring gauge."""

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
RESULTS = ROOT / "results"
PREFIX = "20261117-msc-"
RTK = "#263943"
CONTROL = "#bd6138"
PREFERRED = "#087f8c"
OTHER = "#7756a5"


def read_report(run):
    return json.loads((RESULTS / f"{PREFIX}{run}/report.json").read_text())


def load_scored_paths(sequence, run, methods):
    folder = RESULTS / f"{PREFIX}{run}"
    report = read_report(run)
    calibration = read_report(f"stop-{sequence.lower()}-03")["calibration"]
    yaw = (
        read_report("offline-loop-01")["fixed_scoring_yaw_rad"]
        if sequence == "Loop"
        else report["scoring_yaw_rad"]
    )
    forward = np.array(calibration["T_imu_radar"])[:3, :3] @ [0, 0, 1]
    rt, fix = load_export(
        ROOT / f"data/raw/mscrad4r/{sequence.upper()}_A0/4_NAVIGATION/RTK_GPS.txt", 6
    )
    ref = geodetic_enu(fix)
    rows = {}
    for method in methods:
        if sequence == "Loop" and method == "fixed_moderate":
            followup = RESULTS / f"{PREFIX}horizontal-followup-03"
            path_file = followup / "loop_fixed_moderate.npz"
            saved = read_report("horizontal-followup-03")["loop"]["cases"][method]
        else:
            path_file = folder / f"{method}.npz"
            case = report["cases"][method]
            saved = case.get("full_radar_metrics", case)
        with np.load(path_file) as path:
            t, p, q = (path[key] for key in ("time", "position", "quaternion_xyzw"))
        metrics, aligned = evaluate_positions(
            t, p, Rotation.from_quat(q), rt, ref, forward, initial_yaw_rad=yaw
        )
        metrics.update(horizontal_metrics(aligned))
        error = aligned["initial_aligned"] - aligned["reference"]
        metrics["height_rms_m"] = float(np.sqrt(np.mean(error[:, 2] ** 2)))
        for key in ("horizontal_rmse_m", "height_rms_m", "horizontal_endpoint_m", "duration_s"):
            if key in saved:
                np.testing.assert_allclose(metrics[key], saved[key], rtol=0, atol=1e-8)
        if rows:
            for key in ("time", "reference"):
                np.testing.assert_array_equal(aligned[key], rows["control"][0][key])
        rows[method] = (aligned, metrics)
    return rows


def plot_sequence(sequence, run, methods):
    rows = load_scored_paths(sequence, run, methods)
    report = read_report(run)

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.16,
            "svg.fonttype": "none",
        }
    )
    fig = plt.figure(figsize=(13, 7), layout="constrained")
    fig.set_layout_engine("constrained", rect=(0, 0, 1, 0.84))
    grid = fig.add_gridspec(2, 2)
    xy = fig.add_subplot(grid[:, 0])
    height = fig.add_subplot(grid[0, 1])
    err = fig.add_subplot(grid[1, 1], sharex=height)
    control, base = rows["control"]
    clock = control["time"] - control["time"][0]
    origin = control["reference"][0]
    truth = control["reference"] - origin
    xy.plot(*truth[:, :2].T, color=RTK, ls="--", lw=2.0)
    xy.scatter(*truth[-1, :2], facecolor="white", edgecolor=RTK, s=44, zorder=8)
    height.plot(clock, truth[:, 2], color=RTK, ls="--", lw=2.0)
    handles = [Line2D([], [], color=RTK, ls="--", lw=2, label="RTK reference")]
    for method, (label, color, style) in methods.items():
        aligned, metrics = rows[method]
        p = aligned["initial_aligned"] - origin
        delta = p - truth
        lw = 2.0 if color == PREFERRED else 1.5
        xy.plot(*p[:, :2].T, color=color, ls=style, lw=lw)
        xy.scatter(*p[-1, :2], color=color, marker="X", s=48, zorder=7)
        height.plot(clock, p[:, 2], color=color, ls=style, lw=lw)
        err.plot(clock, np.linalg.norm(delta[:, :2], axis=1), color=color, ls=style, lw=lw)
        handles.append(Line2D([], [], color=color, ls=style, lw=lw, label=label))
    xy.scatter(0, 0, color=RTK, s=24, zorder=9)
    xy.set(
        xlabel="East from start [m]",
        ylabel="North from start [m]",
        title="Horizontal trajectory",
    )
    xy.set_aspect("equal", adjustable="datalim")
    selected = rows[next(k for k, v in methods.items() if v[1] == PREFERRED)][1]
    height.set(
        ylabel="Height from start [m]",
        title=f"Height RMS  {base['height_rms_m']:.2f} → {selected['height_rms_m']:.2f} m",
    )
    err.set(
        xlabel="Time from evaluation start [s]",
        ylabel="Horizontal error [m]",
        title=f"Horizontal RMS  {base['horizontal_rmse_m']:.2f} → "
        f"{selected['horizontal_rmse_m']:.2f} m",
        ylim=(0, None),
    )
    if sequence == "Loop":
        activation = report["activation"] - control["time"][0]
        for ax in (height, err):
            ax.axvline(activation, color="#657179", lw=1, ls=":")
        note = f"Dotted vertical line marks stop correction at {activation:.1f} s."
    else:
        note = "Transferred gyro offset is applied from Urban startup."
    fig.text(
        0.5,
        0.98,
        f"MSC-RAD4R {sequence} A0  |  Gyro calibration replay",
        ha="center",
        va="top",
        fontsize=17,
    )
    fig.text(
        0.5,
        0.932,
        f"{base['duration_s']:.2f} s scored  ·  "
        f"{base['reference_distance_m'] / 1000:.3f} km RTK distance",
        ha="center",
        va="top",
        fontsize=10,
    )
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.902), ncols=2, frameon=False
    )
    fig.supxlabel(
        "Shared scoring yaw and start translation, unit scale. "
        "Dot = start, crosses = model ends, open circle = RTK end.\n"
        f"{note} Trajectories use offline velocity smoothing.",
        fontsize=9,
    )
    for extension in ("png", "svg"):
        fig.savefig(HERE / f"{sequence.lower()}_a0_trajectories.{extension}", dpi=220)
    plt.close(fig)
    return {method: metrics for method, (_, metrics) in rows.items()}


def plot_side_by_side():
    fig, axes = plt.subplots(1, 2, figsize=(12, 7), layout="constrained")
    fig.set_layout_engine("constrained", rect=(0, 0, 1, 0.87))
    sequences = [
        ("Loop", "stop-loop-03", "fixed_moderate", "First-stop correction + fixed smoothing"),
        ("Urban", "bias-transfer-urban-01", "loop_full", "Loop gyro offset applied at startup"),
    ]
    styles = [
        ("RTK reference", RTK, "--"),
        ("Before calibration", CONTROL, "-."),
        ("Calibrated + adaptive smoothing (Loop)", OTHER, ":"),
        ("Preferred model", PREFERRED, "-"),
    ]
    for ax, (sequence, run, best, description) in zip(axes, sequences, strict=True):
        previous = ("full_bias_tilt",) if sequence == "Loop" else ()
        rows = load_scored_paths(sequence, run, ("control", *previous, best))
        baseline, base_metrics = rows["control"]
        calibrated, best_metrics = rows[best]
        origin = baseline["reference"][0]
        paths = [baseline["reference"], baseline["initial_aligned"]]
        paths.extend(rows[key][0]["initial_aligned"] for key in previous)
        paths.append(calibrated["initial_aligned"])
        panel_styles = styles if previous else [styles[0], styles[1], styles[-1]]
        for path, (_, color, style) in zip(paths, panel_styles, strict=True):
            xy = path[:, :2] - origin[:2]
            ax.plot(*xy.T, color=color, ls=style, lw=1.8)
            if color == RTK:
                ax.scatter(*xy[-1], facecolor="white", edgecolor=color, s=39, zorder=7)
            else:
                markers = {CONTROL: "+", OTHER: "^", PREFERRED: "x"}
                ax.scatter(*xy[-1], color=color, marker=markers[color], s=43, zorder=8)
        ax.scatter(0, 0, color=RTK, s=23, zorder=9)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set(xlabel="East from start [m]", ylabel="North from start [m]")
        scores = [base_metrics["horizontal_rmse_m"]]
        scores.extend(rows[key][1]["horizontal_rmse_m"] for key in previous)
        scores.append(best_metrics["horizontal_rmse_m"])
        rms = " → ".join(f"{score:.3f}" for score in scores)
        ax.set_title(f"{sequence} A0\n{description}\nHorizontal RMS  {rms} m", fontsize=12)
    fig.text(
        0.5,
        0.98,
        "MSC-RAD4R horizontal trajectory reconstruction",
        ha="center",
        va="top",
        fontsize=17,
    )
    fig.legend(
        handles=[Line2D([], [], color=c, ls=s, lw=2, label=n) for n, c, s in styles],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncols=2,
        frameon=False,
    )
    fig.supxlabel(
        "Matched scoring interval and fixed yaw per recording. Equal axis scales within each map.\n"
        "Dot = start. Endpoints are marked by an open circle (RTK), + (before calibration), "
        "△ (adaptive) and × (preferred).",
        fontsize=9,
    )
    for extension in ("png", "svg"):
        fig.savefig(HERE / f"loop_urban_before_after.{extension}", dpi=220)
    plt.close(fig)


def main():
    control = ("Zero-offset control", CONTROL, "-.")
    plot_sequence(
        "Loop",
        "stop-loop-03",
        {
            "control": control,
            "full_bias": ("First-stop full gyro offset", OTHER, ":"),
            "full_bias_tilt": ("First-stop full gyro offset + tilt", PREFERRED, "-"),
        },
    )
    plot_sequence(
        "Urban",
        "bias-transfer-urban-01",
        {
            "control": control,
            "loop_transverse": ("Loop transverse offset", OTHER, ":"),
            "loop_full": ("Loop full gyro offset", PREFERRED, "-"),
        },
    )
    plot_side_by_side()
    print("Verified seven saved trajectories against matched RTK, RMS and endpoint scores.")


if __name__ == "__main__":
    main()
