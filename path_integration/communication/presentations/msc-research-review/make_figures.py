"""Build slide figures and tables from the pinned MSC and RaDICaL evidence."""

import csv
import importlib.util
import json
from hashlib import sha256
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter

from dsp_project.doppler_hypotheses import hypothesis_evidence
from dsp_project.mscrad4r import geodetic_enu, load_export
from dsp_project.pcd import read_pcd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = ROOT / "results"
RAW = ROOT / "data/raw/mscrad4r"
BENCHMARK = RESULTS / "msc-competitor-replays"
BATCH = RESULTS / "20261118-msc-endpoint-model-01"
ACCEL = RESULTS / "20261119-msc-accelerometer-01"
ROLL = RESULTS / "20261118-msc-fixed-lag-selected-01"
COMPONENT = RESULTS / "20261118-msc-components-02"
POLICY = "seed8-lag3-final1"

SCENES = {"urban": "Urban A0", "loop": "Loop A0", "b0": "Loop B0"}
RECOVERY = {
    "urban": RESULTS / "20261117-msc-recovery-urban-01",
    "loop": RESULTS / "20261117-msc-recovery-loop-01",
    "b0": RESULTS / "20261118-msc-loop-b0-validation-01/recovery",
}
AUDIT = {
    "urban": "20261116-msc-urban-a0-audit-03",
    "loop": "20261117-msc-loop-audit-01",
    "b0": "20261118-msc-loop-b0-full-audit-01",
}
INK, TEAL, RUST, BLUE = "#152c3c", "#087f79", "#ba541e", "#426baf"
GRAY, GRID = "#5b7080", "#dae5e8"
OUR = {
    "full_memory": ("Batch + gravity", BLUE, "-."),
    "bounded_memory": ("Rolling + gravity", TEAL, "-"),
    "bounded_no_accelerometer": ("Rolling + nominal level", RUST, "--"),
    "direct": ("Direct integration", "#80508f", (0, (1.5, 2.0))),
}
EXTERNAL = {
    "go_rio": ("Go-RIO", "#455975", "s"),
    "efear": ("EFEAR-4D", "#946528", "^"),
    "dero": ("DeRO", "#725493", "v"),
    "4dradarslam": ("4DRadarSLAM", "#8c4656", "D"),
    "ekf_rio": ("EKF-RIO", "#283440", "x"),
}
plt.rcParams.update(
    {
        "font.size": 10,
        "font.family": "DejaVu Sans",
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#b0c1c8",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.65,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    }
)


def read(path):
    return json.loads(path.read_text())


def save(fig, name):
    fig.savefig(HERE / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def reference(tag):
    base = RAW / SCENES[tag].upper().replace(" ", "_")
    clock, fixes = load_export(base / "4_NAVIGATION/RTK_GPS.txt", 6)
    return clock, geodetic_enu(fixes)[:, :2]


def legend(fig, handles):
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        frameon=False,
        ncols=len(handles),
        fontsize=9.5,
        columnspacing=1.4,
    )


def route_axes(ax):
    ax.set_aspect("equal", adjustable="box")
    ax.tick_params(labelsize=8.5)
    ax.locator_params(nbins=5)


def start_end(ax, xy):
    ax.scatter(*xy[0], marker="o", s=20, c=INK, zorder=6)
    ax.scatter(*xy[-1], marker="o", s=30, facecolor="white", edgecolor=INK, zorder=6)


def drive_audit(rolling):
    routes, map_axes = plt.subplots(1, 3, figsize=(10.7, 3.55), layout="constrained")
    routes.set_layout_engine("constrained", rect=(0.008, 0.02, 0.98, 0.90))
    events, time_axes = plt.subplots(3, 1, figsize=(10.6, 3.55), layout="constrained")
    events.set_layout_engine("constrained", rect=(0.008, 0.02, 0.98, 0.87))
    totals = {}
    for col, (tag, label) in enumerate(SCENES.items()):
        rt, ref = reference(tag)
        rel = ref - ref[0]
        ax = map_axes[col]
        ax.plot(*rel.T, lw=2.1, color=TEAL)
        start_end(ax, rel)
        route_axes(ax)
        ax.set(title=label, xlabel="East [m]")
        if col == 0:
            ax.set_ylabel("North [m]")

        with (RECOVERY[tag] / "scan_status.csv").open() as file:
            rows = list(csv.DictReader(file))
        audit = read(RESULTS / AUDIT[tag] / "report.json")
        t_abs = np.array([float(row["time"]) for row in rows])
        t = t_abs - t_abs[0]
        initial = np.array([row["original_converged"] == "True" for row in rows])
        rejected = np.array([row["cascade"] == "rejected" for row in rows])
        assert not np.any(initial & rejected)
        assert len(t) == audit["scans_checked"]
        assert initial.sum() == audit["summary"]["converged_scans"]
        np.testing.assert_allclose(np.diff(t_abs).max(), audit["radar"]["max_gap_s"], atol=1e-7)
        with np.load(ROLL / f"{tag}_{POLICY}.npz") as stream:
            start = float(stream["time"][0] - t_abs[0])
        totals[tag] = {
            "scans": len(t),
            "first_fail": int((~initial).sum()),
            "reject": int(rejected.sum()),
            "max_raw_gap": float(np.diff(t).max()),
            "score_start_from_first_radar": start,
            "max_accepted_gap": rolling[tag]["control"]["max_gap_s"]
            if "max_gap_s" in rolling[tag]["control"]
            else None,
        }
        ax = time_axes[col]
        ax.axvspan(0, start, fc="#e5edf0", ec="none", zorder=1)
        ax.scatter(
            t[~initial & ~rejected],
            np.full((~initial & ~rejected).sum(), 0.68),
            marker="|",
            color=BLUE,
            s=120,
            linewidths=1.2,
            zorder=3,
        )
        ax.scatter(
            t[rejected],
            np.full(rejected.sum(), 0.34),
            marker="|",
            color=RUST,
            s=120,
            linewidths=1.2,
            zorder=3,
        )
        ax.set(ylim=(0.11, 0.9), xlim=(0, 350), yticks=[])
        ax.set_ylabel(label, rotation=0, labelpad=33, va="center", fontweight="bold")
        ax.hlines(0.50, start, t[-1], lw=1.6, color="#a3b7bd")
        ax.scatter(t[-1], 0.50, color=GRAY, s=12, zorder=4)
        if col < 2:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel("Time from first radar scan [s]  ·  common time scale")
    legend(
        routes,
        [
            Line2D([], [], color=TEAL, lw=2, label="RTK reference (full export)"),
            Line2D([], [], marker="o", ls="", color=INK, label="Start"),
            Line2D([], [], marker="o", ls="", markerfacecolor="white", color=INK, label="Finish"),
        ],
    )
    legend(
        events,
        [
            Line2D(
                [], [], color=BLUE, marker="|", ls="", label="Recovered after first-fit failure"
            ),
            Line2D([], [], color=RUST, marker="|", ls="", label="Rejected after cascade"),
            Line2D([], [], color="#dce7ec", lw=7, label="Before model start"),
        ],
    )
    save(routes, "routes")
    save(events, "admission")
    return totals


def scan_modes():
    folder = RESULTS / "20261118-msc-endpoint-inputs-01/loop/hypotheses"
    with (
        np.load(folder / "candidates.npz") as data,
        np.load(RECOVERY["loop"] / "scan_velocities.npz") as clock,
    ):
        n = np.flatnonzero(data["time"] == clock["radar_time"][4054]).item()
        velocity = data["native"][n]
        saved = data["balanced"][n]
        assert data["valid"][n].all()
    with np.load(folder / "spatial_support.npz") as picks:
        assert picks["choice"][n] == 1
    cfg = read(folder / "report.json")["protocol"]
    data = read_pcd(RAW / "LOOP_A0/3_RADAR/PCD/004054.pcd")
    xyz = np.column_stack([data[k] for k in "xyz"]).astype(float)
    doppler = data["doppler"].astype(float)
    distance = np.linalg.norm(xyz, axis=1)
    azimuth = np.rad2deg(np.arctan2(xyz[:, 0], xyz[:, 2]))
    visible = distance <= 100
    mask = (abs(azimuth) <= 56.5) & (distance <= 400)
    fig, axes = plt.subplots(
        1, 2, figsize=(10.5, 3.15), sharex=True, sharey=True, layout="constrained"
    )
    scores = []
    for i, (ax, color, name) in enumerate(
        zip(axes, (RUST, TEAL), ("Original fit", "Temporal reseed"), strict=True)
    ):
        v = velocity[i]
        residual = doppler + (xyz / distance[:, None]) @ v
        support = abs(residual) <= cfg["support_band_m_s"]
        full = hypothesis_evidence(xyz, doppler, v, cfg)["balanced_fraction"]
        np.testing.assert_allclose(full, saved[i], rtol=0, atol=1e-12)
        cropped = hypothesis_evidence(xyz[mask], doppler[mask], v, cfg)["balanced_fraction"]
        ax.axvspan(-56.5, 56.5, color="#e8f4f2", zorder=0)
        background = visible & ~support
        foreground = visible & support
        ax.scatter(
            azimuth[background],
            distance[background],
            color="#8fa4ad",
            s=2,
            alpha=0.40,
            linewidths=0,
            rasterized=True,
        )
        ax.scatter(
            azimuth[foreground],
            distance[foreground],
            color=color,
            s=4,
            alpha=0.9,
            linewidths=0,
            rasterized=True,
        )
        ax.set(
            title=f"{name}   ·   native $v_z$ {v[2]:+.2f} m/s",
            xlim=(-180, 180),
            ylim=(0, 100),
            xticks=[-180, -90, 0, 90, 180],
            xlabel="Native azimuth [°]",
        )
        ax.text(
            -169,
            93,
            f"Full scan tile score  {full:.3f}",
            color=INK,
            fontsize=9.5,
            va="top",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.95, pad=3),
        )
        scores.append({"full": full, "nominal_horizontal": cropped, "support": int(support.sum())})
    axes[0].set_ylabel("Range [m]")
    save(fig, "scan_modes")
    return {
        "points": len(xyz),
        "rear_coordinates": int((abs(azimuth) > 90).sum()),
        "scores": scores,
    }


def apply_rotation(x, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return x @ np.array([[c, s], [-s, c]])


def score_alignment(position, ref, t, target=None):
    """Score both alignments, checking archived scores when supplied."""
    length = np.linalg.norm(np.diff(ref, axis=0), axis=1).sum()
    scores = {}
    for name in ("initial_yaw", "fitted_se2"):
        initial = name == "initial_yaw"
        x = position - (position[0] if initial else position.mean(axis=0))
        y = ref - (ref[0] if initial else ref.mean(axis=0))
        keep = t <= t[0] + 2 if initial else slice(None)
        xc, yc = x[:, 0] + 1j * x[:, 1], y[:, 0] + 1j * y[:, 1]
        yaw = np.angle(np.vdot(xc[keep], yc[keep]))
        aligned = apply_rotation(x, yaw)
        error = np.linalg.norm(aligned - y, axis=1)
        rms = np.sqrt(np.mean(error**2))
        endpoint = error[-1]
        if target is not None:
            np.testing.assert_allclose(
                [rms, endpoint],
                [target[name]["rms_m"], target[name]["endpoint_m"]],
                atol=1e-8,
                rtol=0,
            )
        scores[name] = dict(
            rms_m=float(rms),
            endpoint_m=float(endpoint),
            rms_pct=float(100 * rms / length),
            endpoint_pct=float(100 * endpoint / length),
        )
        if initial:
            initial_track = aligned, error
    return scores, initial_track


def benchmark_figures():
    spec = importlib.util.spec_from_file_location(
        "turn_partition", ROOT / "scripts/diagnose_msc_turn_errors.py"
    )
    regimes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(regimes)
    plotted = ("bounded_memory", "bounded_no_accelerometer", "direct")
    maps, axes = plt.subplots(1, 3, figsize=(10.7, 3.5), layout="constrained")
    errors, err_axes = plt.subplots(1, 3, figsize=(10.7, 2.54), layout="constrained")
    for fig in (maps, errors):
        fig.set_layout_engine("constrained", rect=(0.008, 0.03, 0.985, 0.87))
    benchmark = {}
    for col, (tag, label) in enumerate(SCENES.items()):
        report = read(BENCHMARK / f"{label.lower().replace(' ', '-')}-matched-scores.json")
        benchmark[tag] = report
        paths = list(report["input_sha256"].items())
        for path, expected_hash in paths:
            assert sha256((ROOT / path).read_bytes()).hexdigest() == expected_hash, path
        methods = report["methods"]
        direct = COMPONENT / f"{tag}_positions.npz"
        direct_key = "bias_only_spatial_raw" if tag == "loop" else "spatial_raw"
        inputs = [(key, ROOT / item[0]) for key, item in zip(methods, paths[1:], strict=True)]
        inputs.append(("direct", direct))
        report["direct_input"] = {
            "path": str(direct.relative_to(ROOT)),
            "array": direct_key,
            "sha256": sha256(direct.read_bytes()).hexdigest(),
        }
        report["distance_m"] = {}
        report["regimes"] = {}
        rt, ref = reference(tag)
        subset = (rt >= report["common_start_s"]) & (rt <= report["common_end_s"])
        t = rt[subset]
        assert len(t) == report["rtk_samples"]
        ref = ref[subset]
        length = np.linalg.norm(np.diff(ref, axis=0), axis=1).sum()
        np.testing.assert_allclose(length, report["reference_distance_m"], atol=1e-8, rtol=0)
        ax, ex = axes[col], err_axes[col]
        rel_ref = ref - ref[0]
        ax.plot(*rel_ref.T, lw=2.8, color="#778c98", linestyle=(0, (1.2, 2.0)), zorder=2)
        start_end(ax, rel_ref)
        for key, path in inputs:
            if path.suffix == ".npz":
                with np.load(path) as z:
                    clock = z["time"]
                    position = z[direct_key if key == "direct" else "position"][:, :2]
            else:
                trajectory = np.loadtxt(path, ndmin=2)
                trajectory = trajectory[np.r_[True, np.diff(trajectory[:, 0]) != 0]]
                clock, position = trajectory[:, 0], trajectory[:, 1:3]
            assert np.all(np.diff(clock) > 0) and clock[0] <= t[0] <= t[-1] <= clock[-1]
            sampled = np.column_stack([np.interp(t, clock, p) for p in position.T])
            scores, (aligned, error) = score_alignment(sampled, ref, t, methods.get(key))
            if key == "direct":
                methods[key] = scores
            report["distance_m"][key] = float(
                np.linalg.norm(np.diff(sampled, axis=0), axis=1).sum()
            )
            if key in OUR:
                report["regimes"][key] = regimes.partition(t - t[0], aligned, t - t[0], rel_ref)
            if key in plotted:
                _, color, style = OUR[key]
                ax.plot(*aligned.T, lw=1.35, color=color, linestyle=style, zorder=3)
                ax.scatter(*aligned[-1], s=30, color=color, marker="x", lw=1.55, zorder=7)
                ex.plot(t - t[0], error, color=color, linestyle=style, lw=1.45)
        route_axes(ax)
        ax.set(title=label, xlabel="East [m]")
        ex.set(title=label, xlabel="Time from score start [s]", ylim=(0, None))
        if col == 0:
            ax.set_ylabel("North [m]")
            ex.set_ylabel("XY error [m]")
    handles = [Line2D([], [], color="#778c98", ls=(0, (1.2, 2)), lw=2.1, label="RTK reference")]
    for key in plotted:
        name, color, style = OUR[key]
        handles.append(Line2D([], [], color=color, ls=style, lw=1.7, label=name))
    legend(maps, handles)
    legend(errors, handles[1:])
    save(maps, "final_maps")
    save(errors, "final_error")

    fig, axs = plt.subplots(
        1, 3, figsize=(10.66, 3.55), sharex=True, sharey=True, layout="constrained"
    )
    display = [*OUR, *EXTERNAL]
    colors = [OUR[k][1] if k in OUR else EXTERNAL[k][1] for k in display]
    marks = ["o"] * len(OUR) + [EXTERNAL[k][2] for k in EXTERNAL]
    y = np.arange(len(display))[::-1]
    for col, (tag, label) in enumerate(SCENES.items()):
        ax = axs[col]
        ax.axhspan(len(EXTERNAL) - 0.5, len(display) - 0.5, color="#e8f4f2", alpha=0.75, zorder=0)
        ax.set_xscale("log")
        ax.set(
            yticks=y,
            ylim=(-0.5, len(display) - 0.5),
            xlim=(1.5, 91000),
            title=label,
            xlabel="Initial-yaw XY RMS [m]",
        )
        ax.xaxis.set_major_locator(FixedLocator([2, 10, 100, 1000, 10000]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda a, _: f"{a:,.0f}"))
        ax.tick_params(axis="y", length=0)
        if col == 0:
            ax.set_yticklabels(
                [OUR[k][0] if k in OUR else EXTERNAL[k][0] for k in display],
                fontsize=8.7,
            )
        for i, key in enumerate(display):
            rms = benchmark[tag]["methods"][key]["initial_yaw"]["rms_m"]
            ax.scatter(rms, y[i], s=30, marker=marks[i], color=colors[i], zorder=4)
            ax.annotate(
                f"{rms:,.0f}" if rms > 1000 else f"{rms:.2f}",
                (rms, y[i]),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                color=colors[i],
                fontsize=8.3,
            )
    save(fig, "benchmark")
    return benchmark


def radical_figures():
    source = HERE.parents[1] / "figures/radical-hann-comparison/make_figures.py"
    spec = importlib.util.spec_from_file_location("radical_saved_pilot", source)
    pilot = importlib.util.module_from_spec(spec)
    with plt.rc_context():
        spec.loader.exec_module(pilot)
    metrics = read(pilot.ENDPOINT / "report.json")["pilots"]
    max_gap = read(pilot.RANSAC / "report.json")["protocol"]["maximum_radar_gap_s"]
    series = {"ransac": ("Planar RANSAC", BLUE, "--"), "endpoint": ("Transferred MSC", TEAL, "-")}
    handles = [
        Line2D([], [], label=label, color=color, linestyle=style, lw=1.7)
        for label, color, style in series.values()
    ]
    fig, (path, speed) = plt.subplots(1, 2, figsize=(10.6, 3.05), layout="constrained")
    fig.set_layout_engine("constrained", rect=(0.008, 0.02, 0.985, 0.87))
    t, data = pilot.load_pilot("moving", metrics, max_gap)
    bartlett = data["bartlett"]
    for key, (_, color, style) in series.items():
        xy = bartlett["paths"][key]
        path.plot(*xy.T, color=color, linestyle=style, lw=1.7)
        path.scatter(*xy[-1], marker="x", color=color, s=21)
        speed.plot(
            t,
            np.linalg.norm(bartlett["velocity"][key], axis=1),
            color=color,
            linestyle=style,
            lw=1.7,
        )
    path.scatter(0, 0, s=20, color=INK, zorder=5)
    route_axes(path)
    path.set(title="Bartlett · moving path", xlabel="Local x [m]", ylabel="Local y [m]")
    speed.set(
        title="Bartlett · horizontal speed",
        xlabel="Time [s]",
        ylabel="Speed [m/s]",
        xlim=(0, t[-1]),
        ylim=(0, 9),
    )
    legend(fig, handles)
    save(fig, "radical_moving")

    t, data = pilot.load_pilot("stopped", metrics, max_gap)
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 2.92), sharey=True, layout="constrained")
    fig.set_layout_engine("constrained", rect=(0.008, 0.02, 0.985, 0.87))
    for ax, (angle, case) in zip(axes, data.items(), strict=True):
        for key, (_, color, style) in series.items():
            value = np.linalg.norm(case["velocity"][key], axis=1)
            ax.plot(t, value, color=color, linestyle=style, lw=1.45)
            if angle == "bartlett" and key == "ransac":
                i = int(np.argmax(value))
                ax.annotate(
                    f"{value[i]:.1f} m/s",
                    (t[i], value[i]),
                    xytext=(6.4, 7),
                    arrowprops={"arrowstyle": "->", "color": color},
                    color=color,
                )
        ax.set(
            title=angle.title(),
            xlabel="Time [s]",
            xlim=(0, t[-1]),
            ylim=(0, 24),
            yscale="symlog",
        )
        ax.set_yscale("symlog", linthresh=0.2)
        ax.yaxis.set_major_locator(FixedLocator([0, 0.1, 0.2, 0.5, 1, 3, 10]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    axes[0].set_ylabel("Horizontal speed [m/s]")
    legend(fig, handles)
    save(fig, "radical_stopped")


def tables(benchmark, scan, totals):
    tables = {}
    component = read(COMPONENT / "report.json")["scenes"]
    accel = read(ACCEL / "report.json")["scenes"]
    batch = read(BATCH / "report.json")["scenes"]
    rolling = read(ROLL / "report.json")["scenes"]

    def row(items):
        return " & ".join(str(x) for x in items) + r" \\"

    def duo(a, b, key, dec=2):
        return rf"\({a[key]:.{dec}f}\to{b[key]:.{dec}f}\)"

    def scores(x):
        return f"{x['horizontal_endpoint_m']:.2f} / {x['horizontal_rmse_m']:.2f}"

    for tag, title in SCENES.items():
        a = accel[tag]["cases"]
        b = batch[tag]["cases"]["endpoint_model"]
        r = rolling[tag]["cases"][POLICY]["metrics"]
        assert rolling[tag]["cases"][POLICY]["passes"]
        raw = component[tag]["cases"]
        with_bias = raw["no_stop_tilt" if tag == "loop" else "spatial_huber_inherited"]
        no_bias = raw["no_stop_update" if tag == "loop" else "no_gyro_offset"]
        unfiltered = raw["bias_only_spatial_raw" if tag == "loop" else "spatial_raw"]
        data = totals[tag]
        m = benchmark[tag]
        tables.setdefault("AuditRows", []).append(
            row(
                (
                    title,
                    f"{data['scans']:,}",
                    f"{1000 * data['max_raw_gap']:.0f}",
                    data["first_fail"],
                    data["reject"],
                    f"{data['score_start_from_first_radar']:.2f}",
                )
            )
        )
        tables.setdefault("BiasRows", []).append(
            row(
                (
                    title,
                    duo(no_bias, with_bias, "horizontal_endpoint_m"),
                    duo(no_bias, with_bias, "horizontal_rmse_m"),
                )
            )
        )
        tables.setdefault("SmoothRows", []).append(
            row(
                (
                    title,
                    duo(unfiltered, b, "horizontal_endpoint_m"),
                    duo(unfiltered, b, "horizontal_rmse_m"),
                )
            )
        )
        tables.setdefault("RollingRows", []).append(
            row(
                (
                    title,
                    scores(b),
                    scores(r),
                )
            )
        )
        left, right = a["control"]["metrics"], a["radar_level_start"]["metrics"]
        tables.setdefault("GravityRows", []).append(
            row(
                (
                    title,
                    duo(left, right, "horizontal_endpoint_m"),
                    duo(left, right, "horizontal_rmse_m"),
                    duo(left, right, "vertical_rmse_m"),
                )
            )
        )
        primary = tuple(m["methods"][key]["initial_yaw"] for key in OUR)
        cells = [f"{x['endpoint_m']:.2f} / {x['rms_m']:.2f}" for x in primary]
        tables.setdefault("FinalRows", []).append(row((title, *cells)))
        groups = m["regimes"]["direct"]["groups"]
        peak = m["regimes"]["direct"]["worst_1s"]
        straight_net, turn_net = (
            np.linalg.norm(groups[group]["endpoint_contribution_en_m"])
            for group in ("straight", "turns")
        )
        tables.setdefault("LocalPeakRows", []).append(
            row(
                (
                    title,
                    f"{peak['center_s']:.1f}",
                    {"left": "Left bend", "right": "Right bend"}.get(
                        peak["regime"], peak["regime"]
                    ),
                    f"{peak['error_m']:.2f}",
                    f"{straight_net:.2f} / {turn_net:.2f}",
                )
            )
        )

    tables["DistanceRows"] = [
        row(("RTK reference", *(f"{v['reference_distance_m']:,.1f}" for v in benchmark.values())))
    ]
    for key, (label, _, _) in OUR.items():
        cells = []
        for m in benchmark.values():
            g = m["regimes"][key]["groups"]
            cells.append(
                f"{g['straight']['local_xy_rms_m']:.3f} / {g['turns']['local_xy_rms_m']:.3f}"
            )
        tables.setdefault("RegimeRows", []).append(row((label, *cells)))

    for key, sty in (OUR | EXTERNAL).items():
        name = sty[0] if key != "ekf_rio" else "EKF-RIO (diverged)"
        tables["DistanceRows"].append(
            row((name, *(f"{v['distance_m'][key]:,.1f}" for v in benchmark.values())))
        )
        relative = []
        for m in benchmark.values():
            a = m["methods"][key]["initial_yaw"]
            relative.append(rf"{a['endpoint_pct']:.2f} / {a['rms_pct']:.2f}")
        tables.setdefault("RelativeRows", []).append(row((name, *relative)))
        tables.setdefault("AlignedRows", []).append(
            row(
                (
                    name,
                    *(
                        f"{v['methods'][key]['fitted_se2']['rms_m']:,.2f}"
                        for v in benchmark.values()
                    ),
                )
            )
        )
    (HERE / "results_tables.tex").write_text(
        "% Generated from archived evidence by make_figures.py.\n"
        + "\n".join(
            rf"\newcommand{{\{n}}}{{%" + "\n" + "\n".join(rows) + "\n}"
            for n, rows in tables.items()
        )
        + "\n"
    )
    (HERE / "evidence_checks.json").write_text(
        json.dumps(
            {
                "scan_4054": scan,
                "drive_audit": totals,
                "competitor": {
                    k: {
                        "common_start_s": v["common_start_s"],
                        "common_end_s": v["common_end_s"],
                        "rtk_samples": v["rtk_samples"],
                        "input_sha256": v["input_sha256"],
                        "direct_input": v["direct_input"],
                        "trajectory_lengths_m": v["distance_m"],
                        "initial_yaw": {p: a["initial_yaw"] for p, a in v["methods"].items()},
                        "motion_regimes": v["regimes"],
                    }
                    for k, v in benchmark.items()
                },
            },
            indent=2,
        )
        + "\n"
    )


def main():
    rolling = read(ROLL / "report.json")["scenes"]
    totals = drive_audit(rolling)
    scan = scan_modes()
    benchmark = benchmark_figures()
    radical_figures()
    tables(benchmark, scan, totals)
    print(
        "Verified scan counts and clocks, raw support scores, "
        "and both alignments for 24 archived scores. "
        "Scored three direct integrations on the same support."
    )


if __name__ == "__main__":
    main()
