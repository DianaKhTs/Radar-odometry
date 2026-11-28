"""Compare the saved all-return Hann RANSAC and transferred endpoint pilots."""

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from dsp_project.offline_velocity import integrate_linear
from dsp_project.planar_velocity import integrate_planar_segments

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RANSAC = ROOT / "results/20261119-radical-hann-pilots-02"
ENDPOINT = ROOT / "results/20261119-radical-endpoint-02"
ANGLES = ("bartlett", "capon")
PILOTS = ("moving", "stopped")
BLUE = "#304f7d"
TEAL = "#087f82"
INK = "#203340"
ORANGE = "#bc5f2d"
STYLES = {"ransac": (BLUE, "--"), "endpoint": (TEAL, "-")}
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#dbe6ea",
        "grid.linewidth": 0.7,
        "axes.axisbelow": True,
        "svg.fonttype": "none",
    }
)


def stats(position):
    return {
        "path_length_m": float(np.linalg.norm(np.diff(position, axis=0), axis=1).sum()),
        "endpoint_m": float(np.linalg.norm(position[-1] - position[0])),
    }


def load_pilot(pilot, report, maximum_gap):
    data = {}
    with (
        np.load(RANSAC / f"{pilot}.npz") as base,
        np.load(ENDPOINT / f"{pilot}.npz") as model,
    ):
        t = base["time_s"]
        np.testing.assert_array_equal(t, model["time_s"])
        np.testing.assert_array_equal(base["timestamp_ns"], model["timestamp_ns"])
        assert len(t) == 300 and np.all(np.diff(t) > 0)
        yaw = base["nominal_yaw_rad"]
        c, s = np.cos(yaw), np.sin(yaw)
        for angle in ANGLES:
            prefix = f"hann_{angle}_all_ransac_"
            native = base[f"{prefix}interpolated_velocity"]
            fill = base[f"{prefix}interpolated"]
            valid = base[f"{prefix}valid"]
            path_ransac = base[f"{prefix}interpolated_position"]
            world_ransac = np.column_stack(
                (c * native[:, 0] - s * native[:, 1], s * native[:, 0] + c * native[:, 1])
            )
            np.testing.assert_array_equal(valid | fill, np.ones(len(t), bool))
            assert not np.any(fill & valid)
            gyro_ok = base["gyro_supported"]
            for i in np.flatnonzero(fill):
                left = np.flatnonzero(valid[:i])[-1]
                right = i + np.flatnonzero(valid[i:])[0]
                assert 1 < right - left <= 3 and t[right] - t[left] <= 0.10
                assert gyro_ok[left : right + 1].all()
                alpha = (t[i] - t[left]) / (t[right] - t[left])
                np.testing.assert_allclose(
                    native[i],
                    native[left] + alpha * (native[right] - native[left]),
                    rtol=0,
                    atol=1e-12,
                )
            path, segment = integrate_planar_segments(
                t, native, yaw, valid | fill, max_gap=maximum_gap
            )
            np.testing.assert_array_equal(segment, np.zeros(len(t), int))
            np.testing.assert_array_equal(path, path_ransac)
            np.testing.assert_array_equal(path, model[f"{angle}_ransac_control_position"])
            path_endpoint = model[f"{angle}_endpoint_position"]
            world_endpoint = model[f"{angle}_endpoint_velocity"]
            np.testing.assert_array_equal(model[f"{angle}_endpoint_segment"], np.zeros(len(t), int))
            endpoint_valid = np.isfinite(model[f"{angle}_selected_native"]).all(axis=1)
            knots = t[endpoint_valid]
            assert knots[0] == t[0] and knots[-1] == t[-1]
            assert np.diff(knots).max() <= maximum_gap
            np.testing.assert_allclose(
                integrate_linear(knots, world_endpoint[endpoint_valid], t),
                path_endpoint,
                rtol=0,
                atol=1e-12,
            )
            np.testing.assert_allclose(
                world_endpoint,
                np.column_stack([np.interp(t, knots, v) for v in world_endpoint[endpoint_valid].T]),
                rtol=0,
                atol=1e-12,
            )
            tracks = {"ransac": path_ransac, "endpoint": path_endpoint[:, :2]}
            metrics = {key: stats(value) for key, value in tracks.items()}
            for key, source in (("ransac", "ransac_control"), ("endpoint", "endpoint")):
                expected = report[pilot][angle][source][0]
                np.testing.assert_allclose(
                    list(metrics[key].values()),
                    [expected["distance_m"], expected["endpoint_displacement_m"]],
                    rtol=0,
                    atol=1e-12,
                )
            data[angle] = {
                "paths": tracks,
                "velocity": {"ransac": world_ransac, "endpoint": world_endpoint[:, :2]},
                "fill": {"ransac": fill, "endpoint": ~endpoint_valid},
                "metrics": metrics,
            }
    return t, data


def legend(fig, *, fill=True):
    handles = [
        Line2D([], [], color=BLUE, ls="--", lw=2.2, label="Planar RANSAC"),
        Line2D([], [], color=TEAL, ls="-", lw=2.2, label="Transferred MSC endpoint model"),
    ]
    if fill:
        handles.append(
            Line2D(
                [],
                [],
                color=ORANGE,
                marker="o",
                mfc="white",
                ls="none",
                label="Interpolated knot",
            )
        )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.947),
        ncol=len(handles),
        frameon=False,
    )


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(HERE / f"{name}.{ext}", dpi=210)
    plt.close(fig)


def pilot_figure(pilot, clock, data):
    moving = pilot == "moving"
    fig = plt.figure(figsize=(12.4, 8.05), layout="constrained")
    fig.set_layout_engine("constrained", rect=(0.01, 0, 0.98, 0.88))
    grid = fig.add_gridspec(2, 2, height_ratios=(1.55, 1))
    max_speed = max(
        np.linalg.norm(v, axis=1).max() for case in data.values() for v in case["velocity"].values()
    )
    for col, angle in enumerate(ANGLES):
        case = data[angle]
        xy = fig.add_subplot(grid[0, col])
        speed_ax = fig.add_subplot(grid[1, col])
        for method, (color, style) in STYLES.items():
            path = case["paths"][method]
            speed = np.linalg.norm(case["velocity"][method], axis=1)
            xy.plot(*path.T, color=color, ls=style, lw=2.0)
            xy.scatter(
                *path[-1],
                color=color,
                marker="x" if method == "endpoint" else "+",
                s=45,
                lw=2,
                zorder=6,
            )
            speed_ax.plot(clock, speed, color=color, ls=style, lw=1.65)
            filled = case["fill"][method]
            speed_ax.scatter(
                clock[filled],
                speed[filled],
                facecolors="white",
                edgecolors=ORANGE,
                s=26,
                zorder=7,
                linewidths=1.4,
            )
        xy.scatter(0, 0, color=INK, s=22, zorder=7)
        metric = "path_length_m" if moving else "endpoint_m"
        name = "Path length" if moving else "Endpoint displacement"
        first = case["metrics"]["ransac"][metric]
        second = case["metrics"]["endpoint"][metric]
        xy.set(
            title=f"{angle.title()}  |  {name} {first:.3f} / {second:.3f} m",
            xlabel="Local x [m]",
            ylabel="Local y [m]",
        )
        xy.set_aspect("equal", adjustable="box")
        # Same physical limits within each pilot. The map origin is never refit.
        xy.set(
            xlim=(-4, 44) if moving else (-1.85, 1.85), ylim=(-30, 4) if moving else (-0.20, 2.22)
        )
        speed_ax.set(
            xlabel="Time from pilot start [s]",
            ylabel="Horizontal speed [m/s]",
            xlim=(0, clock[-1]),
            ylim=(0, max_speed * 1.10),
        )
        if not moving:
            speed_ax.set_yscale("symlog", linthresh=0.2)
            speed_ax.set_yticks([0, 0.1, 0.2, 0.5, 1, 3, 10])
            speed_ax.set_yticklabels(["0", "0.1", "0.2", "0.5", "1", "3", "10"])
            speed_ax.axvline(5, color="#7c8890", ls=":", lw=1)
            # The spike is present in the admitted observations, not a filled knot.
            if angle == "bartlett":
                speed = np.linalg.norm(case["velocity"]["ransac"], axis=1)
                peak = np.argmax(speed)
                assert not case["fill"]["ransac"][peak]
                speed_ax.annotate(
                    f"Admitted spike\n{speed[peak]:.1f} m/s",
                    xy=(clock[peak], speed[peak]),
                    xytext=(0.61, 0.72),
                    textcoords="axes fraction",
                    fontsize=9,
                    arrowprops={"arrowstyle": "->", "color": BLUE},
                    color=BLUE,
                )
    fig.text(
        0.5,
        0.982,
        f"RaDICaL Hann restoration  |  {pilot.title()} pilot",
        size=18,
        weight="bold",
        va="top",
        ha="center",
    )
    legend(fig)
    caption = (
        "Full 9.87 s pilots. Horizontal radar-origin paths in nominal local axes."
        if moving
        else "Speed scale is linear up to 0.2 m/s, then logarithmic. "
        "The dotted line marks the end of the 5 s gyro and leveling fit."
    )
    fig.supxlabel(
        "Dot = start, + = RANSAC end, × = endpoint-model end. "
        "Map-title values list RANSAC first.\n"
        f"{caption} No independent trajectory reference.",
        fontsize=9,
    )
    save(fig, f"{pilot}_trajectory_and_speed")


def component_figure(pilots):
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 7), layout="constrained")
    fig.set_layout_engine("constrained", rect=(0.01, 0, 0.98, 0.86))
    for row, pilot in enumerate(PILOTS):
        clock, data = pilots[pilot]
        for col, angle in enumerate(ANGLES):
            ax = axes[row, col]
            case = data[angle]
            for method, (color, _) in STYLES.items():
                for j, style in enumerate(("-", (0, (1.8, 2.5)))):
                    ax.plot(clock, case["velocity"][method][:, j], ls=style, color=color, lw=1.35)
            ax.axhline(0, lw=0.7, color="#73838c")
            ax.set(
                title=f"{pilot.title()}  |  {angle.title()}",
                xlabel="Time from pilot start [s]",
                ylabel="Local velocity [m/s]",
                xlim=(0, clock[-1]),
            )
            if pilot == "stopped":
                ax.set_yscale("symlog", linthresh=0.5)
                ax.set_ylim(-20, 20)
                ax.set_yticks([-10, -1, -0.5, 0, 0.5, 1, 10])
                ax.set_yticklabels(["−10", "−1", "−0.5", "0", "0.5", "1", "10"])
                ax.axvline(5, color="#87939b", lw=1, ls=":")
            else:
                ax.set_ylim(-7, 9)
    handles = [
        Line2D([], [], color=BLUE, lw=2, label="RANSAC"),
        Line2D([], [], color=TEAL, lw=2, label="Endpoint model"),
        Line2D([], [], color=INK, lw=1.8, label="Local x"),
        Line2D([], [], color=INK, lw=1.8, ls=(0, (1.8, 2.5)), label="Local y"),
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=4, frameon=False
    )
    fig.text(
        0.5,
        0.982,
        "Signed horizontal velocities in the integration frame",
        size=17,
        weight="bold",
        va="top",
        ha="center",
    )
    fig.supxlabel(
        "Stopped panels use symmetric log axes with a linear region from −0.5 to 0.5 m/s.\n"
        "Each model retains its gyro and leveling assumptions. "
        "Short interpolations are included.",
        fontsize=9,
    )
    save(fig, "signed_velocity_components")


def main():
    report = json.loads((ENDPOINT / "report.json").read_text())
    base = json.loads((RANSAC / "report.json").read_text())
    pilots = {
        pilot: load_pilot(pilot, report["pilots"], base["protocol"]["maximum_radar_gap_s"])
        for pilot in PILOTS
    }
    summary = {}
    for pilot, (clock, data) in pilots.items():
        pilot_figure(pilot, clock, data)
        summary[pilot] = {}
        for angle, case in data.items():
            summary[pilot][angle] = case["metrics"] | {
                "duration_s": float(clock[-1]),
                "ransac_filled_samples": int(case["fill"]["ransac"].sum()),
                "endpoint_interpolated_samples": int(case["fill"]["endpoint"].sum()),
                "ransac_max_speed_m_s": float(
                    np.linalg.norm(case["velocity"]["ransac"], axis=1).max()
                ),
                "endpoint_max_speed_m_s": float(
                    np.linalg.norm(case["velocity"]["endpoint"], axis=1).max()
                ),
            }
    component_figure(pilots)
    inputs = [
        folder / file
        for folder in (ENDPOINT, RANSAC)
        for file in ("report.json", "moving.npz", "stopped.npz")
    ]
    manifest = {
        str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in [*inputs, Path(__file__).resolve()]
    }
    (HERE / "evidence_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        "Verified matched clocks, eight integrations, interpolation brackets and reported metrics."
    )


if __name__ == "__main__":
    main()
