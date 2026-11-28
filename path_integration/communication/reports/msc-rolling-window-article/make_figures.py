"""Build the article's data figures and cross-check the reported results."""

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.spatial.transform import Rotation

from dsp_project.doppler_hypotheses import hypothesis_evidence
from dsp_project.evaluation import evaluate_positions, horizontal_metrics
from dsp_project.mscrad4r import geodetic_enu, load_calibration, load_export
from dsp_project.pcd import read_pcd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = ROOT / "results"
ROLL = RESULTS / "20261118-msc-fixed-lag-selected-01"
BATCH = RESULTS / "20261118-msc-endpoint-model-01"
POLICY = "seed8-lag3-final1"
INK = "#1c3040"
TEAL = "#087f82"
ORANGE = "#b3552b"
GRAY = "#637886"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#8c9ca6",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#dbe5e9",
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "xtick.color": INK,
        "ytick.color": INK,
        "pdf.fonttype": 42,
    }
)


def read(path):
    return json.loads(path.read_text())


def save(fig, name):
    fig.savefig(HERE / f"{name}.pdf")
    plt.close(fig)


def scan_figure():
    hypothesis = RESULTS / "20261118-msc-endpoint-inputs-01/loop/hypotheses"
    recovery = RESULTS / "20261117-msc-recovery-loop-01"
    with (
        np.load(hypothesis / "candidates.npz") as data,
        np.load(recovery / "scan_velocities.npz") as clock,
    ):
        indices = np.searchsorted(clock["radar_time"], data["time"])
        np.testing.assert_array_equal(clock["radar_time"][indices], data["time"])
        j = np.flatnonzero(indices == 4054).item()
        velocities = data["native"][j]
        expected = data["balanced"][j]
        assert data["valid"][j].all()
    with np.load(hypothesis / "spatial_support.npz") as choices:
        assert choices["choice"][j] == 1
    cfg = read(hypothesis / "report.json")["protocol"]
    cloud = read_pcd(ROOT / "data/raw/mscrad4r/LOOP_A0/3_RADAR/PCD/004054.pcd")
    xyz = np.column_stack([cloud[k] for k in "xyz"])
    doppler = cloud["doppler"].astype(float)
    distance = np.linalg.norm(xyz, axis=1)
    azimuth = np.degrees(np.arctan2(xyz[:, 0], xyz[:, 2]))
    visible = distance <= 100
    fig, axes = plt.subplots(
        1, 2, figsize=(7.1, 2.28), sharex=True, sharey=True, layout="constrained"
    )
    for i, (ax, title, color) in enumerate(
        zip(axes, ["Original mode", "Reseeded mode"], [ORANGE, TEAL], strict=True)
    ):
        residual = doppler + (xyz / distance[:, None]) @ velocities[i]
        support = abs(residual) <= cfg["support_band_m_s"]
        score = hypothesis_evidence(xyz, doppler, velocities[i], cfg)["balanced_fraction"]
        np.testing.assert_allclose(score, expected[i], rtol=0, atol=1e-12)
        other = visible & ~support
        chosen = visible & support
        ax.scatter(azimuth[other], distance[other], s=1.7, c="#b7c7ce", alpha=0.6, lw=0)
        ax.scatter(azimuth[chosen], distance[chosen], s=3.3, c=color, alpha=0.9, lw=0)
        ax.set(
            title=f"{title}  •  tile score {score:.3f}",
            xlabel="Radar azimuth [°]",
            ylim=(0, 100),
            xlim=(5 * np.floor(azimuth.min() / 5), 5 * np.ceil(azimuth.max() / 5)),
        )
        ax.text(
            0.025,
            0.955,
            f"Native z velocity {velocities[i, 2]:+.2f} m/s",
            transform=ax.transAxes,
            va="top",
            bbox={"facecolor": "white", "alpha": 0.94, "edgecolor": "none"},
        )
    axes[0].set_ylabel("Range [m]")
    save(fig, "doppler_modes")
    print("Scan 4054, points within 100 m:", visible.sum(), "/", len(visible))
    camera_check(xyz, doppler, velocities, cfg["support_band_m_s"])


def camera_check(xyz, doppler, velocities, band):
    provenance = read(HERE / "camera_provenance.json")
    image = HERE / "loop_a0_left_005406.png"
    assert hashlib.sha256(image.read_bytes()).hexdigest() == provenance["image_sha256"]
    height, width = plt.imread(image).shape[:2]
    base = ROOT / "data/raw/mscrad4r/LOOP_A0"
    index = (base / "3_RADAR/timestamp_radar.txt").read_text().splitlines()
    number, seconds, nanoseconds = index[4054].split()
    assert int(number) == 4054
    stamp = int(seconds) * 10**9 + int(nanoseconds)
    assert stamp == provenance["radar_timestamp_ns"]
    assert provenance["camera_timestamp_ns"] - stamp == provenance["timestamp_difference_ns"]
    cal_dir = base / "5_CALIBRATION_LOOP"
    _, metadata = load_calibration(cal_dir)
    transform = np.array(metadata["T_camera0_radar"])
    camera = (cal_dir / "CALIBRATION_CAMERA.txt").read_text().split("2. Camera2")[0]
    k = np.loadtxt(camera.split("Intrinsic (K)\n")[1].splitlines()[:3])
    radial = np.fromstring(camera.split("Radial Distortion(D)\n")[1].splitlines()[0], sep=" ")
    distance = np.linalg.norm(xyz, axis=1)
    supported = np.abs(doppler[:, None] + (xyz / distance[:, None]) @ velocities.T) <= band
    points = xyz @ transform[:3, :3].T + transform[:3, 3]
    positive = points[:, 2] > 0
    xy = points[positive, :2] / points[positive, 2, None]
    r2 = np.sum(xy**2, axis=1)
    counts = {
        "all_support": supported.sum(axis=0).tolist(),
        "positive_depth": supported[positive].sum(axis=0).tolist(),
    }
    for label, factor in [("pinhole", 1), ("radial", 1 + radial[0] * r2 + radial[1] * r2**2)]:
        normalized = xy * np.broadcast_to(factor, r2.shape)[:, None]
        pixels = normalized @ k[:2, :2].T + k[:2, 2]
        in_frame = np.all((pixels >= 0) & (pixels < [width, height]), axis=1)
        counts[label] = supported[positive][in_frame].sum(axis=0).tolist()
    assert counts == {
        "all_support": [553, 1564],
        "positive_depth": [84, 0],
        "pinhole": [27, 0],
        "radial": [27, 0],
    }
    print("Camera support counts:", counts)


def model_tradeoff():
    earlier = read(RESULTS / "20261117-msc-horizontal-followup-03/report.json")["loop"]["cases"]
    stop = read(RESULTS / "20261117-msc-stop-loop-03/report.json")["cases"]["control"]
    batch = read(BATCH / "report.json")["scenes"]["loop"]["cases"]["endpoint_model"]
    rolling = read(ROLL / "report.json")["scenes"]["loop"]["cases"][POLICY]["metrics"]
    entries = [
        ("Zero gyro offset\nAdaptive smoothing", stop["full_radar_metrics"], GRAY, (9, 3)),
        ("Stop offset + tilt\nAdaptive smoothing", earlier["spatial_control"], ORANGE, (9, 3)),
        ("Stop offset + tilt\nFixed Huber smoothing", earlier["fixed_moderate"], ORANGE, (9, 3)),
        ("Endpoint batch", batch, INK, (11, 0)),
        ("Rolling", rolling, TEAL, (-8, -16)),
    ]
    fig, ax = plt.subplots(figsize=(7.1, 2.52), layout="constrained")
    for label, m, color, offset in entries:
        x, y = m["horizontal_rmse_m"], m["horizontal_endpoint_m"]
        ax.scatter(x, y, s=36, color=color, zorder=4)
        ax.annotate(
            label,
            (x, y),
            xytext=offset,
            textcoords="offset points",
            color=color,
            fontsize=8,
            va="center",
            ha="left" if offset[0] > 0 else "right",
        )
    ax.set(
        xlim=(6, 33),
        ylim=(1, 29),
        xlabel="Horizontal route RMS [m]",
        ylabel="Horizontal endpoint error [m]",
    )
    save(fig, "model_tradeoff")


def trajectories():
    reports = read(ROLL / "report.json")["scenes"]
    batch_report = read(BATCH / "report.json")["scenes"]
    fig = plt.figure(figsize=(7.1, 4.2), layout="constrained")
    fig.set_layout_engine("constrained", rect=(0, 0, 1, 0.91))
    grid = fig.add_gridspec(2, 3, height_ratios=[1.85, 1])
    for col, (tag, raw_name, title) in enumerate(
        [
            ("urban", "URBAN_A0", "Urban A0"),
            ("loop", "LOOP_A0", "Loop A0"),
            ("b0", "LOOP_B0", "Loop B0"),
        ]
    ):
        map_ax = fig.add_subplot(grid[0, col])
        err_ax = fig.add_subplot(grid[1, col])
        q, p = {}, {}
        with (
            np.load(BATCH / f"{tag}_endpoint_model.npz") as a,
            np.load(ROLL / f"{tag}_{POLICY}.npz") as b,
        ):
            time = a["time"].copy()
            rotation = Rotation.from_quat(a["quaternion_xyzw"])
            np.testing.assert_array_equal(time, b["time"])
            p = {"Batch": a["position"].copy(), "Rolling": b["position"].copy()}
        stage = (
            RESULTS / "20261118-msc-loop-b0-validation-01/stops/report.json"
            if tag == "b0"
            else RESULTS / f"20261117-msc-stop-{tag}-03/report.json"
        )
        forward = np.array(read(stage)["calibration"]["T_imu_radar"])[:3, 2]
        raw = ROOT / f"data/raw/mscrad4r/{raw_name}/4_NAVIGATION/RTK_GPS.txt"
        gt, fixes = load_export(raw, 6)
        for label, pos in p.items():
            metrics, aligned = evaluate_positions(
                time,
                pos,
                rotation,
                gt,
                geodetic_enu(fixes),
                forward,
                initial_yaw_rad=batch_report[tag]["scoring_yaw_rad"],
            )
            horizontal = horizontal_metrics(aligned)
            expected = reports[tag]["control" if label == "Batch" else "cases"]
            if label == "Rolling":
                expected = expected[POLICY]["metrics"]
            for k in ("horizontal_rmse_m", "horizontal_endpoint_m"):
                np.testing.assert_allclose(horizontal[k], expected[k], rtol=0, atol=1e-9)
            q[label] = aligned
        for field in ("reference", "time"):
            np.testing.assert_array_equal(q["Batch"][field], q["Rolling"][field])
        ref = q["Batch"]["reference"]
        origin = ref[0]
        ref = ref - origin
        map_ax.plot(*ref[:, :2].T, ls="--", color=INK, lw=1.4)
        for label, color, ls in [("Batch", ORANGE, "-."), ("Rolling", TEAL, "-")]:
            track = q[label]["initial_aligned"] - origin
            map_ax.plot(*track[:, :2].T, color=color, ls=ls, lw=1.1)
            map_ax.scatter(*track[-1, :2], color=color, marker="x", s=17, zorder=4)
            elapsed = q[label]["time"] - q[label]["time"][0]
            err_ax.plot(
                elapsed, np.linalg.norm((track - ref)[:, :2], axis=1), color=color, ls=ls, lw=1.15
            )
        map_ax.scatter(0, 0, color=INK, s=11, zorder=6)
        map_ax.scatter(*ref[-1, :2], facecolor="white", edgecolor=INK, s=17, zorder=6)
        start_offset, finish_offset = {
            "urban": ((15, -15), (10, 20)),
            "loop": ((-13, -17), (14, 12)),
            "b0": ((12, 11), (14, 12)),
        }[tag]
        for label, point, offset in (
            ("Start", ref[0, :2], start_offset),
            ("RTK finish", ref[-1, :2], finish_offset),
        ):
            map_ax.annotate(
                label,
                xy=point,
                xytext=offset,
                textcoords="offset points",
                fontsize=7,
                ha="left" if offset[0] > 0 else "right",
                va="center",
                arrowprops={"arrowstyle": "-", "color": GRAY, "lw": 0.65, "shrinkB": 3},
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
                zorder=8,
            )
        map_ax.set_title(title, fontweight="bold", pad=6)
        map_ax.set_aspect("equal", adjustable="datalim")
        map_ax.set_xlabel("East [m]")
        err_ax.set(xlabel="Scored time [s]", ylim=(0, None))
        if col == 0:
            map_ax.set_ylabel("North [m]")
            err_ax.set_ylabel("XY error [m]")
    fig.legend(
        handles=[
            Line2D([], [], color=color, ls=style, label=label)
            for label, color, style in [
                ("RTK reference", INK, "--"),
                ("Batch", ORANGE, "-."),
                ("Rolling", TEAL, "-"),
            ]
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        ncols=3,
        frameon=False,
    )
    save(fig, "trajectory_comparison")


def diagnostic():
    baseline = read(RESULTS / "20261118-msc-lag-loop-02/report.json")
    isolation = read(RESULTS / "20261118-msc-lag-isolation-01/report.json")
    a, b = [
        run["scenes"]["loop"]["cases"]["condensed-compact"]["metrics"]
        for run in [baseline, isolation]
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.13), layout="constrained")
    for i, row in enumerate(["horizontal_endpoint_m", "horizontal_rmse_m"]):
        axes[0].barh([i + 0.14, i - 0.14], [a[row], b[row]], height=0.24, color=[ORANGE, TEAL])
        for y, value in [(i + 0.14, a[row]), (i - 0.14, b[row])]:
            axes[0].text(value + 1, y, f"{value:.2f}", va="center", fontsize=7)
    axes[0].set(
        title="A   Same compact final smoother",
        yticks=[0, 1],
        yticklabels=["Endpoint", "Route RMS"],
        xlabel="Loop A0 horizontal error [m]",
        xlim=(0, 97),
        ylim=(-0.38, 1.38),
    )
    axes[0].invert_yaxis()
    # These are release delays of the normal prefix, excluding the flush tick.
    styles = [
        ("urban", "Urban A0", GRAY, "--"),
        ("loop", "Loop A0", TEAL, "-"),
        ("b0", "Loop B0", ORANGE, ":"),
    ]
    for tag, label, color, ls in styles:
        with np.load(ROLL / f"{tag}_{POLICY}.npz") as z:
            release, clock = z["release_time"], z["radar_time"]
            normal = release < release[-1]
            delay = np.sort((release - clock)[normal])
            assert delay.min() >= 4 and delay.max() <= 4.25
        axes[1].plot(
            delay,
            np.arange(1, len(delay) + 1) / len(delay) * 100,
            color=color,
            ls=ls,
            lw=1.3,
            label=label,
        )
    axes[1].set(
        title="B   Scheduled release, normal ticks",
        xlabel="Delay from radar timestamp [s]",
        ylabel="Cumulative knots [%]",
        xlim=(3.995, 4.255),
        ylim=(0, 102),
    )
    axes[1].legend(loc="upper left", frameon=False, fontsize=7)
    save(fig, "ablation_latency")
    print(
        "Compact Loop A0 endpoint/RMS values:",
        [a[k] for k in ("horizontal_endpoint_m", "horizontal_rmse_m")],
        [b[k] for k in ("horizontal_endpoint_m", "horizontal_rmse_m")],
    )


if __name__ == "__main__":
    scan_figure()
    trajectories()
    diagnostic()
    model_tradeoff()
    print("Verified raw scan tile scores and the six trajectory metric pairs.")
