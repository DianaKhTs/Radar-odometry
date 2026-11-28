"""Plot the rolling and batch trajectories' vertical error on the scored clock."""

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
BATCH = RESULTS / "20261118-msc-endpoint-model-01"
ROLL = RESULTS / "20261118-msc-fixed-lag-selected-01"
POLICY = "seed8-lag3-final1"
COLORS = {"Batch": "#b3552b", "Rolling": "#087f82"}
STYLES = {"Batch": "-.", "Rolling": "-"}
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": "#1c3040",
        "axes.labelcolor": "#1c3040",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.2,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
    }
)


def read(path):
    return json.loads(path.read_text())


def main():
    batch_report = read(BATCH / "report.json")["scenes"]
    rolling_report = read(ROLL / "report.json")["scenes"]
    scenes = {"urban": "Urban A0", "loop": "Loop A0", "b0": "Loop B0"}
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.44), layout="constrained")
    fig.set_layout_engine("constrained", rect=(0, 0, 1, 0.86))
    for tag, ax in zip(scenes, axes, strict=True):
        folder = scenes[tag].upper().replace(" ", "_")
        times, fixes = load_export(
            ROOT / "data/raw/mscrad4r" / folder / "4_NAVIGATION/RTK_GPS.txt", 6
        )
        reference = geodetic_enu(fixes)
        stage = (
            RESULTS / "20261118-msc-loop-b0-validation-01/stops/report.json"
            if tag == "b0"
            else RESULTS / f"20261117-msc-stop-{tag}-03/report.json"
        )
        forward = np.array(read(stage)["calibration"]["T_imu_radar"])[:3, 2]
        yaw = batch_report[tag]["scoring_yaw_rad"]
        report = rolling_report[tag]
        with (
            np.load(BATCH / f"{tag}_endpoint_model.npz") as batch,
            np.load(ROLL / f"{tag}_{POLICY}.npz") as rolling,
        ):
            time = batch["time"]
            np.testing.assert_array_equal(time, rolling["time"])
            attitude = Rotation.from_quat(batch["quaternion_xyzw"])
            cases = {
                "Batch": (batch["position"], report["control"]),
                "Rolling": (rolling["position"], report["cases"][POLICY]["metrics"]),
            }
            rms = []
            for label, (pos, saved) in cases.items():
                _, aligned = evaluate_positions(
                    time, pos, attitude, times, reference, forward, initial_yaw_rad=yaw
                )
                checked = horizontal_metrics(aligned)
                for key in ("horizontal_rmse_m", "horizontal_endpoint_m"):
                    np.testing.assert_allclose(checked[key], saved[key], rtol=0, atol=1e-9)
                err = aligned["initial_aligned"][:, 2] - aligned["reference"][:, 2]
                clock = aligned["time"] - aligned["time"][0]
                rms.append(float(np.sqrt(np.mean(err**2))))
                ax.plot(clock, err, color=COLORS[label], ls=STYLES[label], lw=1.6)
            ax.axhline(0, color="#1c3040", lw=0.8, alpha=0.55)
            ax.set(
                title=f"{scenes[tag]}\nRMS {rms[0]:.1f} → {rms[1]:.1f} m", xlabel="Scored time [s]"
            )
            print(f"{tag} height RMS: batch {rms[0]:.6f} m, rolling {rms[1]:.6f} m")
    axes[0].set_ylabel("Signed height error [m]")
    fig.legend(
        handles=[
            Line2D([], [], color=COLORS[label], ls=STYLES[label], lw=2, label=label)
            for label in COLORS
        ],
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 1),
        ncols=2,
    )
    fig.savefig(HERE / "height_error.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
