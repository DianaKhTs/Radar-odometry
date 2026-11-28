"""Compare frozen integrated trajectories with RTK using existing metric conventions."""

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

from dsp_project.evaluation import evaluate_positions
from dsp_project.mscrad4r import geodetic_enu, load_export

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1].parent
COLOR = "#087F8C"
REFERENCE = "#293943"
plt.rcParams.update(
    {
        "font.size": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.18,
        "pdf.fonttype": 42,
        "savefig.bbox": "tight",
    }
)


def main() -> None:
    manifest, summary = {}, {}

    def record(path: Path) -> Path:
        manifest[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        return path

    def save(fig: plt.Figure, name: str) -> None:
        for extension in ["png", "pdf", "svg"]:
            fig.savefig(HERE / f"{name}.{extension}", dpi=220)
        plt.close(fig)

    for label, folder, run, scope in [
        ("Urban A0", "URBAN_A0", "20261117-msc-initialization-02", "Development recording"),
        (
            "Loop A0",
            "LOOP_A0",
            "20261117-msc-loop-supported-prefix-01",
            "Conditional prefix only; full frozen admission failed",
        ),
    ]:
        directory = ROOT / "results" / run
        report = json.loads(record(directory / "report.json").read_text())
        review = json.loads(record(directory / "horizontal_review.json").read_text())
        t_ref, fix = load_export(
            record(ROOT / "data/raw/mscrad4r" / folder / "4_NAVIGATION/RTK_GPS.txt"), 6
        )
        reference = geodetic_enu(fix)
        with np.load(record(directory / "full_prefix_20s_1s.npz")) as data:
            start = float(data["time"][0])
        with np.load(record(directory / "control_5s_1s.npz")) as data:
            mask = data["time"] >= start
            metrics, aligned = evaluate_positions(
                data["time"][mask],
                data["position"][mask],
                Rotation.from_quat(data["quaternion_xyzw"][mask]),
                t_ref,
                reference,
                np.array(report["calibration"]["T_imu_radar"])[:3, :3] @ [0, 0, 1],
            )
        t, p, gt = (aligned[k] for k in ["time", "initial_aligned", "reference"])
        error = p - gt
        horizontal = np.linalg.norm(error[:, :2], axis=1)
        hrms = float(np.sqrt(np.mean(horizontal**2)))
        zrms = float(np.sqrt(np.mean(error[:, 2] ** 2)))
        expected = review["matched_selected_metrics"]["control_5s_1s"]
        for value, key in [
            (hrms, "horizontal_rmse_m"),
            (zrms, "height_rmse_m"),
            (metrics["endpoint_error_m"], "endpoint_error_m"),
            (metrics["duration_s"], "duration_s"),
        ]:
            np.testing.assert_allclose(value, expected[key], atol=1e-8)
        assert np.isfinite(p).all() and np.isfinite(gt).all()
        # Subtract one common origin; no additional fit or independent normalization.
        origin = gt[0].copy()
        p, gt = p - origin, gt - origin
        elapsed = t - t[0]
        identifier = folder.lower()
        subtitle = (
            f"{scope}\nOriginal 5 s Cauchy radar–gyro; existing matched ≈20 s start; "
            "initial moving-segment yaw + translation, no scale"
        )
        fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout="constrained")
        axes[0].plot(gt[:, 0], gt[:, 1], color=REFERENCE, lw=2, ls="--", label="RTK reference")
        axes[0].plot(p[:, 0], p[:, 1], color=COLOR, lw=1.7, label="Integrated radar–gyro")
        axes[0].scatter(gt[0, 0], gt[0, 1], color="black", s=35, zorder=5, label="Common start")
        axes[0].scatter(p[-1, 0], p[-1, 1], color=COLOR, marker="X", s=55, zorder=5)
        axes[0].set(
            xlabel="East relative to matched start [m]",
            ylabel="North relative to matched start [m]",
            title="Horizontal trajectory",
        )
        axes[0].set_aspect("equal", adjustable="datalim")
        axes[0].legend(frameon=False, fontsize=9)
        axes[1].plot(elapsed, gt[:, 2], color=REFERENCE, lw=2, ls="--", label="RTK reference")
        axes[1].plot(elapsed, p[:, 2], color=COLOR, lw=1.7, label="Integrated radar–gyro")
        axes[1].set(
            xlabel="Time from matched start [s]",
            ylabel="Relative height [m]",
            title="Height (no flattening)",
        )
        axes[1].legend(frameon=False, fontsize=9)
        axes[2].plot(elapsed, horizontal, color=COLOR, label="Horizontal error norm")
        axes[2].plot(elapsed, error[:, 2], color="#DB6A37", label="Signed height error")
        axes[2].axhline(0, color="gray", lw=0.6)
        axes[2].set(
            xlabel="Time from matched start [s]",
            ylabel="Position error [m]",
            title=f"Horizontal RMS {hrms:.2f} m; height RMS {zrms:.2f} m",
        )
        axes[2].legend(frameon=False, fontsize=9)
        fig.suptitle(f"{label}: integrated trajectory versus RTK\n{subtitle}", fontsize=14)
        save(fig, f"{identifier}_comparison")
        fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
        ax.plot(gt[:, 0], gt[:, 1], color=REFERENCE, lw=2, ls="--", label="RTK position reference")
        ax.plot(p[:, 0], p[:, 1], color=COLOR, lw=2, label="Integrated radar–gyro (original 5 s)")
        ax.scatter(gt[0, 0], gt[0, 1], color="black", s=40, zorder=4, label="Matched start")
        ax.scatter(
            p[-1, 0], p[-1, 1], color=COLOR, marker="X", s=65, zorder=4, label="Estimated end"
        )
        ax.scatter(
            gt[-1, 0], gt[-1, 1], color=REFERENCE, marker="o", s=35, zorder=4, label="Reference end"
        )
        ax.set_aspect("equal", adjustable="datalim")
        ax.set(
            xlabel="East relative to matched start [m]",
            ylabel="North relative to matched start [m]",
            title=f"{label}: horizontal trajectory",
        )
        ax.legend(frameon=False, fontsize=10)
        fig.suptitle(
            f"{scope}\nInitial moving-segment yaw + translation; no scale fit", fontsize=11
        )
        save(fig, f"{identifier}_xy")
        summary[folder] = {
            "source_run": run,
            "scope": scope,
            "method": "control_5s_1s",
            "matched_start_unix_s": start,
            "samples": len(t),
            "duration_s": metrics["duration_s"],
            "reference_distance_m": metrics["reference_distance_m"],
            "horizontal_rmse_m": hrms,
            "height_rmse_m": zrms,
            "endpoint_error_m": metrics["endpoint_error_m"],
        }
    record(Path(__file__).resolve())
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (HERE / "evidence_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
