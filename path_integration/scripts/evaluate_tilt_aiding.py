"""Fixed causal compensated-tilt development comparison; no parameter fitting."""

import argparse
import csv
import json
import time
import tomllib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from dsp_project.audit import sha256
from dsp_project.cli import environment_report
from dsp_project.evaluation import evaluate_trajectory
from dsp_project.reference import Reference
from dsp_project.snail import load_imu, load_transforms
from dsp_project.tilt_aiding import gravity_observations
from dsp_project.trajectory import reconstruct

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--config", type=Path, default=Path("configs/tilt_aiding.toml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = tomllib.loads(args.config.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    paths = list(Path("src/dsp_project").glob("*.py")) + [Path(__file__), args.config]
    with ZipFile(args.output / "source_snapshot.zip", "x", compression=ZIP_DEFLATED) as archive:
        for p in paths:
            archive.write(p, str(p.resolve().relative_to(Path.cwd())))
    report = {
        "config": cfg,
        "source_sha256": {str(p): sha256(p) for p in paths},
        "environment": environment_report(Path(".")),
        "recordings": [],
        "policy": (
            "Fixed development comparison. Original initialization/calibration/radar velocity; "
            "no reference used to form observations. Conditional covariance floors "
            "are not identified sensor calibration."
        ),
    }
    fig, axes = plt.subplots(
        len(args.runs), 2, figsize=(12, 3.3 * len(args.runs)), squeeze=False, layout="constrained"
    )
    for row, run in enumerate(args.runs):
        start = time.perf_counter()
        meta = json.loads((run / "report.json").read_text())
        sequence = Path(meta["environment"]["storage"]["path"])
        sources = [Path(p) for p in meta["input_sha256"]]
        vp = next(p for p in sources if p.name == "velocity.csv")
        cp = next(p for p in sources if p.suffix == ".npz")
        rp = next(p for p in sources if p.name == "ref_tls_T_xt32.csv")
        ti, a, g = load_imu(sequence / "mti3dk/imu.txt")
        tf = load_transforms(sequence / "tf_static.launch")
        ir = np.linalg.solve(tf["base_link_T_mti3dk"], tf["base_link_T_ars548"])
        with np.load(run / "radar_gyro.npz") as saved:
            t = saved["time"]
            initial = Rotation.from_quat(saved["quaternion_xyzw"][0])
            old = saved["position"]
        use = (ti >= t[0]) & (ti <= t[-1])
        assert np.array_equal(t, ti[use])
        bg = np.array(meta["initialization"]["gyro_bias_rad_s"])
        ba = np.array(meta["initialization"]["accel_correction_m_s2"])
        with vp.open() as stream:
            rows = [r for r in csv.DictReader(stream) if r["method"] == "cauchy"]
        rt = np.array([float(r["time"]) for r in rows])
        rv = np.array([[float(r["v" + axis]) for axis in "xyz"] for r in rows])
        with np.load(cp) as saved:
            c = saved["expanded_covariance"]
            assert np.array_equal(rt, saved["time"])
        results = {}
        entry = {
            "sequence": str(sequence),
            "methods": {},
            "input_sha256": {
                str(p): sha256(p)
                for p in [
                    run / "report.json",
                    run / "radar_gyro.npz",
                    vp,
                    cp,
                    rp,
                    sequence / "mti3dk/imu.txt",
                    sequence / "tf_static.launch",
                ]
            },
        }
        for name in ["baseline", "uncompensated", "compensated"]:
            obs = None
            evidence = []
            if name != "baseline":
                obs, evidence = gravity_observations(
                    ti, a, g, bg, ba, rt, rv, c, ir, cfg, compensate=name == "compensated"
                )
                obs[ti < t[0] + cfg["window_s"]] = np.nan
                obs = obs[use]
                # Ignore events before the original estimator initialization.
            p, r, _ = reconstruct(
                t,
                a[use],
                g[use],
                initial,
                bg,
                ba,
                radar_time=rt,
                radar_velocity=rv,
                imu_from_radar=ir,
                tilt_measurements=obs,
                tilt_gain=cfg["tilt_gain"],
                max_tilt_correction_deg=cfg["max_correction_deg"],
            )
            if name == "baseline":
                assert np.max(abs(p - old)) < 1e-9
            results[name] = (p, r)
            date = sequence.parent.name
            np.savez_compressed(
                args.output / f"{date}_{name}.npz", time=t, position=p, quaternion_xyzw=r.as_quat()
            )
            entry["methods"][name] = {
                "observations": [e for e in evidence if e["time"] >= t[0]],
                "applied_updates": 0 if obs is None else int(np.isfinite(obs[:, 0]).sum()),
            }
        # Save every non-oracle estimate before loading reference poses.
        ref = Reference.load(rp)
        rw = Slerp(ref.time - ref.time[0], ref.rotation)(t - ref.time[0])
        li = np.linalg.solve(tf["base_link_T_PandarXT-32"], tf["base_link_T_mti3dk"])
        gr = rw * Rotation.from_matrix(li[:3, :3])
        gt = np.column_stack([np.interp(t, ref.time, col) for col in ref.position.T]) + rw.apply(
            li[:3, 3]
        )
        for name, (p, r) in results.items():
            metrics, aligned = evaluate_trajectory(t, p, r, gt, gr)
            entry["methods"][name]["metrics"] = metrics
            axes[row, 0].plot(t - t[0], aligned[:, 2] - gt[:, 2], label=name)
            axes[row, 1].plot(
                t - t[0], np.linalg.norm(aligned[:, :2] - gt[:, :2], axis=1), label=name
            )
        for col, label in enumerate(["Vertical error [m]", "Horizontal error [m]"]):
            axes[row, col].set(title=sequence.parent.name, xlabel="Elapsed time [s]", ylabel=label)
            axes[row, col].legend()
            axes[row, col].grid(alpha=0.2)
        entry["runtime_s"] = time.perf_counter() - start
        report["recordings"].append(entry)
    fig.savefig(args.output / "comparison.png", dpi=140)
    plt.close(fig)
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                r["sequence"]: {
                    k: {
                        "updates": v["applied_updates"],
                        "ATE": v["metrics"]["ate_se3_rmse_m"],
                        "z": v["metrics"]["final_vertical_error_m"],
                    }
                    for k, v in r["methods"].items()
                }
                for r in report["recordings"]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
