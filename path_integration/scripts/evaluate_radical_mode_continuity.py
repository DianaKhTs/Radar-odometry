"""Diagnose and suppress abrupt RaDICaL Doppler-mode switches."""

import argparse
import io
import json
import subprocess
from pathlib import Path
from zipfile import ZipFile

import matplotlib
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from dsp_project.audit import sha256
from dsp_project.gyro_calibration import integrate_gyro
from dsp_project.velocity import fit_robust_velocity

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

PERIOD = 64 * 0.4800833129250555
BAND = 0.6001041411563194


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = Path("results/20261128-radical-cauchy-prior-01/velocity.npz")
    imu = Path("results/20261117-radical-planar-02/imu.npz")
    cal = Path("results/20261128-radical-stops-01/calibration.json")
    with np.load(source) as z:
        t, ns = z["time"], z["timestamp_ns"]
        prior, previous = z["windowed_prior"], z["fallback_velocity"]
    with np.load(imu) as z:
        gt, gyro = (z["gyro_ns"] - ns[0]) * 1e-9, z["gyro"]
    bias = np.array(json.loads(cal.read_text())["gyro_bias_optical_rad_s"])
    lo, hi = np.searchsorted(gt, t[0], side="right") - 1, np.searchsorted(gt, t[-1]) + 1
    optical = Rotation.from_matrix([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
    q = Slerp(gt[lo:hi], integrate_gyro(gt[lo:hi], gyro[lo:hi], bias))(t)
    q = optical.inv() * q[0].inv() * q * optical
    files = sorted(Path(".").glob("in_car_all_hann-*.zip"))
    entries = {}
    for file in files:
        with ZipFile(file) as z:
            for name in z.namelist():
                if "/points_capon/frame_" in name and name.endswith(".npz") and "(" not in name:
                    entries[int(Path(name).stem[6:])] = file, name
    if set(entries) != set(range(len(t))):
        raise ValueError("Incomplete scans")
    result = np.full_like(prior, np.nan)
    mode = np.full(len(t), -1, int)
    scores = np.full((len(t), 3), np.nan)
    previous_valid = None
    args.output.mkdir(parents=True, exist_ok=False)
    with __import__("contextlib").ExitStack() as stack:
        archives = {f: stack.enter_context(ZipFile(f)) for f in files}
        for i in range(len(t)):
            if not np.isfinite(prior[i]).all():
                continue
            f, n = entries[i]
            with np.load(io.BytesIO(archives[f].read(n))) as z:
                if int(z["timestamp_ns"]) != ns[i]:
                    raise ValueError("Changed timestamps")
                keep = (z["range_m"] >= 1) & ~z["angle_at_search_edge"]
                theta = np.deg2rad(z["azimuth_deg"][keep])
                d = z["radial_velocity_m_s"][keep]
            rays = np.c_[np.cos(theta), np.sin(theta)]
            if previous_valid is None or t[i] - t[previous_valid] > 0.5:
                target = prior[i]
            else:
                target = (
                    q[i].inv().apply(q[previous_valid].apply(np.r_[result[previous_valid], 0]))[:2]
                )
            candidates = [prior[i], prior[i] + [PERIOD, 0], prior[i] - [PERIOD, 0]]
            choices = []
            for k, candidate in enumerate(candidates):
                alias = np.rint((-rays @ candidate - d) / PERIOD)
                unwrapped = d + PERIOD * alias
                v = candidate
                if len(d) >= 8:
                    try:
                        fit, ok, _ = fit_robust_velocity(
                            rays,
                            unwrapped,
                            loss_scale=0.4800833129250555,
                            max_iterations=1000,
                            tolerance=1e-7,
                            initial_velocity=candidate,
                        )
                        if ok and fit.condition <= 20 and (abs(fit.residuals) <= BAND).sum() >= 8:
                            v = fit.velocity
                    except ValueError:
                        pass
                # Continuity gate and clipped residual consensus are engineering
                # scores. They do not prove a candidate is a static-scene mode.
                e = d + rays @ v
                e = (e + PERIOD / 2) % PERIOD - PERIOD / 2
                radar_cost = np.mean(np.minimum((e / BAND) ** 2, 1)) if len(e) else 1.0
                distance = np.linalg.norm(v - target)
                scores[i, k] = radar_cost + 0.25 * min((distance / 3) ** 2, 100)
                choices.append(v)
            selected = int(np.argmin(scores[i]))
            # Do not extrapolate from stale modes across a gap.
            result[i] = choices[selected]
            mode[i] = selected
            previous_valid = i
            if i and i % 2000 == 0:
                print("processed", i, flush=True)
    np.savez_compressed(
        args.output / "velocity.npz",
        time=t,
        previous=previous,
        velocity=result,
        mode=mode,
        score=scores,
    )
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, sharey=True, layout="constrained")
    for ax, v, label, color in zip(
        axes,
        [previous, result],
        ["Existing fallback", "Continuity-selected modes"],
        ["gray", "blue"],
        strict=True,
    ):
        ax.scatter(t, np.linalg.norm(v, axis=1), s=2, color=color)
        ax.set(title=label, ylabel="Speed (m/s)", ylim=(0, 45))
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Time from first radar frame (s)")
    fig.savefig(args.output / "velocity_magnitude.png", dpi=160)
    plt.close(fig)
    summaries = {}
    for label, v in [("previous", previous), ("continuity", result)]:
        good = np.isfinite(v).all(axis=1)
        pairs = good[1:] & good[:-1] & (np.diff(t) < 0.1)
        jump = np.linalg.norm(v[1:][pairs] - v[:-1][pairs], axis=1)
        summaries[label] = {
            "valid_frames": int(good.sum()),
            "adjacent_jumps_above_10_m_s": int((jump > 10).sum()),
            "adjacent_jump_p99_m_s": float(np.quantile(jump, 0.99)),
        }
    report = {
        "assumptions": (
            "Two alternative forward-component offsets of plus/minus one Doppler period; "
            "score clipped modular residual and velocity continuity. Current radar and up "
            "to 0.5 s previous estimate; no independent truth. Turning, acceleration and "
            "Doppler alias identity may violate the model."
        ),
        "cases": summaries,
        "selected_shift_frames": int((mode > 0).sum()),
        "source_sha256": {str(p): sha256(p) for p in [Path(__file__), source, imu, cal, *files]},
        "revision": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        or None,
        "working_tree_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"])),
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
