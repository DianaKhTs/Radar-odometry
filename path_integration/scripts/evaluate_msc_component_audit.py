"""Audit individual and combined simplifications of the fixed MSC models."""

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from dsp_project.audit import sha256
from dsp_project.evaluation import evaluate_positions, horizontal_metrics
from dsp_project.gyro_calibration import integrate_gyro
from dsp_project.mscrad4r import geodetic_enu, load_export, load_raw_imu
from dsp_project.offline_velocity import integrate_linear, smooth_velocity, timestamp_weights
from dsp_project.stop_validation import correct_after_stop

ROOT = Path("results")
B0 = ROOT / "20261118-msc-loop-b0-validation-01"
LOOP_STOP = ROOT / "20261117-msc-stop-loop-03/report.json"


def interp(t, values, query):
    return np.column_stack([np.interp(query, t, x) for x in values.T])


def read(path):
    return json.loads(path.read_text())


def evaluate(tag, cfg, output, smoke, lean_inputs):
    paths = set()

    def source(p):
        paths.add(p)
        return p

    is_b0 = tag == "b0"

    def stage(name, filename):
        folders = {
            "hypothesis": "hypotheses",
            "bridge": "bridge",
            "recovery": "recovery",
            "offline": "offline",
        }
        if lean_inputs is not None and name in {"hypothesis", "bridge"}:
            p = lean_inputs / tag / folders[name]
        else:
            p = B0 / folders[name] if is_b0 else ROOT / f"20261117-msc-{name}-{tag}-01"
        return source(p / filename)

    sequence = {"urban": "URBAN_A0", "loop": "LOOP_A0", "b0": "LOOP_B0"}[tag]
    nav = Path("data/raw/mscrad4r") / sequence / "4_NAVIGATION"
    stop_report = source(
        B0 / "stops/report.json" if is_b0 else ROOT / f"20261117-msc-stop-{tag}-03/report.json"
    )
    stop = read(stop_report)
    ir = np.array(stop["calibration"]["T_imu_radar"])
    with np.load(stage("recovery", "cascade.npz")) as z:
        startup_time, initial = z["time"][0], Rotation.from_quat(z["quaternion_xyzw"][0])
    with np.load(stage("recovery", "scan_velocities.npz")) as z:
        rt = z["radar_time"]
    with np.load(stage("hypothesis", "candidates.npz")) as z:
        knots, native, target = z["time"], z["native"], z["target"]
    with np.load(stage("hypothesis", "spatial_support.npz")) as z:
        choice, tq = z["choice"], z["time"]
    selected_native = native[np.arange(len(knots)), choice]
    cascade_native = native[:, 0]
    ids = np.searchsorted(rt, knots)
    np.testing.assert_array_equal(rt[ids], knots)
    nominal = timestamp_weights(rt)[ids]
    bridge_report = read(stage("bridge", "report.json"))
    bridge = bridge_report["protocol"]
    options = bridge["smoothing"]
    with np.load(stage("bridge", "observations.npz")) as z:
        np.testing.assert_array_equal(z["time"], knots)
        confidence = z["confidence"]
        radar_flags = z["weak_geometry"] | z["recovered"]
    hypothesis_report = read(stage("hypothesis", "report.json"))
    if lean_inputs is not None:
        if not bridge_report.get("radar_seed_only") or not hypothesis_report["binding"].get(
            "spatial_only"
        ):
            raise ValueError("Endpoint recipe requires radar-only confidence and two Cauchy starts")
        if hypothesis_report["binding"]["source_bridge_sha256"] != sha256(
            stage("bridge", "observations.npz")
        ):
            raise ValueError("Candidates use a different radar confidence stream")
    else:
        with stage("recovery", "scan_status.csv").open() as stream:
            status = list(csv.DictReader(stream))
        np.testing.assert_array_equal(rt, [float(row["time"]) for row in status])
        labels = np.array([status[j]["cascade"] for j in ids])
        radar_conf = np.ones(len(knots))
        quality = bridge["quality"]
        control_path = source(
            {
                "urban": ROOT / "20261117-msc-bias-transfer-urban-01/loop_full.npz",
                "loop": ROOT / "20261117-msc-horizontal-followup-03/loop_fixed_moderate.npz",
                "b0": B0 / "comparison/precalibrated_fixed_moderate.npz",
            }[tag]
        )
        with np.load(control_path) as z:
            tq, expected_p, expected_q = z["time"], z["position"], z["quaternion_xyzw"]
    ti, _, gyro = load_raw_imu(source(nav / "IMU.txt"))
    if np.diff(ti).max() > cfg["maximum_imu_gap_s"]:
        raise ValueError("IMU gap exceeds the frozen support")
    if startup_time != tq[0]:
        raise ValueError("The hypothesis checkpoint must start at the original initialization time")
    i0 = np.searchsorted(ti, tq[0])
    base = integrate_gyro(ti, gyro, np.zeros(3))
    base = (initial * base[i0].inv()) * base
    if lean_inputs is None:
        guards = knots > tq[0] + quality["startup_guard_s"]
        for mark in knots[radar_flags & guards]:
            ramp = np.clip(abs(knots - mark) / quality["taper_s"], 0, 1)
            radar_conf = np.minimum(
                radar_conf, quality["bad_confidence"] + (1 - quality["bad_confidence"]) * ramp
            )
        radar_conf[~guards] = 1
        candidate_cfg = hypothesis_report["protocol"]
        radar_targets = np.zeros(len(knots), bool)
        for mark in knots[radar_conf < 1]:
            radar_targets |= abs(knots - mark) <= candidate_cfg["neighborhood_pad_s"]
    bias = np.asarray(
        (stop["estimate"] if tag == "loop" else read(source(LOOP_STOP))["estimate"])[
            "full_bias_rad_s"
        ]
    )

    def pose(gyro_offset=True, tilt=True):
        offset = bias if gyro_offset else np.zeros(3)
        if tag == "loop":
            estimate = dict(stop["estimate"], full_bias_rad_s=offset.tolist())
            q, _, evidence = correct_after_stop(
                ti,
                gyro,
                base,
                estimate,
                "full_bias_tilt" if tilt else "full_bias",
                stop["protocol"],
            )
            activation = evidence["activation_time"]
        else:
            activation = tq[0]
            q = Rotation.concatenate(
                [base[:i0], initial * integrate_gyro(ti[i0:], gyro[i0:], offset)]
            )
        projected = Slerp(ti - ti[0], q)(knots - ti[0]).as_quat()
        early = knots < activation
        projected[early] = Slerp(ti - ti[0], base)(knots[early] - ti[0]).as_quat()
        omega = interp(ti, gyro, knots) - (~early)[:, None] * offset
        return q[np.searchsorted(ti, tq)], Rotation.from_quat(projected), omega

    default_q, default_r, default_w = pose(tilt=lean_inputs is None)
    if lean_inputs is None:
        np.testing.assert_allclose(
            (default_q.inv() * Rotation.from_quat(expected_q)).magnitude(), 0, atol=5e-11
        )

        # Test numerical simplification with the exact same observations and knots.
        streams = {"spatial": selected_native, "cascade": cascade_native}
        weights = {
            "inherited": confidence,
            "radar_only": radar_conf,
            "uniform": np.ones(len(knots)),
        }
        keep_all = np.ones(len(knots), bool)
        control = "spatial_huber_inherited"
    else:
        keep_all = np.ones(len(knots), bool)
        control = "endpoint_model"
    cases = {}
    trajectories = {}
    query = tq[tq <= tq[0] + 45] if smoke else tq

    def replay(
        name, obs, kind, fidelity, keep=keep_all, attitude=None, lever=True, unit_time=False
    ):
        k = knots[keep]
        max_gap = float(np.diff(k).max()) if len(k) >= 2 else None
        cases[name] = {"radar_knots": len(k), "max_gap_s": max_gap}
        if (
            max_gap is None
            or k[0] > query[0]
            or k[-1] < query[-1]
            or not 0 < max_gap <= cfg["maximum_radar_bracket_s"]
        ):
            cases[name].update(status="rejected", reason="Existing radar support guard")
            return
        rotation, qr, omega = (
            attitude if attitude is not None else (default_q, default_r, default_w)
        )
        body = obs @ ir[:3, :3].T
        if lever:
            body -= np.cross(omega, ir[:3, 3])
        velocity = qr.apply(body)[keep]
        if kind != "raw":
            time_weight = np.ones(len(knots)) * np.mean(nominal) if unit_time else nominal
            velocity, _ = smooth_velocity(
                k,
                velocity,
                (time_weight * fidelity)[keep],
                tau_s=cfg["tau_s"],
                order=1,
                loss=kind,
                **options,
            )
        position = integrate_linear(k, velocity, query)
        if lean_inputs is None and name == control:
            np.testing.assert_allclose(position, expected_p[: len(query)], atol=1e-10, rtol=0)
        trajectories[name] = (position, rotation[: len(query)])
        cases[name]["status"] = "ok"

    if lean_inputs is not None:
        replay(control, selected_native, "quadratic", confidence)
        if control in trajectories:
            position, rotation = trajectories[control]
            np.savez_compressed(
                output / f"{tag}_endpoint_model.npz",
                time=query,
                position=position,
                quaternion_xyzw=rotation.as_quat(),
            )
    else:
        for source_name, observations in streams.items():
            replay(f"{source_name}_raw", observations, "raw", weights["uniform"])
            for loss in ["huber", "quadratic"]:
                for name, fidelity in weights.items():
                    replay(f"{source_name}_{loss}_{name}", observations, loss, fidelity)
        replay("no_timestamp_weight", selected_native, "huber", confidence, unit_time=True)
        replay(
            "no_gyro_offset", selected_native, "huber", confidence, attitude=pose(gyro_offset=False)
        )
        if tag == "loop":
            no_tilt = pose(tilt=False)
            replay("no_stop_tilt", selected_native, "huber", confidence, attitude=no_tilt)
            for loss in ["huber", "quadratic"]:
                for key, fidelity in weights.items():
                    replay(
                        f"bias_only_spatial_{loss}_{key}",
                        selected_native,
                        loss,
                        fidelity,
                        attitude=no_tilt,
                    )
            replay(
                "bias_only_spatial_raw",
                selected_native,
                "raw",
                weights["uniform"],
                attitude=no_tilt,
            )
            replay("bias_only_cascade_huber", cascade_native, "huber", confidence, attitude=no_tilt)
            extended = np.isin(labels, ["original", "extend_cauchy"])
            replay(
                "bias_only_extension_spatial_frozen",
                selected_native,
                "huber",
                confidence,
                keep=extended,
                attitude=no_tilt,
            )
            replay(
                "bias_only_no_timestamp_weight",
                selected_native,
                "huber",
                confidence,
                attitude=no_tilt,
                unit_time=True,
            )
            replay(
                "no_stop_update",
                selected_native,
                "huber",
                confidence,
                attitude=pose(gyro_offset=False, tilt=False),
            )
        replay("no_lever_diagnostic", selected_native, "huber", confidence, lever=False)

        # First test pure scan removal on a matched availability policy. When a
        # disabled recovery creates an unbridgeable gap, no truncated score is ranked.
        for cut, keep in [
            ("original_only", labels == "original"),
            ("extension_only", np.isin(labels, ["original", "extend_cauchy"])),
        ]:
            replay(f"{cut}_cascade", cascade_native, "huber", confidence, keep=keep)
            # Isolate scan-availability loss separately from replacing spatial picks.
            replay(f"{cut}_spatial_frozen", selected_native, "huber", confidence, keep=keep)
    np.savez_compressed(
        output / f"{tag}_positions.npz",
        time=query,
        **{name: state[0] for name, state in trajectories.items()},
    )
    # Values from the reference never affect which trajectories are generated.
    tg, fix = load_export(source(nav / "RTK_GPS.txt"), 6)
    ref = geodetic_enu(fix)
    yaw = read(stage("offline", "report.json"))["fixed_scoring_yaw_rad"]
    for name, (p, q) in trajectories.items():
        _, aligned = evaluate_positions(query, p, q, tg, ref, ir[:3, 2], initial_yaw_rad=yaw)
        m = horizontal_metrics(aligned)
        r = aligned["reference"][:, :2]
        length = float(np.linalg.norm(np.diff(r, axis=0), axis=1).sum())
        cases[name].update(
            m,
            reference_xy_m=length,
            endpoint_pct=100 * m["horizontal_endpoint_m"] / length,
            rms_pct=100 * m["horizontal_rmse_m"] / length,
        )
    return {
        "scoring_yaw_rad": yaw,
        "control": control,
        "spatial_changes": int(np.count_nonzero(choice)),
        "full_confidence_downweighted": int(np.count_nonzero(confidence < 1)),
        **(
            {
                "radar_only_downweighted": int(np.count_nonzero(radar_conf < 1)),
                "radar_only_target_differences": int(np.count_nonzero(target != radar_targets)),
            }
            if lean_inputs is None
            else {}
        ),
        "inputs": {str(p): sha256(p) for p in sorted(paths)},
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--scenes", nargs="+", choices=["urban", "loop", "b0"], default=["urban", "loop", "b0"]
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--lean-inputs", type=Path, help="Replay only the selected endpoint recipe")
    args = parser.parse_args()
    started = time.perf_counter()
    cfg_path = Path("configs/msc_component_audit.json")
    cfg = read(cfg_path)
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "protocol": cfg,
        "smoke": args.smoke,
        "lean_recipe": args.lean_inputs is not None,
        "scenes": {
            tag: evaluate(tag, cfg, args.output, args.smoke, args.lean_inputs)
            for tag in args.scenes
        },
        "source_sha256": {str(p): sha256(p) for p in [Path(__file__), cfg_path]},
        "revision": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        or None,
        "working_tree_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"])),
        "runtime_s": time.perf_counter() - started,
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (args.output / Path(__file__).name).write_text(Path(__file__).read_text())


if __name__ == "__main__":
    main()
