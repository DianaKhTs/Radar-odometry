"""Recompute offline metrics, bracket/age support, masking and causal regressions."""

import argparse
import json
from pathlib import Path

import numpy as np
from numpy.testing import assert_array_equal as assert_array
from scipy.spatial.transform import Rotation

from dsp_project.audit import sha256
from dsp_project.evaluation import evaluate_positions, horizontal_metrics
from dsp_project.mscrad4r import geodetic_enu, load_export
from dsp_project.offline_velocity import reconstruct_offline
from dsp_project.velocity_recovery import continuous_support


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("study", type=Path)
    ap.add_argument("sequence", type=Path)
    ap.add_argument("--cascade", type=Path, required=True)
    ap.add_argument("--output", type=Path, help="Fresh verification receipt path")
    args = ap.parse_args()
    d = json.loads((args.study / "report.json").read_text())
    cfg = d["protocol"]
    tg, fix = load_export(args.sequence / "4_NAVIGATION/RTK_GPS.txt", 6)
    ref = geodetic_enu(fix)
    ir = np.array(d["calibration"]["T_imu_radar"])
    yaw = d["fixed_scoring_yaw_rad"]
    with np.load(args.study / "orientation.npz") as z:
        tq, quat = z["time"], z["quaternion_xyzw"]
    with np.load(args.study / "observations.npz") as z:
        rt, yw, accepted = z["radar_time"], z["world_velocity"], z["accepted"]
    old = json.loads((args.cascade / "report.json").read_text())
    with np.load(args.cascade / "cascade.npz") as z:
        assert_array(quat, z["quaternion_xyzw"])
        assert_array(tq, z["time"])
        with np.load(args.study / "nominal__causal_hold.npz") as base:
            assert_array(base["position"], z["position"])
            assert_array(base["time"], z["time"])
    result = {
        "source_sha256": sha256(Path(__file__)),
        "metric_recomputations": 0,
        "unchanged_causal_position_time_attitude": True,
        "masked_invariance_checks": 0,
        "support_checks": 0,
        "solver_checks": 0,
        "outage_metric_checks": 0,
        "real_replay_checks": 0,
    }
    common = {}
    for name, c in d["cases"].items():
        assert c["status"] == "ok", name
        with np.load(args.study / f"{name}.npz") as z:
            t, p = z["time"], z["position"]
        assert_array(t, tq[: len(t)])
        assert np.isfinite(p).all()
        mask = accepted.copy()
        if c["outage"]:
            begin, end = c["outage"]["start"], c["outage"]["end"]
            mask &= ~((rt >= begin) & (rt < end))
        if c["method"]["kind"] == "causal":
            age, stop = continuous_support(tq, rt, mask, 0.6)
            assert len(t) == stop
            assert age[:stop].max() <= 0.6
        else:
            valid = rt[mask]
            left = np.searchsorted(valid, tq[0], side="right") - 1
            gaps = np.flatnonzero(np.diff(valid[left:]) > cfg["maximum_bracket_s"])
            last = valid[left + gaps[0]] if len(gaps) else valid[-1]
            assert_array(t, tq[tq <= last])
            if c["outage"]:
                assert c["masked_value_invariance"]
                result["masked_invariance_checks"] += 1
            if c["method"]["kind"] == "smooth":
                solver = c["evidence"]["solver"]
                assert solver["converged"] and solver["objective_increases"] == 0
                result["solver_checks"] += 1
            if c["label"] == "drop1_0.5s" and c["method"]["name"] in [
                "linear",
                "accel_huber_0p3",
                "accel_huber_1",
            ]:
                tt, pp, _ = reconstruct_offline(
                    rt,
                    yw,
                    mask,
                    tq,
                    maximum_bracket_s=cfg["maximum_bracket_s"],
                    method=c["method"],
                    settings=cfg,
                )
                assert_array(t, tt)
                assert_array(p, pp)
                result["real_replay_checks"] += 1
        result["support_checks"] += 1
        for label, use in [
            ("native", np.ones(len(t), bool)),
            ("common", t <= d["common_end_unix_s"][c["label"]]),
        ]:
            m, a = evaluate_positions(
                t[use],
                p[use],
                Rotation.from_quat(quat[: len(t)][use]),
                tg,
                ref,
                ir[:3, :3] @ [0, 0, 1],
                initial_yaw_rad=yaw,
            )
            m.update(horizontal_metrics(a))
            e = a["initial_aligned"] - a["reference"]
            m["height_rmse_m"] = float(np.sqrt(np.mean(e[:, 2] ** 2)))
            assert m == c["metrics"][label], (name, label)
            if label == "common":
                if c["label"] in common:
                    assert_array(common[c["label"]], a["time"])
                common[c["label"]] = a["time"]
            result["metric_recomputations"] += 1
        if c["outage"] and c.get("outage_metrics") is not None:
            start, end = c["outage"]["start"], c["outage"]["end"]
            seconds = cfg["outages"]["recovery_s"]
            rz = Rotation.from_rotvec([0, 0, yaw])
            world = rz.apply(p - p[0])

            def change(points, clock, a, b):
                return np.array(
                    [np.interp(b, clock, col) - np.interp(a, clock, col) for col in points.T]
                )

            with np.load(args.study / f"nominal__{c['method']['name']}.npz") as z:
                ct, cp = z["time"], z["position"]
            cp = rz.apply(cp - cp[0])
            values = [
                change(world, t, start, end) - change(ref, tg, start, end),
                change(world, t, end, end + seconds) - change(ref, tg, end, end + seconds),
                change(world, t, start, end) - change(cp, ct, start, end),
            ]
            for value, key in zip(
                values,
                [
                    "horizontal_displacement_error_m",
                    "horizontal_recovery_error_m",
                    "horizontal_change_from_clean_m",
                ],
                strict=True,
            ):
                assert float(np.linalg.norm(value[:2])) == c["outage_metrics"][key]
            result["outage_metric_checks"] += 1
    assert (
        d["cases"]["nominal__causal_hold"]["metrics"]["native"]
        == old["cases"]["cascade"]["metrics"]["native"]
    )
    result["causal_metrics_equal_historical"] = True
    path = args.output or args.study / "verification.json"
    if path.exists():
        raise ValueError("Fresh receipt required")
    path.with_suffix(".py").write_text(Path(__file__).read_text())
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
