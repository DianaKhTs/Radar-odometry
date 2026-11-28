"""Matched frozen-candidate experiments using the existing numerical implementations."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from dsp_project.audit import sha256
from dsp_project.baseline_study import outage_metrics
from dsp_project.evaluation import evaluate_trajectory
from dsp_project.fusion_experiment import filter_stream
from dsp_project.reference import Reference
from dsp_project.snail import load_imu, load_transforms
from dsp_project.stationarity import detect_stops, initialize_first_stationary
from dsp_project.tilt_aiding import gravity_observations
from dsp_project.trajectory import reconstruct


def load_inputs(run: Path, protocol: dict) -> dict:
    """Regress old baseline, then unify initialization without reading reference poses."""
    if run.is_file():
        meta = json.loads(run.read_text())
        root = Path(meta["sequence"])
        vp, cp, rp = [Path(meta[k]) for k in ["velocity", "covariance", "reference"]]
        audit = json.loads(Path(meta["audit"]).read_text())
        if audit["imu"]["mti3dk"]["status"] != "valid":
            raise ValueError("Primary IMU audit invalid")
        provenance = [run, Path(meta["audit"])]
    else:
        meta = json.loads((run / "report.json").read_text())
        root = Path(meta["environment"]["storage"]["path"])
        paths = [Path(p) for p in meta["input_sha256"]]
        vp = next(p for p in paths if p.name == "velocity.csv")
        cp = next(p for p in paths if p.suffix == ".npz")
        rp = next(p for p in paths if p.name == "ref_tls_T_xt32.csv")
        provenance = [run / "report.json", run / "radar_gyro.npz"]
    ti, a, g = load_imu(root / "mti3dk/imu.txt")
    tf = load_transforms(root / "tf_static.launch")
    ir = np.linalg.solve(tf["base_link_T_mti3dk"], tf["base_link_T_ars548"])
    with vp.open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["method"] == "cauchy"]
    if not rows or any(r["status"] != "ok" for r in rows):
        raise ValueError("Invalid Cauchy stream")
    rt = np.array([float(r["time"]) for r in rows])
    rv = np.array([[float(r["v" + x]) for x in "xyz"] for r in rows])
    with np.load(cp) as saved:
        if not np.array_equal(rt, saved["time"]):
            raise ValueError("Covariance time mismatch")
        c = saved["expanded_covariance"].copy()
        expected = (
            saved["covariance"] + np.diag(protocol["covariance"]["floor_variance_m2_s2"])
        ) * protocol["covariance"]["inflation"]
        if not np.allclose(c, expected, rtol=1e-9, atol=1e-12):
            raise ValueError("Frozen covariance model mismatch")
    regression = None
    if not run.is_file():
        oldinit = meta["initialization"]
        with np.load(run / "radar_gyro.npz") as old:
            use = (ti >= old["time"][0]) & (ti <= old["time"][-1])
            p, _, _ = reconstruct(
                ti[use],
                a[use],
                g[use],
                Rotation.from_quat(old["quaternion_xyzw"][0]),
                np.array(oldinit["gyro_bias_rad_s"]),
                np.array(oldinit["accel_correction_m_s2"]),
                radar_time=rt,
                radar_velocity=rv,
                imu_from_radar=ir,
            )
            regression = float(np.max(abs(p - old["position"])))
            if regression > 1e-9:
                raise ValueError("Legacy baseline regression failed")
    initial, bg, ba, info, stop = initialize_first_stationary(
        ti, a, g, rt, rv, c, protocol["stationarity"]
    )
    use = (ti >= info["end_unix_s"]) & (ti >= rt[0]) & (ti <= rt[-1])
    warm = (ti > info["end_unix_s"] - info["window_s"]) & (ti <= info["end_unix_s"])
    return dict(
        root=root,
        ti=ti,
        accel=a,
        gyro=g,
        t=ti[use],
        a=a[use],
        g=g[use],
        use=use,
        rt=rt,
        rv=rv,
        c=c,
        ir=ir,
        initial=initial,
        bg=bg,
        ba=ba,
        initialization=info,
        prior=np.array(info["state_covariance"]),
        gyro_cov=np.cov(g[warm].T),
        stop=stop,
        tf=tf,
        reference_path=rp,
        regression=regression,
        input_sha256={
            str(p): sha256(p)
            for p in provenance + [vp, cp, rp, root / "mti3dk/imu.txt", root / "tf_static.launch"]
        },
    )


def density_cases(data: dict, protocol: dict) -> dict:
    """A bounded, predeclared development study; never alters the frozen candidate."""
    base = np.repeat(
        [
            protocol["eskf"][k]
            for k in ["accel_density", "gyro_density", "gyro_bias_rw", "accel_bias_rw"]
        ],
        3,
    )
    cfg = protocol["density_development"]
    cases = {}
    for factor in cfg["all_multipliers"]:
        cases[f"eskf_all_{factor}"] = {"noise": base * factor}
    for group, index in [("accel", 0), ("gyro", 1)]:
        for factor in cfg["individual_white_multipliers"]:
            noise = base.copy()
            noise[3 * index : 3 * index + 3] *= factor
            cases[f"eskf_{group}_{factor}"] = {"noise": noise}
    for factor in cfg["all10_bias_multipliers"]:
        noise = base * 10
        noise[6:] = base[6:] * factor
        cases[f"eskf_white10_bias{factor}"] = {"noise": noise}
    end = data["initialization"]["end_unix_s"]
    warm = (data["ti"] > end - 5) & (data["ti"] <= end)
    # Stationary diagonal proxy is computed only on the designated pilot by the runner.
    proxy = np.r_[data["accel"][warm].std(axis=0), data["gyro"][warm].std(axis=0)] * np.sqrt(
        np.median(np.diff(data["ti"][warm]))
    )
    for spacing in cfg["update_spacing_s"]:
        cases[f"eskf_all10_spacing{spacing}"] = {"noise": base * 10, "spacing": spacing}
    cases["eskf_all10_zaru"] = {"noise": base * 10, "stop_mode": "gyro"}
    cases["eskf_proxy10_bias10"] = {
        "noise": np.r_[proxy * cfg["anisotropic_proxy_multiplier"], base[6:] * 10]
    }
    return cases


def run_method(
    data: dict,
    protocol: dict,
    method: str,
    keep: np.ndarray,
    variant: dict | None = None,
    stress: bool = False,
) -> tuple[np.ndarray, Rotation, dict, dict]:
    """Inference only. Recreate every tilt/stop observation from masked radar inputs."""
    rt, rv, c = data["rt"][keep], data["rv"][keep], data["c"][keep]
    t = data["t"]
    diag = {}
    arrays = {}
    if method.startswith("eskf"):
        base = np.repeat(
            [
                protocol["eskf"][k]
                for k in ["accel_density", "gyro_density", "gyro_bias_rw", "accel_bias_rw"]
            ],
            3,
        )
        variant = variant or {"noise": base * (10 if method == "eskf_10" else 1)}
        stop_options = {}
        if variant.get("stop_mode"):
            flags, evidence = detect_stops(
                data["ti"], data["accel"], data["gyro"], rt, rv, c, data["bg"], data["stop"]
            )
            stop_options = dict(
                stop_flags=flags,
                stop_evidence=evidence,
                stop_config=data["stop"],
                stop_mode=variant["stop_mode"],
            )
        p, r, diag = filter_stream(
            t,
            data["a"],
            data["g"],
            rt,
            rv,
            c,
            data["initial"],
            data["bg"],
            data["ba"],
            data["ir"],
            variant["noise"],
            data["gyro_cov"],
            protocol["eskf"]["nis_gate"],
            initial_covariance=data["prior"],
            min_update_interval=variant.get("spacing", 0),
            **stop_options,
        )
        arrays["bias_history"] = diag.pop("bias_history")
        updates = diag.pop("updates")
        for key in ["time", "nis", "accepted", "innovation"]:
            arrays["update_" + key] = np.array([u[key] for u in updates])
        diag["update_count"] = len(updates)
        diag["accepted_count"] = sum(u["accepted"] for u in updates)
        diag["nis_p50_p95"] = np.percentile(arrays["update_nis"], [50, 95]).tolist()
        diag["innovation_lag1"] = [
            float(np.corrcoef(x[:-1], x[1:])[0, 1]) for x in arrays["update_innovation"].T
        ]
        arrays["operational_support"] = np.ones(len(t), bool)
    else:
        obs = None
        if method.startswith("compensated"):
            obs, evidence = gravity_observations(
                data["ti"],
                data["accel"],
                data["gyro"],
                data["bg"],
                data["ba"],
                rt,
                rv,
                c,
                data["ir"],
                protocol["tilt"],
                minimum_window_start=data["initialization"]["end_unix_s"],
            )
            obs = obs[data["use"]]
            diag["tilt_decisions"] = evidence
            diag["tilt_updates"] = int(np.isfinite(obs[:, 0]).sum())
            for item in evidence:
                if item["accepted"]:
                    assert item["window_start"] >= data["initialization"]["end_unix_s"]
                    mask = (rt >= item["window_start"]) & (rt <= item["window_end"])
                    assert np.max(np.diff(rt[mask])) <= protocol["tilt"]["max_radar_gap_s"]
                    assert (
                        item["window_end"] - item["window_start"]
                        >= protocol["tilt"]["window_s"] - 1e-7
                    )
        kwargs = {}
        if method.endswith("_coast"):
            kwargs["inertial_coast_after_s"] = protocol["baseline"]["operational_max_radar_age_s"]
        p, r, age = reconstruct(
            t,
            data["a"],
            data["g"],
            data["initial"],
            data["bg"],
            data["ba"],
            radar_time=rt,
            radar_velocity=rv,
            imu_from_radar=data["ir"],
            max_radar_age=protocol["baseline"]["stress_max_radar_age_s"]
            if stress
            else protocol["baseline"]["operational_max_radar_age_s"],
            tilt_measurements=obs,
            tilt_gain=protocol["tilt"]["tilt_gain"],
            max_tilt_correction_deg=protocol["tilt"]["max_correction_deg"],
            **kwargs,
        )
        arrays["radar_age"] = age
        arrays["operational_support"] = age <= protocol["baseline"]["operational_max_radar_age_s"]
        if method.endswith("_coast"):
            arrays["operational_support"] = np.ones(len(t), bool)
        diag["nominal_age_violations"] = int(
            (age > protocol["baseline"]["operational_max_radar_age_s"]).sum()
        )
        diag["stress_hold_only"] = bool(stress and not method.endswith("_coast"))
    support = arrays["operational_support"]
    diag["age_supported_fraction"] = float(support.mean())
    diag["would_stop_at_unix_s"] = (
        float(t[np.flatnonzero(~support)[0]]) if not support.all() else None
    )
    return p, r, diag, arrays


def evaluation_reference(data: dict) -> tuple[np.ndarray, Rotation]:
    """Evaluation-only reference at the fixed primary IMU origin."""
    ref = Reference.load(data["reference_path"])
    t = data["t"]
    if not ref.valid_times(t).all():
        raise ValueError("Unsupported reference interval")
    rw = Slerp(ref.time - ref.time[0], ref.rotation)(t - ref.time[0])
    li = np.linalg.solve(data["tf"]["base_link_T_PandarXT-32"], data["tf"]["base_link_T_mti3dk"])
    return np.column_stack([np.interp(t, ref.time, x) for x in ref.position.T]) + rw.apply(
        li[:3, 3]
    ), rw * Rotation.from_matrix(li[:3, :3])


def score_saved(folder: Path, data: dict, cases: dict, protocol: dict) -> None:
    gt, gr = evaluation_reference(data)
    for name, record in cases.items():
        with np.load(folder / f"{name}.npz") as saved:
            p = saved["position"]
            r = Rotation.from_quat(saved["quaternion_xyzw"])
        record["metrics"], _ = evaluate_trajectory(data["t"], p, r, gt, gr)
        if "outage" in record:
            with np.load(folder / f"{record['method']}.npz") as full:
                record["outage_metrics"] = outage_metrics(
                    data["t"],
                    p,
                    r,
                    gt,
                    gr,
                    full["position"],
                    record["outage"]["start"],
                    record["outage"]["end"],
                    protocol["outages"]["recovery_s"],
                )
