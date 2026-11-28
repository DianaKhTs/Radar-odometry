"""Partition fixed-moderate horizontal errors by RTK motion regime."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from dsp_project.audit import sha256
from dsp_project.mscrad4r import geodetic_enu, load_export

CASES = {
    "Urban A0": ("URBAN_A0", "20261117-msc-bias-transfer-urban-01/loop_full.npz", "urban"),
    "Loop A0": ("LOOP_A0", "20261117-msc-horizontal-followup-03/loop_fixed_moderate.npz", "loop"),
    "Loop B0": (
        "LOOP_B0",
        "20261118-msc-loop-b0-validation-01/comparison/precalibrated_fixed_moderate.npz",
        "b0",
    ),
}


def interpolate(t, values, query):
    return np.column_stack([np.interp(query, t, v) for v in values.T])


def partition(time, estimate, gt, ref):
    """Use 1 s nonoverlapping bins and an exact endpoint remainder."""
    edges = np.r_[np.arange(0, time[-1], 1.0), time[-1]]
    dt = np.diff(edges)
    center = (edges[1:] + edges[:-1]) / 2
    r0 = interpolate(gt, ref, center)
    prev = r0 - interpolate(gt, ref, center - 1)
    after = interpolate(gt, ref, center + 1) - r0
    turn = np.rad2deg(
        np.arctan2(
            prev[:, 0] * after[:, 1] - prev[:, 1] * after[:, 0], np.sum(prev * after, axis=1)
        )
    )
    supported = (center - 1 >= gt[0]) & (center + 1 <= gt[-1])
    moving = np.minimum(np.linalg.norm(prev, axis=1), np.linalg.norm(after, axis=1)) > 3
    tags = np.full(len(center), "transition", dtype="U12")
    tags[~moving] = "slow/mixed"
    tags[moving & (abs(turn) <= 2)] = "straight"
    tags[moving & (turn >= 5)] = "left"
    tags[moving & (turn <= -5)] = "right"
    tags[~supported] = "edge"
    estimated = interpolate(time, estimate, edges)
    reference = interpolate(gt, ref, edges)
    e = estimated - reference
    ref_d = np.diff(reference, axis=0)
    speed = np.linalg.norm(ref_d, axis=1)
    direction = np.divide(ref_d, speed[:, None], out=np.zeros_like(ref_d), where=speed[:, None] > 0)
    error = np.diff(e, axis=0)
    full = np.isclose(dt, 1, atol=1e-9, rtol=0)
    along = np.sum(error * direction, axis=1)
    cross = direction[:, 0] * error[:, 1] - direction[:, 1] * error[:, 0]
    squared = np.sum(error**2, axis=1)
    out = {}
    for name in ["straight", "left", "right", "turns", "transition", "slow/mixed", "edge"]:
        mask = np.isin(tags, ["left", "right"]) if name == "turns" else tags == name
        m = mask & full
        out[name] = {
            "full_windows": int(m.sum()),
            "mean_ref_speed_m_s": float(np.mean(speed[m])) if m.any() else None,
            "along_rms_m": float(np.sqrt(np.mean(along[m] ** 2))) if m.any() else None,
            "cross_rms_m": float(np.sqrt(np.mean(cross[m] ** 2))) if m.any() else None,
            "local_xy_rms_m": float(np.sqrt(np.mean(squared[m]))) if m.any() else None,
            "share_squared_1s_error_pct": float(100 * squared[m].sum() / squared[full].sum()),
            "endpoint_contribution_en_m": error[mask].sum(axis=0).tolist(),
        }
    np.testing.assert_allclose(
        np.sum([d["endpoint_contribution_en_m"] for k, d in out.items() if k != "turns"], axis=0),
        e[-1] - e[0],
        atol=1e-9,
        rtol=0,
    )
    affected = (center >= 258) & (center < 268) & full
    return {
        "n_1s": int(full.sum()),
        "endpoint_error_en_m": (e[-1] - e[0]).tolist(),
        "groups": out,
        "worst_1s": {
            "center_s": float(center[np.argmax(squared)]),
            "regime": str(tags[np.argmax(squared)]),
            "error_m": float(np.sqrt(squared.max())),
        },
        "regimes_258_268_s": dict(
            zip(*[v.tolist() for v in np.unique(tags[affected], return_counts=True)], strict=True)
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = Path("results")
    out = {}
    for name, (sequence, archive, tag) in CASES.items():
        gps = Path("data/raw/mscrad4r") / sequence / "4_NAVIGATION/RTK_GPS.txt"
        gt, fix = load_export(gps, 6)
        score_file = results / (
            "20261118-msc-loop-b0-validation-01/comparison/report.json"
            if tag == "b0"
            else f"20261117-msc-offline-{tag}-01/report.json"
        )
        yaw = json.loads(score_file.read_text())[
            "scoring_yaw_rad" if tag == "b0" else "fixed_scoring_yaw_rad"
        ]
        path = results / archive
        with np.load(path) as z:
            t = z["time"]
            use = (t >= gt[0] + 0.5) & (t <= gt[-1] - 0.5)
            p = z["position"][use]
        p = Rotation.from_rotvec([0, 0, yaw]).apply(p - p[0])[:, :2]
        t = t[use]
        ref = geodetic_enu(fix)[:, :2]
        ref -= interpolate(gt, ref, t[:1])[0]
        out[name] = partition(t - t[0], p, gt - t[0], ref) | {
            "source_sha256": {str(p): sha256(p) for p in [gps, score_file, path]}
        }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    (args.output / Path(__file__).name).write_text(Path(__file__).read_text())


if __name__ == "__main__":
    main()
