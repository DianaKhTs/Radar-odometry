"""Audit azimuth/range coverage and common motion in restored RaDICaL exports."""

import argparse
import hashlib
import io
import json
import re
import time
from pathlib import Path
from zipfile import ZipFile

import matplotlib
import numpy as np

from dsp_project.audit import sha256
from dsp_project.planar_velocity import fit_planar_velocity

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

FIELDS = (
    "range_bin",
    "doppler_bin",
    "radial_velocity_m_s",
    "range_m",
    "azimuth_deg",
    "angle_at_search_edge",
)
COLUMNS = (
    "nonzero_count",
    "left_fraction",
    "right_fraction",
    "azimuth90_span_deg",
    "azimuth_condition",
    "radial_iqr_m_s",
    "radial_mad_m_s",
    "sign_agreement",
    "radial_within_consensus_of_median",
    "angle_edge_fraction",
    "fit_count",
    "fit_within_consensus",
    "fit_med_abs_residual_m_s",
    "fit_inlier_count",
    "fit_inlier_condition",
    "holdout_count",
    "holdout_within_consensus",
)


def frames(archive):
    return sorted(n for n in archive.namelist() if re.search(r"/frame_\d+\.npz$", n))


def nonzero(archive, name):
    with np.load(io.BytesIO(archive.read(name)), allow_pickle=False) as z:
        mask = z["radial_velocity_m_s"] != 0
        if not np.array_equal(mask, z["doppler_bin"] != 32):
            raise ValueError(f"Doppler bin and velocity disagree in {name}")
        data = {k: z[k][mask] for k in FIELDS}
        if not np.isfinite(np.column_stack([data[k] for k in FIELDS])).all():
            raise ValueError(f"Nonfinite cloud data in {name}")
        return int(z["timestamp_ns"]), data


def condition(theta):
    if len(theta) < 2:
        return np.nan
    return min(1e12, float(np.linalg.cond(np.column_stack([np.cos(theta), np.sin(theta)]))))


def measure(data, cfg, rng):
    az = data["azimuth_deg"]
    d = data["radial_velocity_m_s"]
    row = dict.fromkeys(COLUMNS, np.nan)
    row["nonzero_count"] = len(d)
    if not len(d):
        return row
    theta = np.deg2rad(az)
    half_width = cfg["consensus_threshold_m_s"]
    row.update(
        left_fraction=np.mean(az <= -10),
        right_fraction=np.mean(az >= 10),
        azimuth90_span_deg=np.diff(np.percentile(az, [5, 95]))[0],
        azimuth_condition=condition(theta),
        radial_iqr_m_s=np.diff(np.percentile(d, [25, 75]))[0],
        radial_mad_m_s=np.median(abs(d - np.median(d))),
        sign_agreement=max(np.mean(d > 0), np.mean(d < 0)),
        radial_within_consensus_of_median=np.mean(abs(d - np.median(d)) <= half_width),
        angle_edge_fraction=np.mean(data["angle_at_search_edge"]),
    )
    good = (data["range_m"] >= cfg["minimum_range_m"]) & ~data["angle_at_search_edge"]
    t, v = theta[good], d[good]
    row["fit_count"] = len(v)
    if len(v) >= cfg["minimum_points"]:

        def fit(a, b):
            return fit_planar_velocity(
                a, b, method="ransac", scale=half_width, trials=cfg["ransac_trials"], rng=rng
            )

        try:
            f = fit(t, v)
        except ValueError:
            return row
        inside = abs(f.residuals) <= half_width
        row.update(
            fit_within_consensus=np.mean(inside),
            fit_med_abs_residual_m_s=np.median(abs(f.residuals)),
            fit_inlier_count=inside.sum(),
            fit_inlier_condition=condition(t[inside]),
        )
        # Evaluation on held-out points limits the inflation from fitting two
        # parameters. It tests intra-frame agreement, not physical object labels.
        if len(v) >= 12:
            idx = rng.permutation(len(v))
            split = (2 * len(v)) // 3
            train, test = idx[:split], idx[split:]
            try:
                train_fit = fit(t[train], v[train])
            except ValueError:
                return row
            predicted = -np.column_stack([np.cos(t[test]), np.sin(t[test])]) @ train_fit.velocity
            row["holdout_count"] = len(test)
            row["holdout_within_consensus"] = np.mean(abs(v[test] - predicted) <= half_width)
    return row


def quantile(values):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return np.percentile(v, [5, 50, 95]).tolist() if len(v) else []


def summarize(rows, all_points, cfg):
    eligible = rows["nonzero_count"] >= cfg["minimum_points"]
    both = (rows["left_fraction"] >= 0.20) & (rows["right_fraction"] >= 0.20)
    good = rows["fit_count"] >= cfg["minimum_points"]
    fit = np.isfinite(rows["fit_within_consensus"])
    validated = np.isfinite(rows["holdout_within_consensus"])
    valid_consensus = (
        (rows["fit_inlier_count"] >= cfg["minimum_points"])
        & (rows["fit_inlier_condition"] <= cfg["maximum_condition"])
        & (rows["fit_within_consensus"] >= 0.70)
    )
    az, distance, velocity, edge = np.asarray(all_points).T
    fraction = rows["fit_within_consensus"][fit]
    hold = rows["holdout_within_consensus"][validated]
    train_n = rows["fit_count"][fit]
    hold_n = rows["holdout_count"][validated]
    return {
        "nonzero_total": len(velocity),
        "nonzero_frames": int(np.count_nonzero(rows["nonzero_count"])),
        "frames_at_least_8_nonzero": int(eligible.sum()),
        "both_sides_at_least_20_percent_of_points": int(np.count_nonzero(eligible & both)),
        "angular_span_at_least_45_deg_frames": int(
            np.count_nonzero(eligible & (rows["azimuth90_span_deg"] >= 45))
        ),
        "all_nonzero_in_abs_azimuth_le_15_deg_fraction": float(np.mean(abs(az) <= 15)),
        "at_angular_search_edge_fraction": float(np.mean(edge)),
        "range_m_p05_p50_p95": quantile(distance),
        "radial_velocity_m_s_p05_p50_p95": quantile(velocity),
        "negative_radial_fraction": float(np.mean(velocity < 0)),
        "metrics_p05_p50_p95_for_at_least_8": {
            key: quantile(rows[key][eligible]) for key in COLUMNS
        },
        "eligible_after_range_edge_filter": int(good.sum()),
        "fitted_frames": int(fit.sum()),
        "consensus_70pct_min_8_cond_le_20_frames": int(valid_consensus.sum()),
        "pooled_inlier_fraction": float(np.average(fraction, weights=train_n)),
        "holdout_frames": int(validated.sum()),
        "pooled_holdout_inlier_fraction": float(np.average(hold, weights=hold_n)),
        "holdout_median_frame_inlier_fraction": float(np.median(hold)),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--max-frames", type=int)
    args = ap.parse_args()
    started = time.perf_counter()
    config = Path("configs/radical_planar_feasibility.json")
    cfg = json.loads(config.read_text())
    paths = {
        k: next(Path(cfg["cloud_directory"]).glob(f"points_{k}-*.zip"))
        for k in ("bartlett", "capon")
    }
    args.output.mkdir(parents=True, exist_ok=False)
    rows = {k: [] for k in paths}
    points = {k: [] for k in paths}
    difference = []
    doppler_digest = hashlib.sha256()
    clock = []
    with ZipFile(paths["bartlett"]) as first, ZipFile(paths["capon"]) as second:
        for i, (a, b) in enumerate(zip(frames(first), frames(second), strict=True)):
            if args.max_frames is not None and i >= args.max_frames:
                break
            ts_a, x = nonzero(first, a)
            ts_b, y = nonzero(second, b)
            if ts_a != ts_b or a.split("/")[-1] != b.split("/")[-1]:
                raise ValueError("Cloud timestamps or indices differ")
            clock.append(ts_a)
            for key in FIELDS[:4]:
                np.testing.assert_array_equal(x[key], y[key])
                doppler_digest.update(x[key].tobytes())
            difference.extend(abs(x["azimuth_deg"] - y["azimuth_deg"]))
            for k, data in zip(paths, (x, y), strict=True):
                stats = measure(data, cfg, np.random.default_rng(cfg["seed"] + i))
                rows[k].append([stats[key] for key in COLUMNS])
                points[k].extend(
                    zip(
                        *(
                            data[key]
                            for key in (
                                "azimuth_deg",
                                "range_m",
                                "radial_velocity_m_s",
                                "angle_at_search_edge",
                            )
                        ),
                        strict=True,
                    )
                )
    if not np.all(np.diff(clock) > 0):
        raise ValueError("Nonmonotonic paired timestamps")
    report = {
        "frames_per_export": len(clock),
        "full_archive": args.max_frames is None,
        "threshold_m_s": cfg["consensus_threshold_m_s"],
        "matched_nonzero_range_doppler_sha256": doppler_digest.hexdigest(),
        "cross_export": {
            "angle_unequal_fraction": float(np.mean(np.asarray(difference) > 0)),
            "abs_azimuth_difference_deg_p05_p50_p95": quantile(difference),
        },
        "sources": {str(p): sha256(p) for p in [Path(__file__), config, *paths.values()]},
        "methods": {},
    }
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for (method, values), row_axes in zip(rows.items(), axes, strict=True):
        data = dict(zip(COLUMNS, np.asarray(values).T, strict=True))
        report["methods"][method] = summarize(data, points[method], cfg)
        np.savez_compressed(args.output / f"{method}_per_frame.npz", timestamp_ns=clock, **data)
        az, ranges, *_ = np.asarray(points[method]).T
        h = row_axes[0].hist2d(az, ranges, bins=[36, 45], norm="log")
        fig.colorbar(h[3], ax=row_axes[0], label="Point count")
        row_axes[0].set(
            title=f"{method.capitalize()} nonzero returns", xlabel="Azimuth (°)", ylabel="Range (m)"
        )
        for key, label in [
            ("fit_within_consensus", "Fitted"),
            ("holdout_within_consensus", "Held-out points"),
        ]:
            v = data[key][np.isfinite(data[key])]
            row_axes[1].hist(
                v, bins=np.linspace(0, 1, 21), density=True, histtype="step", label=label
            )
        row_axes[1].set(xlabel="Share within Doppler tolerance", ylabel="Density", xlim=(0, 1))
        row_axes[1].legend()
    fig.savefig(args.output / "distribution.png", dpi=145)
    plt.close(fig)
    report["runtime_s"] = time.perf_counter() - started
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (args.output / Path(__file__).name).write_text(Path(__file__).read_text())


if __name__ == "__main__":
    main()
