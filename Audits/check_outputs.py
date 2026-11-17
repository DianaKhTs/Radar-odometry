"""Audit a named four-stage export without changing its processing parameters."""
import argparse
from itertools import zip_longest
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def check(label):
    stages = [ROOT / x / "outputs" / label for x in ("ProcessRawData", "RangeFFT", "RangeDoppler", "RangeAngle")]
    metadata = [json.loads((p / "metadata.json").read_text()) for p in stages]
    files = [sorted(p.glob("frame_*.npz")) for p in stages]
    counts = [len(f) for f in files]
    if len(set(counts)) != 1 or any(n != m["frames"] for n, m in zip(counts, metadata)):
        raise ValueError("Stage frame counts disagree")
    sample_ids = {0, counts[0] // 2, counts[0] - 1}
    stamps, coherence, edge = [], [], []
    points, near_zero, near_range = 0, 0, 0
    for i, paths in enumerate(zip_longest(*files)):
        if len({p.name for p in paths}) != 1:
            raise ValueError("Stage frame IDs disagree")
        with np.load(paths[0]) as a, np.load(paths[1]) as r, np.load(paths[2]) as d, np.load(paths[3]) as p:
            timestamps = [int(x["timestamp_ns"]) for x in (a, r, d, p)]
            if len(set(timestamps)) != 1:
                raise ValueError("Timestamps changed between stages")
            stamps.append(timestamps[0])
            rb, db = np.nonzero(d["detection_mask"])
            np.testing.assert_array_equal(p["range_bin"], rb)
            np.testing.assert_array_equal(p["doppler_bin"], db)
            np.testing.assert_allclose(np.hypot(p["x_m"], p["y_m"]), p["range_m"])
            if not np.isfinite(p["azimuth_deg"]).all() or not np.isfinite(p["radial_velocity_m_s"]).all():
                raise ValueError("Nonfinite point coordinates/velocity")
            coherence.extend(p["coherence"].tolist())
            edge.extend(p["angle_at_search_edge"].tolist())
            points += len(rb)
            near_zero += int(np.count_nonzero(np.abs(p["radial_velocity_m_s"]) < .25))
            near_range += int(np.count_nonzero(p["range_m"] < 2))
            if i in sample_ids:
                # Defaults used in this audit: rectangular windows, no mean removal.
                if metadata[1]["window"] != "none" or metadata[1]["remove_sample_mean"] or metadata[2]["doppler_window"] != "none" or metadata[2]["remove_slow_time_mean"]:
                    raise ValueError("Numerical audit here expects the rectangular baseline")
                expected_range = np.fft.fft(a["adc"], n=metadata[1]["n_fft"], axis=-1)
                np.testing.assert_allclose(r["range_fft"], expected_range, rtol=2e-6, atol=.003)
                expected_doppler = np.fft.fftshift(np.fft.fft(r["range_fft"], n=metadata[2]["shape"][1], axis=0), axes=0).transpose(3,0,1,2)
                np.testing.assert_allclose(d["range_doppler"], expected_doppler, rtol=2e-6, atol=.03)
                np.testing.assert_allclose(d["power"], np.sum(abs(d["range_doppler"].astype(complex))**2, axis=(2,3)))
                if not (d["power"][rb,db] > d["threshold"][rb,db]).all():
                    raise ValueError("Saved detections do not exceed their CFAR thresholds")
    times = np.asarray(stamps, dtype=np.int64)
    if not np.all(np.diff(times) > 0):
        raise ValueError("Timestamps are not strictly increasing")
    with np.load(stages[2] / "axes.npz") as axes:
        power = axes["mean_range_doppler_power"]
        zero = metadata[2]["zero_doppler_index"]
        in_range = (axes["range_m"] >= 2) & (axes["range_m"] <= 30)
        zero_fraction = float(power[in_range, zero].sum() / power[in_range].sum())
        close = axes["range_m"] < 2
        close_zero_fraction = float(power[close, zero].sum() / power[close].sum())
    return {"dataset": label, "frames_per_stage": counts[0], "all_frame_timestamps_match": True,
            "frame_ids": [files[0][0].stem, files[0][-1].stem],
            "first_timestamp_ns": int(times[0]), "last_timestamp_ns": int(times[-1]),
            "span_s": float((times[-1]-times[0])/1e9),
            "interval_ns_min_median_max": [int(np.diff(times).min()), float(np.median(np.diff(times))), int(np.diff(times).max())],
            "adc_clipped_values": metadata[0]["clipped_int16"], "points": points,
            "range_and_doppler_numerically_checked_frame_ids": [files[0][i].stem for i in sorted(sample_ids)],
            "all_point_cells_and_planar_ranges_checked": True,
            "point_coherence_percentiles_5_50_95": np.percentile(coherence, [5,50,95]).tolist() if points else [],
            "angle_search_edge_point_fraction": float(np.mean(edge)) if points else None,
            "detected_point_fraction_abs_velocity_below_0_25_m_s": near_zero/points if points else None,
            "detected_points_range_below_2m": near_range,
            "mean_power_fraction_at_exact_zero_doppler_range_2_to_30m": zero_fraction,
            "mean_power_fraction_at_exact_zero_doppler_range_below_2m": close_zero_fraction,
            "physical_angle_calibration_verified": False, "physical_velocity_sign_verified": False,
            "alias_order_verified": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = check(args.label)
    with args.output.open("x") as stream:
        stream.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
