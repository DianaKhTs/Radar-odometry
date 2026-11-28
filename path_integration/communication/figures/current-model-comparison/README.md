# Current offline models: trajectory reconstruction

Prepared 17 November 2026 from the completed competing-Doppler-hypothesis study.
These figures supersede the earlier cascade-only figures as a view of the
preferred **offline horizontal** development candidate. Earlier figures remain
valid records of that simpler method.

- [Trajectory overlays: Loop and Urban](trajectory_overlays.png)
  ([PDF](trajectory_overlays.pdf), [SVG](trajectory_overlays.svg)).
- [Horizontal error, height and 1 s displacement error](trajectory_diagnostics.png)
  ([PDF](trajectory_diagnostics.pdf), [SVG](trajectory_diagnostics.svg)).

## Models and interpretation

All four models use the existing five-second moving gravity initialization,
raw-gyro orientation, supplied extrinsics and lever-arm treatment. They reconstruct
position from smoothed velocity offline; they are not causal real-time estimators.

1. **Quality-adaptive control:** the previous reliability-weighted velocity
   smoother applied to accepted Cauchy/L1 cascade observations.
2. **Minimum Cauchy cost:** alternative full-cloud Cauchy fits in data-selected
   weak regions, selecting the lowest Cauchy cost, then the same smoother.
3. **Spatial support, preferred:** select the hypothesis with greatest mean
   support over occupied azimuth/range tiles, then the same smoother with the
   original confidence weights unchanged. All 221 selected alternatives in Loop
   come from the previous smoothed-velocity seed.
4. **Temporal + spatial:** the evaluated finite-state temporal selector.
   Its choices and positions exactly equal spatial support on these recordings;
   it shares the teal curve rather than being visually offset or hidden behind
   an independently labelled curve.

The Urban reliability mask triggers no alternative search. All four Urban model
paths coincide exactly. The RTK path remains a separate dashed curve. There is
no accelerometer coasting, ESKF, height clamp, new calibration or loop closure.

| Loop method | Horizontal RMS [m] | 1 s XY increment RMS [m] | XY endpoint [m] | Height RMS [m] |
|---|---:|---:|---:|---:|
| Quality-adaptive control | 32.511 | 0.741 | 38.736 | 69.236 |
| Minimum Cauchy cost | 26.627 | 0.636 | 25.764 | 71.683 |
| Spatial support | 26.169 | 0.636 | 24.926 | 72.016 |
| Temporal + spatial | 26.169 | 0.636 | 24.926 | 72.016 |

Urban, all methods: 3.435 m horizontal RMS, 0.281 m 1 s XY increment RMS,
6.598 m XY endpoint, 8.317 m height RMS.

Loop horizontal accuracy improves, while height accuracy worsens. Both recordings
have been consumed for development. These plots do not establish generalization,
accurate final 3D odometry, or a static-object semantic classification.

## Evaluation conventions

Reference: supplied MSC-RAD4R `RTK_GPS.txt` latitude/longitude/altitude converted
to ENU by the research evaluator. Each sequence retains its existing frozen
initial two-second moving yaw scoring gauge and translation, with no scale fit,
no fitted roll/pitch, and no new per-model heading optimization. Reference inputs
are used only for scoring. Axes subtract the same RTK start position from all
curves. Horizontal axes have equal metre scales within each trajectory panel;
the two sequences use different map scales.

All models are scored at identical times within each recording: Loop 339.600 s,
2.526 km, 67,929 samples; Urban 95.182 s, 0.814 km, 19,039 samples. Existing
reference boundary guards are retained. Each 1 s increment error is the norm of
the difference between estimated and reference horizontal displacement over one
second, sampled at one-second start spacing, matching `horizontal_metrics`.
Height remains in the reconstruction and is shown explicitly.

RTK antenna offset, altitude datum and independent reference quality remain
unverified. The original cascade's 0.6 s hold policy is distinct from this offline
pipeline's existing 0.8 s maximum accepted-knot bracket; no availability extension
was introduced for plotting. This figure set intentionally compares the four
matched hypothesis-study outputs, rather than mixing policies in one score table.

## Evidence and reproduction

Inputs remain in the parent repository, without copies:

- `results/20261117-msc-hypothesis-{loop,urban}-01/`: saved `control`,
  `minimum_cost`, `spatial_support`, `temporal_spatial` trajectories and reports.
- `results/20261117-msc-bridge-{loop,urban}-01/report.json`: calibration.
- `results/20261117-msc-offline-{loop,urban}-01/report.json`: frozen scoring yaw.
- `results/20261117-msc-recovery-{loop,urban}-01/cascade.npz`: unchanged attitude.
- `data/raw/mscrad4r/{LOOP,URBAN}_A0/4_NAVIGATION/RTK_GPS.txt`: reference.
- Scientific interpretation: `results/20261117-msc-hypothesis-loop-01/findings.md`;
  implementation: `src/dsp_project/doppler_hypotheses.py`,
  `scripts/evaluate_msc_doppler_hypotheses.py`.

From `communication/`:

```bash
MPLCONFIGDIR=/tmp/mpl-model-comparison PYTHONDONTWRITEBYTECODE=1 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  ../.venv/bin/python -B figures/current-model-comparison/make_figures.py
```

The script reads existing trajectories and uses the existing evaluator; it runs
no estimators. It recomputes eight evaluations and verifies the displayed metrics,
height RMS, one-second error definition, identical intervals and coincident-model
claims. `summary.json` preserves full precision; `evidence_manifest.json` hashes
consumed inputs, plotting/evaluation sources and protocols (the research tree has
no committed revision). Numeric assertions and Ruff checks passed. Both final
PDFs were rendered and visually inspected after correcting header/legend overlap.
No research implementation, configuration, dataset or result was modified.
