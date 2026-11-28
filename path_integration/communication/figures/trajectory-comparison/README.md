# Integrated trajectory versus RTK position reference

Standalone scientific figures for the current MSC-RAD4R study, created
17 November 2026. The estimator is the original frozen five-second Cauchy
radar–gyro control (`control_5s_1s`), not the unpromoted twenty-second initializer.

## Figures

Each figure is provided as PNG (220 dpi), PDF and SVG:

- `urban_a0_xy`: horizontal integrated path overlaid on the reference.
- `loop_a0_xy`: horizontal integrated path overlaid on the reference, conditional
  admitted prefix only.
- `urban_a0_comparison`: horizontal path, relative height, horizontal/height errors.
- `loop_a0_comparison`: the same three views for the admitted Loop prefix.

Use the XY figures as standalone slide graphics. Use the three-panel comparisons
to show the height and drift limitations that horizontal overlap can conceal.
All plots retain equal metre scaling in XY and show the complete selected interval.

## Protocol and coverage

Reuses the **existing disclosed matched comparison starting at approximately
20 seconds** after recording start. This allows direct comparison with the final
study's horizontal review. The plotted estimator still bootstraps after five
seconds; it propagates normally until the matched plotting interval begins.
It was not rerun or reinitialized at 20 seconds.

Evaluation-only alignment uses the existing initial moving-segment yaw and
translation, without a scale fit or fitted roll/pitch. We subtract the same
reference start position from both curves to express coordinates relative to
the matched start. No additional full-path alignment, height flattening, independent
centering, reference cleaning or local realignment is applied.

| Recording | Plotted duration | Reference distance | Horizontal RMS | Height RMS |
| --- | ---: | ---: | ---: | ---: |
| Urban A0 | 80.188 s | 685.093 m | 3.239 m | 7.716 m |
| Loop A0 admitted prefix | 188.529 s | 1271.000 m | 20.239 m | 37.574 m |

Urban is development evidence. Loop's full frozen protocol failed scan admission
at scan 3131, approximately 208.7 seconds from radar start. Only its preceding
admitted prefix is plotted. The original common-40-second gauge occurs during a
stop and is unsuitable for initial-yaw accuracy interpretation; these figures
reuse the already disclosed moving-start comparison rather than that gauge.
They do not establish full-recording Loop trajectory availability or a passed test.

The reference is the supplied RTK antenna position export converted to local ENU,
not independent full-pose truth. Unknown antenna–IMU lever arm, altitude datum,
fix status/covariance and reference accuracy remain limitations. No estimator
uses reference data during inference.

## Reproduction and sources

From this folder:

```bash
PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/trajectory-comparison-mpl \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  ../../../.venv/bin/python -B make_figures.py
```

Reads existing trajectories, calibration metadata and raw RTK exports. Imports
`evaluate_positions` and the geodetic adapter from the research package; it does
not implement another estimator or evaluation pipeline. Metrics must match the
saved `horizontal_review.json` before figures are written.

Sources under the parent repository:

- `results/20261117-msc-initialization-02/`
- `results/20261117-msc-loop-supported-prefix-01/`
- `data/raw/mscrad4r/{URBAN_A0,LOOP_A0}/4_NAVIGATION/RTK_GPS.txt`

`summary.json` records exact intervals and recomputed metrics.
`evidence_manifest.json` retains input and plotting-source SHA-256 hashes.
All four PNGs were visually inspected; the generator passes Ruff lint/format.
No estimator experiments, raw data or research configurations were modified.
