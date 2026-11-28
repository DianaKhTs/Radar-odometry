# Restored RaDICaL exports: zero-Doppler-removal trajectories

Prepared 17 November 2026 from the saved July planar feasibility experiment.

- [Matched Bartlett/Capon trajectories and separation](matched_nonzero_trajectories.png)
  ([PDF](matched_nonzero_trajectories.pdf), [SVG](matched_nonzero_trajectories.svg)).
- [Longest individual trajectories and full-recording support](nonzero_segment_coverage.png)
  ([PDF](nonzero_segment_coverage.pdf), [SVG](nonzero_segment_coverage.svg)).

These are the existing **Cauchy, nonzero-Doppler diagnostic** integrations from the
restored team point-cloud exports, not the MSC-RAD4R models. The saved path arrays
contain Cauchy reconstructions; OLS/RANSAC velocity experiments were also conducted
but are not presented as additional saved trajectories here.

## What the figures show

Recording: RaDICaL `2020-07-24-16-13-46`. Every fifth radar frame was evaluated
(2,006 frames over 330.84 s, approximately 6 Hz). Both exports derive from the same
range-Doppler detections and timestamps, with Bartlett/Capon angle estimates.
The nonzero diagnostic retains range >=1 m, excludes angle-search-edge detections,
and removes detections with exactly zero exported Doppler. It is not raw-ADC
DC/clutter suppression, Doppler unwrapping or missing-velocity restoration.

| Quantity | Bartlett | Capon |
|---|---:|---:|
| Admitted frames | 1,031 / 2,006 | 997 / 2,006 |
| Admission | 51.4% | 49.7% |
| Independent local segments | 94 | 93 |
| Longest individual interval, seconds from recording start | 62.37-108.74 | 2.31-34.82 |
| Longest duration | 46.37 s | 32.51 s |

The individual longest paths cover **different time intervals**, so they are not
a matched accuracy comparison. Each segment starts at local position zero.
The support timeline shows all saved valid segments; it does not connect them
into a complete route or turn missing observations into stationary motion.

The longest segment jointly supported by both methods is **2.31-34.82 s**, with
198 matched frames over 32.506 s. Both paths are reintegrated on this identical
support using the existing research integrator, exactly reproducing the saved
matched-path diagnostic. Their between-method position RMS separation is
**1.046 m**, with **1.260 m** endpoint separation. This is internal agreement,
not trajectory error: there is no available trajectory ground truth, and the two
paths share the underlying radar detections and gyro.

## Integration and limitations

The existing planar model uses nominal optical vertical-y and yaw rate
`-gyro_y`, zero assumed gyro bias, initial yaw zero and no tilt evolution.
Velocities are rotated into the nominal local world plane and integrated by the
trapezoidal rule at radar knots. Coordinates are local model x/y in metres,
not independently calibrated geographic east/north. Paths describe the radar
origin; no radar-to-IMU lever-arm correction is assumed.

Invalid fits or radar gaps >0.25 s split the reconstruction and reset local
position to zero. Supported positions are never stitched across these gaps.
Mounting, Doppler/yaw sign, synchronization and bias remain unverified. Removing
all zero Doppler can discard legitimate stationary or transverse returns; it is
an exploratory diagnostic rather than a promoted preprocessing rule. Numerical
admission does not establish physical validity, and implausible speed outliers
remain in the research outputs without clipping here.

## Sources and reproduction

Source experiment (relative to repository root):
`results/20261117-radical-planar-02/`, specifically `report.json`,
`bartlett_paths.npz`, `capon_paths.npz`, `diagnostics/matched_paths.npz` and
`diagnostics/report.json`. Scientific interpretation is in that experiment's
`findings.md`. Integration implementation:
`src/dsp_project/planar_velocity.py`; matched-support protocol:
`scripts/diagnose_radical_planar.py`. No raw dataset is duplicated.

From `communication/`:

```bash
MPLCONFIGDIR=/tmp/mpl-restored PYTHONDONTWRITEBYTECODE=1 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  ../.venv/bin/python -B figures/restored-nonzero-trajectories/make_figures.py
```

Verification passed: both full saved segmented paths replay exactly, the longest
common path reproduces saved arrays exactly, and admission counts, interval and
RMS discrepancy match the research reports. Ruff lint/format passed. Both PDFs
were rendered and visually inspected. `summary.json` preserves numerical values;
`evidence_manifest.json` hashes consumed files and relevant sources. No fits were
rerun and no research implementation, dataset, configuration or result changed.
