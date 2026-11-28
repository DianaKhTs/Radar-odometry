# Loop A0: implemented recovery cascade versus RTK

Prepared and checked on 17 November 2026 from saved development results.

- [Trajectory, height, errors and recovery timeline](loop_a0_cascade_comparison.png)
  ([vector PDF](loop_a0_cascade_comparison.pdf), [SVG](loop_a0_cascade_comparison.svg)).
- [Standalone horizontal trajectory](loop_a0_cascade_xy.png)
  ([vector PDF](loop_a0_cascade_xy.pdf), [SVG](loop_a0_cascade_xy.svg)).

The cascade provides full **offline timestamp support**, including short held
gaps. Large horizontal and height drift remain. This demonstrates numerical
failure recovery and recording coverage; it does not establish accurate or
real-time navigation. Loop has now been used for development.

## What is actually plotted

The saved extension-first lazy cascade preserves converged 200-iteration Cauchy
estimates. On numerical failure it tries extended Cauchy, then L1/LAD-initialized
Cauchy, then guarded direct L1, otherwise rejection. Recovered scans must pass
the implemented support, rank and conditioning guards. Direct L1 contributes no
accepted scan in this cascade replay.

| Scan outcome | Count |
|---|---:|
| Original converged Cauchy, unchanged | 5,101 |
| Extended Cauchy | 38 |
| L1-initialized Cauchy | 17 |
| Rejected | 24 |
| Total | 5,180 |

Rejected radar estimates are skipped. The existing integrator holds the last
accepted native radar-axis velocity for at most 0.6 s while integrating raw gyro
orientation; it stops permanently if this age limit is exceeded. No such stop
occurs here. Accelerometer measurements supply the existing **five-second moving
gravity initialization**. There is no accelerometer coasting, ongoing tilt aiding,
ESKF or height clamp in this plotted method. No new estimator was implemented or
run to produce these figures.

Recovery markers locate scan timestamps on the integrated trajectory. They are
not individual position measurements. The timeline omits unchanged Cauchy scans.
Numerically converged estimates can still be physically wrong; recovery is only
triggered by the implemented failure logic.

## Reference and evaluation

Raw MSC-RAD4R Loop A0 RTK latitude/longitude/altitude are converted to local ENU
using the existing research evaluator. The plotted estimate is its saved
`initial_aligned` result: the first two seconds of evaluated motion determine
yaw and translation, with no fitted scale or roll/pitch. Both curves are shifted
by the same reference start position for readable axes. This reference-assisted
alignment is evaluation only, not an estimator input. Height is retained.

| Quantity | Value |
|---|---:|
| Scored duration | 339.600 s |
| RTK distance over scored interval | 2.526 km |
| Horizontal position RMS error | 88.25 m |
| Height RMS error | 66.16 m |
| Horizontal endpoint error | 143.90 m |
| 3D endpoint error | 204.04 m |

The saved integrated replay lasts 340.165 s after startup. Reference evaluation
uses 67,929 samples over the shorter interval above, retaining the evaluator's
existing boundary guard. Timestamp support includes held gaps and is distinct
from accepting every radar scan. The RTK antenna offset, reference quality and
altitude datum are not independently established; these are comparisons with
the supplied RTK position reference, without independent attitude truth.

The original batch-abort Cauchy control has no full-route output. It is therefore
not drawn as a full-route baseline or assigned a comparable full-route score.
Its earlier prefix plots remain in `../trajectory-comparison/`.

## Sources and reproduction

Paths below are relative to the research repository root:

- `results/20261117-msc-recovery-lazy-01/`: `cascade.npz`,
  `cascade_native_evaluation.npz`, `scan_status.csv`, `scan_velocities.npz`,
  and `report.json`.
- `results/20261117-msc-recovery-loop-01/findings.md`: research interpretation.
- `configs/msc_velocity_recovery.json`: frozen recovery protocol.
- `src/dsp_project/velocity_recovery.py` and
  `scripts/evaluate_msc_velocity_recovery.py`: implemented recovery and replay.
- `data/raw/mscrad4r/LOOP_A0/4_NAVIGATION/RTK_GPS.txt`: reference positions.

From `communication/`, with the existing environment:

```bash
PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/mpl-cascade \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  ../.venv/bin/python -B figures/cascade-trajectory/make_figures.py
```

The script reads saved outputs and reuses the research evaluator. It checks
exact equality with the saved evaluation time, reference and aligned position
arrays; checks RMS/endpoint metrics, recovery counts and the 0.6 s age bound;
and records input/source SHA-256 hashes in `evidence_manifest.json`. Full-precision
metrics are in `summary.json`. These checks passed. Both PNGs and rendered PDFs
were visually inspected; script lint and formatting checks passed. No research
implementation, configuration, dataset or result was modified.
