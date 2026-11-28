# MSC-RAD4R trajectories after gyro calibration

[Side-by-side comparison](loop_urban_before_after.png) ([SVG](loop_urban_before_after.svg))
places Loop on the left and Urban on the right. Loop shows RTK and three
reconstructions: the zero-offset control, the stop-calibrated model with
adaptive smoothing and the preferred model with fixed 0.3 s smoothing. Urban
shows RTK, the zero-offset control and the full gyro offset applied at startup.

The new Loop curve comes from `results/20261117-msc-horizontal-followup-03/`
(`loop_fixed_moderate.npz` and `report.json`). Compared with adaptive smoothing
after the same stop correction, fixed smoothing reduces horizontal RMS from
17.171 to 9.679 m and horizontal endpoint error from 20.927 to 10.558 m.
Height RMS increases from 45.258 to 46.241 m. This is a development result.

Each figure shows the horizontal path, height and horizontal position error on
the same scored timestamps for every curve in that recording. The zero-offset
control uses spatial-support Doppler selection and quality-adaptive smoothing.

| Recording | Compared reconstructions | PNG | Vector |
|---|---|---|---|
| Loop A0 | Control, first-stop full gyro offset, and first-stop full gyro offset with tilt | [Figure](loop_a0_trajectories.png) | [SVG](loop_a0_trajectories.svg) |
| Urban A0 | Control, transferred transverse offset, and transferred full gyro offset | [Figure](urban_a0_trajectories.png) | [SVG](urban_a0_trajectories.svg) |

On Loop, adding tilt to the full stop-based gyro correction yields the lowest
horizontal RMS among the saved stop variants. Compared with the control,
horizontal RMS drops from 26.169 to 17.171 m and height RMS from 72.016 to
45.258 m. Height still ends about 110 m above the RTK reference. The correction
activates near 40 s. Whole-segment smoothing can revise earlier positions.

On Urban, the full offset estimated on Loop is applied from startup. Horizontal
RMS drops from 3.435 to 2.595 m, the horizontal endpoint error drops from 6.598
to 4.255 m, and height RMS drops from 8.317 to 6.592 m. The magnitude of the
vertical endpoint error grows from 2.021 to 3.556 m. This is a replay on one
development recording. Cross-session bias stability remains unverified.

The maps use equal metre scales within each panel. Both recordings retain their
existing fixed scoring yaw, initial translation and reference boundary guards.
RTK is a position reference with an unknown antenna offset. Loop and Urban use
different calibration procedures, so their scores describe separate comparisons.

Numerical sources are the saved paths and reports in
`results/20261117-msc-stop-loop-03/` and
`results/20261117-msc-bias-transfer-urban-01/`, with the Loop scoring yaw from
`20261117-msc-offline-loop-01` and the Urban extrinsics from
`20261117-msc-stop-urban-03`. Paths are relative to the research repository root.
The wider Loop ablation is documented in the stop-run findings.

Run from `communication/` using the existing environment:

```bash
MPLCONFIGDIR=/tmp/mpl-gyro-figures OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  ../.venv/bin/python -B figures/msc-gyro-calibration/make_figures.py
```

The script scores seven saved trajectories, checks matching RTK and time arrays
and verifies RMS and endpoint values against the experiment reports. Both
rendered PNGs were visually inspected. Only saved estimates are plotted.
