# Automotive radar–inertial trajectory reconstruction

The [article](msc_rolling_window.pdf) has five main pages and three supplementary
pages. It covers the MSC-RAD4R pipeline from clocks and calibration through
initialization, scan recovery, Doppler mode selection, smoothing and integration.
The [LaTeX source](msc_rolling_window.tex) contains the vector schematics.
[make_figures.py](make_figures.py) generates the four data plots from saved results.

The included Loop A0 left-camera frame is an unchanged copy of the
[official image](https://drive.google.com/file/d/1u4FaKxN2HzuYpOXvh2t5cik2kYUxPibs/view)
from KAIST MSC Lab. Camera frame 005406 minimizes the absolute timestamp difference
from radar scan 004054 in the published left-camera index. The difference is
10.131358 ms in the exported clocks. [Camera provenance](camera_provenance.json)
records the exact integer timestamps, public file links and SHA-256 digests.
Projection uses the supplied Loop radar-to-left-camera transform, a positive
camera-depth test and bounds for the 720 × 540 image. Both supplied radial and
pinhole projections return the same in-frame support counts. This is a visibility
diagnostic under the supplied geometry. Object identity remains unresolved.

Run from `communication/` to regenerate the figures and compile the article.

```bash
MPLCONFIGDIR=/tmp/mpl-msc-article OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  ../.venv/bin/python -B reports/msc-rolling-window-article/make_figures.py
cd reports/msc-rolling-window-article
latexmk -pdf -interaction=nonstopmode -halt-on-error msc_rolling_window.tex
```

The script verifies tile scores and camera projection counts for Loop A0 scan
4054, matching batch and rolling RTK timestamps, and horizontal endpoint and RMS
values for all six saved trajectories. It uses recorded model outputs and the
single matching camera export. All eight PDF pages were rendered and inspected
after layout revisions. The final build log contains no LaTeX warnings or box
overflows.

Research archives in the parent repository's `results/` directory:

| Evidence | Run |
|---|---|
| Current endpoint-priority batch | `20261118-msc-endpoint-model-01` |
| Selected rolling replay | `20261118-msc-fixed-lag-selected-01` |
| Compact window and frozen-mode diagnostic | `20261118-msc-lag-loop-02`, `20261118-msc-lag-isolation-01` |
| Matched earlier gyro and smoother results | `20261117-msc-stop-loop-03`, `20261117-msc-horizontal-followup-03` |
| Main component ablation and turn-aiding comparisons | `20261118-msc-components-02`, `20261118-msc-turn-aiding-02` |
| Calibration audit | `20261117-msc-calibration-review-01` |
