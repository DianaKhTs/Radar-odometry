# Radar–inertial trajectory reconstruction

[Presentation PDF](msc_best_model.pdf) · [Editable Beamer source](msc_best_model.tex)

The deck has 21 main slides and four technical supplements, with a short
speaker note on each slide. It covers the complete MSC-RAD4R pipeline from
measurement geometry and calibration through Doppler recovery, mode selection,
smoothing and integration. The evidence compares the preferred rolling replay
with its endpoint-priority batch control on Urban A0, Loop A0 and Loop B0.

The deck reuses verified data graphics and the camera image from the
[companion article](../../reports/msc-rolling-window-article/README.md). The
cover photograph is the KAIST MSC Lab acquisition-platform image identified
in the [dataset deck's credits](../msc-dataset/README.md#official-sources-and-image-credits).
The only new data figure is the signed height error comparison, computed from
the saved trajectories with the existing evaluator. Its generator verifies the
matched time arrays and checks the horizontal endpoint and RMS values against
the archived reports. The article records exact timestamp matching and camera
field-of-view evidence for the example scan.

## Build

From `communication/`, the existing Python environment and TeX Live suffice.

```bash
MPLCONFIGDIR=/tmp/mpl-msc-beamer OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  ../.venv/bin/python -B presentations/msc-best-model/make_height_figure.py
cd presentations/msc-best-model
latexmk -pdf -interaction=nonstopmode -halt-on-error msc_best_model.tex
```

To build slides with notes on a second screen, run from this deck directory:

```bash
pdflatex -interaction=nonstopmode -halt-on-error -jobname=msc_best_model_notes \
  '\def\presenternotes{1}\input{msc_best_model.tex}'
```

## Evidence

The main trajectory sources under the research root's `results/` directory
are `20261118-msc-endpoint-model-01` and
`20261118-msc-fixed-lag-selected-01` (policy `seed8-lag3-final1`). The compact
diagnostic uses `20261118-msc-lag-loop-02` and `20261118-msc-lag-isolation-01`.
The supplementary comparisons draw on `20261117-msc-stop-loop-03`,
`20261117-msc-horizontal-followup-03`, `20261118-msc-components-02`, and
`20261118-msc-turn-aiding-02`. The lower-memory passing configuration comes
from `20261118-msc-lag-bound-5-01`.

All 25 slides were rendered and inspected across layout passes. The final
horizontal score table was checked against the saved reports, and the
25-page presenter-notes format was compiled as a separate check.
