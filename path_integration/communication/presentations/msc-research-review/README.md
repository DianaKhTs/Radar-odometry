# Radar–inertial odometry on three road drives

[Presentation PDF](msc_research_review.pdf) · [Beamer source with speaker notes](msc_research_review.tex)

Technical team presentation dated 26 November 2026. It follows Urban A0,
Loop A0 and Loop B0 from raw coverage and scan failures through the Doppler
cascade, competing-mode selection, gyro calibration, startup gravity and
bounded-memory integration. The closing comparison uses the 24 November
benchmark, now including the direct-integration ablation on the same three
intervals, and two Hann-restored RaDICaL pilots.

## Reading the results

- **Loss functions.** Cauchy is the per-scan Doppler loss. Huber is used in
  the robust temporal seed smoother. The selected final velocity smoother
  uses a quadratic objective with a 0.3 s time constant.
- **Operating variants.** The small-input rolling variant starts with nominal
  radar level and uses the tested radar–gyro stop gate. Its comparison fixes the
  original starting times, supplied extrinsics and bias schedule. The archived
  5% per-drive screen favors retaining startup gravity across these drives.
  The nominal-level replay wins some horizontal metrics and worsens
  both Loop height scores. Standalone accelerometer-free startup remains untested.
- **Native and common scores.** The ablation slides retain the native model
  intervals and archived scoring yaw. The final maps, errors and competitor
  comparison use the common native RTK clock across all eight methods, fitting
  yaw on the first two seconds and translating at the first fix. The
  supplementary SE(2) table fits one planar rotation and translation over the
  full common interval. Neither alignment rescales a trajectory. RTK positions
  refer to the GNSS antenna, while estimates use their exported origins.
- **Direct integration.** The archived component-audit trajectory keeps batch
  reseeding, spatial selection, startup gravity and gyro correction. It
  integrates selected velocities without the final smoother. Loop A0 uses
  the archived bias-only path with the stop tilt reset disabled. The deck
  scores it on the existing eight-method common intervals.
- **Length and motion regimes.** Length sums consecutive horizontal segments
  on the common RTK clock for the reference and all nine estimates. Relative
  endpoint and path RMS divide each metric by RTK length. The straight and
  bend analysis uses nonoverlapping one-second displacement errors and the
  repository's RTK course and speed thresholds. Endpoint contributions sum
  signed displacement errors by regime before taking their magnitudes.
- **Competitor scope.** These are pinned local replays with documented adapters
  and initializations. Go-RIO ran with loop closure disabled. The 4DRadarSLAM row
  scores the APD-GICP front end. EKF-RIO diverged with the tested moving-start
  setup and sustained radar innovation rejection. EFEAR-4D's local Urban result
  differs from its published number. Go-RIO interpolation can span stopped
  keyframe gaps. Competitor and local startup/initial calibration differ.
- **RaDICaL.** The two July pilots use 300 frames each. The new figures reuse the
  earlier trajectory loader and its integration checks. Moving distance
  agreement and stop displacement are diagnostics without an independent pose
  reference. The transferred model uses a later stop retrospectively.

## Rebuild

Run from this directory using the existing project environment:

~~~bash
MPLCONFIGDIR=/tmp/msc-review-mpl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  ../../../.venv/bin/python -B make_figures.py
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build msc_research_review.tex
cp build/msc_research_review.pdf msc_research_review.pdf
~~~

For a PDF with speaker notes beside the slides, additionally run:

~~~bash
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build \
  -jobname=msc_research_review_notes '\def\presenternotes{1}\input{msc_research_review.tex}'
~~~

The supplied scientific graphics and sibling image assets are sufficient to
rebuild the deck without running the research pipeline. The figure builder uses
the parent research exports to regenerate the graphics, score tables and
[evidence receipt](evidence_checks.json). It checks raw scan counts and clock
gaps, reproduces both alignment scores for 24 method/drive combinations,
checks the listed benchmark input hashes, and verifies the scan 4054 scores.
The receipt also stores the direct-integration scores, sampled path lengths,
and straight/bend breakdowns.
The final slide PDF and the optional second-screen notes build were compiled.
All slide pages were rendered and inspected.

## Research records and image credits

| Material | Local evidence |
|---|---|
| Raw input audit | [Urban A0](../../../results/20261116-msc-urban-a0-audit-03/report.json), [Loop A0](../../../results/20261117-msc-loop-audit-01/report.json), [Loop B0](../../../results/20261118-msc-loop-b0-validation-01/findings.md) |
| First-fit recovery and timing | [Loop A0 recovery](../../../results/20261117-msc-recovery-loop-01/findings.md), [HiGHS backend ablation](../../../results/20261119-msc-recovery-solver-01/findings.md) |
| Spatial selection and gyro/batch ablations | [Competing modes](../../../results/20261117-msc-hypothesis-loop-01/findings.md), [component audit](../../../results/20261118-msc-components-02/report.json), [endpoint recipe](../../../results/20261118-msc-endpoint-model-01/findings.md), [smoothing follow-up](../../../results/20261117-msc-horizontal-followup-03/findings.md), [nominal field-of-view refit](../../../results/20261119-msc-fov-01/findings.md) |
| Rolling and accelerometer dependencies | [Fixed-lag replay](../../../results/20261118-msc-fixed-lag-selected-01/findings.md), [accelerometer and seed ablations](../../../results/20261119-msc-accelerometer-01/findings.md) |
| Competitors | [Matched scores](../../../results/msc-competitor-replays/findings.md), [revisions and porting](../../../results/msc-competitor-replays/configuration.json) |
| RaDICaL | [Hann restoration](../../../results/20261119-radical-hann-pilots-02/findings.md), [MSC transfer](../../../results/20261119-radical-endpoint-02/findings.md), [companion figures](../../figures/radical-hann-comparison/README.md) |

The acquisition photograph and rig drawing come from the [official MSC-RAD4R
platform page](https://mscrad4r.github.io/platform/) and are reused from the
[dataset presentation](../msc-dataset/README.md#official-sources-and-image-credits).
The Loop A0 camera image is reused with its
[timestamp and source receipt](../../reports/msc-rolling-window-article/camera_provenance.json).
Primary references are [MSC-RAD4R](https://doi.org/10.1109/LRA.2023.3307005)
and [RaDICaL](https://databank.illinois.edu/datasets/IDB-3289560).

The benchmark links to the public implementations of [Go-RIO](https://github.com/wooseongY/Go-RIO),
[EFEAR-4D](https://github.com/CLASS-Lab/EFEAR-4D),
[DeRO](https://github.com/hoangvietdo/dero),
[4DRadarSLAM](https://github.com/zhuge2333/4DRadarSLAM) and
[EKF-RIO](https://github.com/christopherdoer/rio). The local configuration
receipt records the exact revisions used.
