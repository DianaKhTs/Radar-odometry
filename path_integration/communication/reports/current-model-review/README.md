# Current model review

Six-page review of the authoritative MSC five-second Cauchy radar–gyro control,
checked against current code, frozen settings and study-closure findings on
17 November 2026.

- `current_model_review.pdf`: complete review for reading/sharing.
- `main.tex`: editable source, organized one major topic per page.
- `cauchy_explanation.pdf`: analytic loss/weight curves, not measured noise data.
- `prepare.py`: regenerate curves and check configuration/table values.
- `evidence_manifest.json`: hashes of source code, settings, result JSON and review source.

The review explains Cauchy/IRLS, soft scale, five-second moving gravity bootstrap,
clock origins, zero assumed biases, lever-arm/SO(3) integration, failure policies,
conditional uncertainty, batch-runner behavior, 20-second negative transfer,
metric alignment and limits. It distinguishes the current MSC baseline from
historical SNAIL stationary initialization and later tilt-aiding experiments.

Three review passes completed:

1. Technical: traced scan fitting, moving initialization, nominal baseline branch,
   covariance assumptions and evaluation against code and frozen configuration.
2. Completeness: separated the five-second startup from recurring two-second
   aiding/evaluation windows, documented clock-origin offsets, acceptance gates,
   zero-bias assumptions and explicit Loop admission failure.
3. Readability/layout: retained plain-language overview and FAQ, defined key terms,
   checked all six rendered pages, removed overflow and an orphaned seventh page.
   Final minor terminology edits were checked on the affected pages.

Exact table values were checked against both saved horizontal-review JSON files.
Raw timestamps and saved outputs establish startup delay relative to radar/IMU.
No estimator sweep, research code modification or full test-suite execution.
The existing diary's 104-test closure result is attributed as historical evidence.
The plotting/check script passes Ruff lint and format checks.

Rebuild from this directory:

```bash
PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/model-review-mpl \
  ../../../.venv/bin/python -B prepare.py
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex
cp build/main.pdf current_model_review.pdf
pdftoppm -r 150 -png build/main.pdf build/page
```

For trajectory pictures, see `../../figures/trajectory-comparison/`; the review
uses the same disclosed matched-start numerical comparison. Results remain
conditional and do not establish dependable full-Loop or final 3D navigation.

Communication milestone: completed a comprehensive, iteratively checked model
explanation, particularly correcting the potential misconception that five seconds
means stopped bias calibration. Parent diary/specification remain read-only.
