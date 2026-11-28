# Scientific communication workspace

Established 2026-11-16. Research code, data, configurations and results in the
parent repository are read-only from this workspace.

- The [MSC-RAD4R research review](presentations/msc-research-review/msc_research_review.pdf) connects the three-drive dataset audit, component ablations, rolling variants, the eight-method MSC benchmark, and the RaDICaL pilots. [Source and reproducibility](presentations/msc-research-review/README.md).
- The [current MSC-RAD4R model presentation](presentations/msc-best-model/msc_best_model.pdf) walks through the complete reconstruction pipeline, results on three drives, and the rolling policy. [Beamer source, speaker notes and build instructions](presentations/msc-best-model/README.md).
- The [trajectory reconstruction article](reports/msc-rolling-window-article/msc_rolling_window.pdf) covers the full MSC-RAD4R pipeline and its matched three-drive comparison. The supplements cover the matched camera frame, window experiments and earlier models. [LaTeX source and figure regeneration](reports/msc-rolling-window-article/README.md).
- The [MSC-RAD4R rolling-window review](reports/msc-rolling-window-review.md) explains Doppler reseeding, quadratic history condensation, release timing and the three-recording replay evidence.
- [MSC-RAD4R gyro calibration trajectories](figures/msc-gyro-calibration/README.md) compare the latest Loop stop-based correction and Urban precalibrated gyro replay against RTK.
- [Reconstructed point-cloud problems and Codex handoff](reports/reconstructed-clouds-handoff.md): colleague-facing explanation, quantitative evidence, unresolved causes and a bounded development starting point for the restored RaDICaL exports.
- [RaDICaL Hann pilot trajectories and velocities](figures/radical-hann-comparison/README.md) compare all-return RANSAC with the transferred MSC endpoint model on the moving and stopped Bartlett/Capon pilots.
- [Restored RaDICaL nonzero-Doppler trajectories](figures/restored-nonzero-trajectories/README.md): saved Bartlett/Capon planar integrations, their common segment and full-recording support; segmented diagnostic paths without ground truth.
- [Current offline model figures](figures/current-model-comparison/README.md): matched spatial-support, minimum-cost and quality-adaptive reconstructions against RTK on Loop/Urban; includes horizontal error, height and local displacement diagnostics. Prepared 17 November after the competing-mode study.
- [New cascade trajectory plots](figures/cascade-trajectory/README.md): full Loop A0 replay versus RTK, with recovery events, height and error panels; implemented Cauchy/L1 cascade with bounded hold and five-second accelerometer initialization. Earlier model deliverables below predate this recovery follow-up.
- [Current model review](reports/current-model-review/current_model_review.pdf): six-page explanation of Cauchy, five-second moving initialization, code defaults, evidence and limitations.
- [Trajectory comparison figures](figures/trajectory-comparison/README.md): standalone Urban/Loop overlays against RTK, with height and error plots in PNG/PDF/SVG.
- [MSC-RAD4R dataset presentation](presentations/msc-dataset/msc_rad4r_dataset.pdf): latest 17 November scope and closed-study findings, 24 slides with official images and raw-data plots. Earlier SNAIL materials describe the preceding research stage.
- [Current approach brief](reports/current-approach/current_approach.pdf): two-page method and matched baseline comparison.
- [Context assessment](assessment.md): current evidence, presentation candidates,
  limitations, figure priorities and proposed narrative.
- [Reading notes](references/README.md) and [bibliography](references/sources.bib):
  primary sources, versions and their relevance.
- [Evidence checker](check_evidence.py): checks the assessment's main tables
  against saved numerical outputs using the existing research evaluation code.

The [team progress presentation](presentations/team-progress/radar_inertial_progress.pdf)
now contains 25 slides with LaTeX source, speaker notes and six vector figures.
It includes the subsequent compensated-tilt study. At initial review, no existing
slide decks, LaTeX sources, Word research reports or notebooks were found.
The historical Russian HTML report and its embedded figures remain in the parent
directory; their unrecovered research sources prevent treating them as current
experimental evidence.

## Recheck the assessment

From `communication/`, using the existing project environment:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  ../.venv/bin/python -B check_evidence.py
```

This reads saved CSV/JSON/NPZ files, recomputes velocity errors, trajectory metrics
and selected outage metrics, checks repeated-seed statistics, and verifies the
corresponding Markdown table rows. It runs no estimators and writes no results.
It does not independently reacquire data or certify the physical reference.

## Recommended authoring workflow

Use **LaTeX Beamer for slides, LaTeX article for reports, Matplotlib for figures,
and BibTeX/natbib for references**. Use the parent's pinned Python environment;
no new environment or dependencies are needed for this workflow. Existing tools:
TeX Live 2026/pdfTeX, latexmk 4.88, Beamer, booktabs, natbib/plainnat, BibTeX,
and Poppler (`pdfinfo`, `pdftoppm`, `pdftotext`). LuaLaTeX/XeLaTeX, biber and
LibreOffice are also installed. Pandoc and Tectonic were not found. Tool/package
availability was checked; a new document has not yet been compiled.

1. Obtain the deliverable's purpose, audience, duration/page limit and required
   format. Freeze the evidence set and label each result's protocol status.
2. Reuse the parent's plotting routines where suitable. If a communication figure
   needs a different composition, keep its small plotting script with the figure;
   read existing outputs and import existing evaluation functions. Preserve units,
   intervals, alignment and output origin. Do not rerun or alter estimators.
3. Create `presentations/<topic>/` or `reports/<topic>/` only for an actual
   deliverable. Keep `.tex` source and final PDF together; use a local `build/`
   for intermediates. Create `figures/` only when a reusable figure is authored,
   and `archive/` only when material is genuinely superseded. `references/`
   already holds the shared bibliography; link to existing PDFs instead of copying.
4. Use restrained colors, one principal claim per slide, vector PDF figures and
   PNG previews. Define a consistent method palette when the first figure is
   commissioned; distinguish diagnostic controls with dashed lines and labels.
   Start with the standard Beamer theme, 16:9, readable equations and no navigation
   symbols. Avoid a custom theme until a branding requirement exists.
5. Compile with `latexmk -pdf -interaction=nonstopmode -halt-on-error
   -outdir=build main.tex` from the document directory. For natbib use
   `plainnat` and the shared bibliography; select the final citation style for
   the venue. No shell escape is required.
6. Check logs for missing references, fonts and overfull boxes; render **every**
   page with `pdftoppm -r 150 -png build/main.pdf build/page`. Inspect the rendered
   pages for clipping, equation size, contrast and figure legibility; check text
   extraction and numerical claims. Successful compilation alone is insufficient.
7. Keep a short source/provenance note with the deliverable: result paths and
   SHA-256 hashes, sequence/method names, configuration/protocol, reference product,
   alignment/output point, code snapshot and whether the tree had commits.
   Preserve full precision in sources and round only for display. Copy the
   approved PDF beside its editable source after verification.

Do not duplicate raw data, large result files, paper PDFs or research plotting
pipelines. Future generated build files and artifacts should be excluded from
Git as appropriate. No directories are reserved as empty scaffolding.

## Verification at establishment

The current research suite passed: **57 tests in 7.57 s**, using the existing
environment with bytecode/cache writes disabled or redirected to `/tmp`.
The evidence checker reproduced three velocity CSV comparisons, nine saved
trajectories and twelve outage cases, and checked ten-seed RANSAC statistics and
the principal assessment table rows. Ruff lint/format and local Markdown links
pass; all six bibliography entries parse with BibTeX/plainnat. Six existing
diagnostic PNGs were visually reviewed. The supplied BRIO paper was text-extracted
and its model page visually inspected. These checks do not constitute fresh
full-sequence estimator reproduction or independent physical calibration.

Observed resources: about 113 GiB free on the 225 GiB project filesystem,
15 GiB RAM (about 7.8 GiB available), 12 logical CPUs; `/tmp` is RAM-backed.
Data occupy about 20 GiB and results 528 MiB. No downloads, installations, raw
data copies or parent-repository edits were made. The parent specification and
diary were intentionally left unchanged; this dated assessment records the
communication milestone without introducing another progress diary.
