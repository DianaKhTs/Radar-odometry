# Team progress presentation

25 slides: 22 main slides for approximately 20 minutes, then 3 technical backup
slides. Written for a technical research team. Source/evidence snapshot:
2026-11-16, including the acceleration-compensated tilt study.

- `radar_inertial_progress.pdf`: presentation PDF, 16:9.
- `main.tex`: editable Beamer slides, equations, tables, schematic and notes.
- `speaker_notes.md`: presenter commentary, one section per slide.
- `make_figures.py`: six vector figures from existing numerical outputs only.
- `evidence_manifest.json`: SHA-256 hashes of consumed results and figure source.

From this directory, rebuild with the existing environment:

```bash
PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/rio-team-mpl \
  ../../../.venv/bin/python -B make_figures.py
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex
cp build/main.pdf radar_inertial_progress.pdf
pdftoppm -r 150 -png build/main.pdf build/slide
```

The deck labels the Dec 13 trajectory protocol as post-test development. Its
velocity transfer retains frozen settings. Compensated tilt remains an opt-in
development candidate. Main trajectory figures evaluate the IMU origin. The
calibration study's different output origin is disclosed in backup material.

Verification: all 25 rendered slides visually reviewed, no overfull boxes in the
LaTeX build, six baseline/compensated trajectories' ATE and endpoint height
recomputed using the existing evaluator, and the earlier communication evidence
checker passed. No research estimators, datasets or configuration files changed.
The existing research diary reports 59 tests for the latest research stage;
this authoring task did not rerun that full test suite.

Communication milestone, 2026-11-16: created the first substantive team progress
deck, added the latest tilt study after refreshing the project diary/specification,
and retained the failed frozen initialization and negative fusion comparisons.
Parent documentation remains read-only.
