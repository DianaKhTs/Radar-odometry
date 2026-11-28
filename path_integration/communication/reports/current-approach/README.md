# Current approach: two-page technical brief

`current_approach.pdf` compares causal acceleration-compensated radar–gyro
odometry with its matched unchanged baseline, an uncompensated control and the
x10-density ESKF. All results are development evidence, with the failed Dec 13
frozen initialization disclosed.

Source: `main.tex`. Generated numeric tables: `ate_table.tex` and
`height_table.tex`. `prepare_results.py` verifies nine saved trajectories using
the research evaluator and regenerates the tables and result SHA-256 manifest.
The figure links to the existing presentation vector asset rather than duplicating
its source or dataset. No research code or data were modified.

Rebuild from this directory:

```bash
PYTHONDONTWRITEBYTECODE=1 ../../../.venv/bin/python -B prepare_results.py
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex
cp build/main.pdf current_approach.pdf
pdftoppm -r 150 -png build/main.pdf build/page
```

Verified 2026-11-16: both pages visually inspected, no overfull boxes, numerical
tables checked against retained outputs, and source script passes Ruff lint/format.
No new estimator experiments were run. This brief is a communication milestone;
the parent specification and diary remain unchanged.
