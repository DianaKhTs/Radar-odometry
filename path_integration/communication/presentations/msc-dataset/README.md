# MSC-RAD4R automotive dataset presentation

24 slides, 22 main plus metric/source backup. Intended for a technical team
meeting of approximately 20–25 minutes. Snapshot: 17 November 2026.

- `msc_rad4r_dataset.pdf`: presentation, 16:9, 24 pages.
- `main.tex`: editable Beamer source, scientific schematics and embedded notes.
- `speaker_notes.md`: one commentary section per slide.
- `make_figures.py`: nine scientific figures, reading raw exports/saved audits only.
- `evidence_manifest.json`: hashes of consumed raw/result files, source and assets.
- `assets/`: five unmodified official dataset illustrations, credited below.
- `figures/`: generated plots, including vector text/axes and rasterized point marks.

The dataset is MSC-RAD4R, not NTU4DRadLM. Urban A0 is consumed development data.
Loop A0 failed full frozen admission and is reported only with an explicitly
conditional prefix diagnostic. The final five-second Cauchy radar–gyro baseline
remains a research control with known failures. Earlier SNAIL presentation/brief
results must not be treated as general MSC improvements. No research estimator,
configuration, metric definition or raw dataset changed for this presentation.

## Rebuild

From this directory:

```bash
PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/msc-deck-mpl \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  ../../../.venv/bin/python -B make_figures.py
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex
cp build/main.pdf msc_rad4r_dataset.pdf
pdftoppm -r 150 -png build/main.pdf build/slide
```

The supplied assets and figures are sufficient to compile the LaTeX source
without reacquiring research inputs. Regenerating scientific figures requires
the parent repository, existing Python environment and original local exports.
Speaker notes are embedded using Beamer `\note{}` and also exported to Markdown.

## Verification and review iterations

1. Inspected all 23 initial slides. Found table-following text flowing inline,
   cramped rig paragraphs and an underemphasized point-cloud view.
2. Corrected the layouts, strengthened the measured-cloud contrast, included full
   histogram ranges and added a physical Doppler diagram. Inspected all 24 slides.
3. Enlarged the point-cloud panel and added interpretation beside it. Inspected
   that final page and the timing figure at 1500-pixel resolution. The final
   build has 24 pages and no overfull/underfull box warnings.

Numeric checks reproduce 79 rejected Loop scans from the saved CSV, check the
reflection fractions against the scene-statistics report, and match the four
transfer RMS values to the final closure findings. Routes and timing plots read
raw data directly. This task did not rerun the full estimator study or test suite.
Ruff lint/format pass for the figure script. The final PDF was visually checked,
not inspected in PowerPoint. Build previews stay in ignored `build/`.

Communication milestone: produced the first MSC-focused dataset deck after
refreshing the changed project scope and closed-study findings. Parent diary
and specification remain read-only. Approximately 13 MB of official illustrations
were downloaded; no sensor archives, driving images or lidar payloads acquired.

## Official sources and image credits

Original paper: Choi et al. *MSC-RAD4R: ROS-Based Automotive Dataset With 4D
Radar*. IEEE RA-L 8(11), 7194–7201 (2023).
https://doi.org/10.1109/LRA.2023.3307005
Author-lab metadata: https://msc.kaist.ac.kr/bbs/board.php?bo_table=sub2_2_a&wr_id=10
The original full paper was not accessed for this task.

Official pages checked 17 November 2026:

- https://mscrad4r.github.io/home/ — overall published collection and Urban D0 example.
- https://mscrad4r.github.io/platform/ — hardware, nominal rates, coordinate note.
- https://mscrad4r.github.io/urban/urbanA0/ — Urban sequence metadata and route map.
- https://mscrad4r.github.io/loop/loopA0/ — Loop sequence metadata and route map.
- https://mscrad4r.github.io/urban/calibration/ — calibration products/procedures.

KAIST MSC Lab image originals, under
`https://mscrad4r.github.io/assets/images_gitblog/`:

- `fig2_IONIQ.png`: acquisition vehicle, used on the cover.
- `fig1_CAD.png`: complete platform CAD/axes figure, slide 3.
- `URBAN_D0.png`: multimodal author demonstration, slide 5.
- `Course_URBAN_A.PNG`: route-family overview, slide 6.
- `Course_LOOP_A.PNG`: route-family overview, slide 6.

These are source illustrations reproduced for the requested team research
presentation. They are not newly generated photographs, local A0 camera samples
or evidence that all sensor payloads were acquired. Credits remain on the slides.

Scientific source identifiers are shown on the slides and retained in the hash
manifest. The authoritative final interpretation is
`results/20261117-msc-study-closure-01/findings.md` in the parent repository.
