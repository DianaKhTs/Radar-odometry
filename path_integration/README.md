# Automotive radar–inertial odometry

Research on trajectory reconstruction from FMCW Doppler radar and raw IMU data.
The primary development recording is **MSC-RAD4R Urban A0**. Existing SNAIL
automotive recordings are secondary regression/transfer benchmarks. The original
frozen radar–gyro estimator remains a regression control. Its strict Loop A0
batch-admission failure is preserved; the newer recovery cascade reconstructs the
full usable recording in offline replay, with substantial errors remaining.
Two-sided velocity smoothing is evaluated separately and gives mixed results.
No dependable final 3D or real-time odometry performance is claimed. ESKF remains
deferred.

Start with [recovery development](#cauchy-recovery-development) and
[offline smoothing](#offline-interpolation-and-smoothing). Earlier reproduction
sections retain the original protocols and negative results.

The authoritative research scope and protocol are in
[project_specifications.md](project_specifications.md); significant changes and
verified results are recorded in [diary.md](diary.md).

## Environment

Use [uv](https://docs.astral.sh/uv/) with CPython 3.12. From the repository root:

```bash
UV_PYTHON_INSTALL_DIR=.cache/uv-python uv sync --locked
uv run --locked dsp-project doctor
uv run --locked pytest
uv run --locked ruff check .
uv run --locked ruff format --check .
```

`uv.lock` pins the resolved dependencies. `uv.toml` places the package cache on
the project filesystem. The install-directory variable keeps managed Python
inside the project too; it is needed on first setup if Python 3.12 is unavailable.
No system Python or ROS installation is changed. For package builds:

```bash
uv build
```

The environment check prints JSON with package versions, CPU count, storage,
and thread settings. Check the intended data filesystem with
`uv run --locked dsp-project doctor --path /existing/data/path`.

For repeatable CPU experiments, begin with one worker and explicitly limit
library threads using `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`.
Record the settings with the experiment; runtime results are hardware dependent.

## Data and experiments

The pilot `20231208/data1` is installed at `data/raw/snail/20231208/data1/`.
Its original ZIP and SHA-256 manifest are in `data/raw/snail/archives/`.
The `NTU4DRadLM/` and
`snail-radar.github.io/` directories are local third-party documentation clones,
excluded from the parent repository. Preserve them in place.

Raw datasets belong under gitignored `data/raw/`; derived data under
`data/processed/`; experiment outputs under `results/<experiment-id>/`.
These directories are created only when needed. Raw inputs remain immutable.
Before acquisition, check archive and extraction sizes together against the
40 GiB project budget (increased from the initial 20 GiB) and keep at least 10%
of the data filesystem free. Current MSC Urban A0 selective acquisition has a
separate 1 GiB cap.

Run the streaming audit and preliminary ARS548 OLS/Cauchy comparison:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \
  uv run --locked dsp-project audit-snail data/raw/snail/20231208/data1 \
  --robust-scale 0.25 --output results/my-pilot-audit
```

Choose a new output directory each time. The command saves JSON provenance and
input statistics, per-scan CSVs, and a diagnostic PNG. It audits raw acceleration
and gyro only; fused IMU orientations are excluded. Reports distinguish
nonconvergence/rank failure from valid fits. Cauchy scale is exploratory.
The TLS reference is now installed separately. Run the development velocity
comparison (five methods, ten fixed RANSAC seeds):

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \
  uv run --locked dsp-project compare-velocity data/raw/snail/20231208/data1 \
  data/raw/snail/ref_trajs/fwd_bwd_loc/20231208/data1/ref_tls_T_xt32.csv \
  --repeat-seeds 10 --output results/my-velocity-comparison
```

Each seed retains metrics, source/input provenance, per-scan status/latency and
velocity CSVs, and an error plot. `summary.json` reports repeat variation.
Without `--repeat-seeds`, use `--seed 0` for a single pilot run. Trajectory baselines are available; see the specification for results.

The saved HTML report is historical evidence from unavailable notebooks and
recordings. Its numerical claims have not been reproduced in this checkout.

## Trajectory reconstruction

Use the saved framewise estimates and raw MTi3DK gyro/acceleration:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \
  uv run --locked dsp-project reconstruct data/raw/snail/20231208/data1 \
  results/20261116-snail-velocity-reference-10seeds/seed-00/velocity.csv \
  data/raw/snail/ref_trajs/fwd_bwd_loc/20231208/data1/ref_tls_T_xt32.csv \
  --max-radar-age 0.6 --output results/my-trajectory-run
```

Outputs include unaligned estimator NPZ trajectories, source snapshot, metrics,
and a comparison plot. References enter evaluation only. Ten seconds are used
for stationary initialization. During radar gaps the baseline holds radar-axis
velocity, continues gyro propagation, and records measurement age; it fails
beyond the explicit age limit. No existing output directory is overwritten.
For RANSAC variation, repeat with velocity CSVs `seed-00` through `seed-09`,
using a different output directory for each. No extra downloads are required.

## Sensitivity and covariance diagnostics

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \
  uv run --locked dsp-project sensitivity data/raw/snail/20231208/data1 \
  data/raw/snail/ref_trajs/fwd_bwd_loc/20231208/data1/ref_tls_T_xt32.csv \
  results/20261116-snail-velocity-reference-10seeds/seed-00/velocity.csv \
  results/20261116-snail-trajectories-10seeds/seed-00/cauchy.npz \
  --output results/my-sensitivity-study
```

This fixed development protocol saves oracle ablations (diagnostic only),
injected radar-dropout stress tests, conditional covariance matrices and
first-half-calibrated covariance coverage on the second half. See the
specification for assumptions and limits; this does not produce an ESKF result.

## IMU / radar-only / ESKF pilot comparison

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \
  uv run --locked dsp-project fusion data/raw/snail/20231208/data1 \
  data/raw/snail/ref_trajs/fwd_bwd_loc/20231208/data1/ref_tls_T_xt32.csv \
  results/20261116-snail-velocity-reference-10seeds/seed-00/velocity.csv \
  results/20261116-snail-sensitivity-04/covariance_diagnostics.npz \
  --config configs/eskf_pilot.toml --output results/my-fusion-comparison
```

Includes IMU-only, radar-only (Doppler + planar scan-matched yaw, no raw IMU),
radar–gyro control, ESKF, and explicitly labeled drift/noise ablations. Saves
trajectories, innovation/bias histories, metrics and source snapshots. Oracle
reference-velocity cases and diagnostic regressions are not estimator baselines.
The default ESKF currently performs worse than radar–gyro on this development
pilot; see the specification before interpreting the exploratory noise variants.

## Independent recording validation

The `20240113/data1` recording is installed. To reproduce its completed frozen
noise/calibration transfer using its saved framewise estimates:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \
  uv run --locked dsp-project validate-recording data/raw/snail/20240113/data1 \
  results/20261116-validation-20240113-velocity-01/velocity.csv \
  --reference data/raw/snail/ref_trajs/fwd_bwd_loc/20240113/data1/ref_tls_T_xt32.csv \
  --covariance-model results/20261116-snail-sensitivity-04/report.json \
  --regression-model results/20261116-snail-fusion-05/report.json \
  --output results/my-independent-validation
```

No validation model is refitted. Frozen covariance coverage transfers reasonably;
the pilot vertical-velocity corrections worsen error and are not deployed.
The original stationary-initialization gates fail on this recording, so a frozen
ESKF trajectory is not reported. See the specification for the exact failure,
input QA, reference limitations and the separate initialization revision below.
X36D duplicate timestamps are reported; no samples are silently removed.

## Revised stationary initialization and stop updates

Add the stationarity configuration to run a separate, matched development
comparison with covariance-aware initialization, zero-velocity updates,
zero-angular-rate updates and their combination:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \
  uv run --locked dsp-project fusion data/raw/snail/20231208/data1 \
  data/raw/snail/ref_trajs/fwd_bwd_loc/20231208/data1/ref_tls_T_xt32.csv \
  results/20261116-snail-velocity-reference-10seeds/seed-00/velocity.csv \
  results/20261116-snail-sensitivity-04/covariance_diagnostics.npz \
  --stationarity-config configs/stationarity.toml --output results/my-stop-comparison
```

The old initializer remains the default for reproducing prior experiments.
The revision saves causal per-frame evidence in `stop_decisions.json`, uses finite
observation uncertainty and excludes stop windows overlapping initialization.
Radar certifies initial standstill even for the IMU propagation control; disclose
that input when comparing with the strict earlier IMU-only baseline.
Latest checked runs are `results/20261116-stop-pilot-03/` and
`results/20261116-stop-validation-02/`. January is now development data for this
revision. The supplied `20231213/data1` short test has now been evaluated;
its fixed-time initialization failure and separate diagnostic revision are below.
Stop updates help default-filter results but hurt the x10-noise comparison;
see the specification before drawing a general accuracy conclusion.

Generate a concise comparison from saved results (choose an unused output file):

```bash
MPLCONFIGDIR=.cache/matplotlib uv run --locked python scripts/plot_stop_comparison.py \
  results/20261116-stop-pilot-03 results/20261116-stop-validation-02 \
  --output results/20261116-stop-validation-02/my-stop-summary.png
```

## Baseline-first diagnostics

Run four radar–gyro stop-correction cases, eight bounded ESKF noise/bias cases,
and six masked-radar intervals for four methods. No reference enters inference;
stop decisions are recomputed after masking radar. This command writes a compact
summary to stdout and saves trajectories, diagnostics, provenance and figures:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \
  uv run --locked dsp-project baseline-study data/raw/snail/20231208/data1 \
  data/raw/snail/ref_trajs/fwd_bwd_loc/20231208/data1/ref_tls_T_xt32.csv \
  results/20261116-snail-velocity-reference-10seeds/seed-00/velocity.csv \
  results/20261116-snail-sensitivity-04/covariance_diagnostics.npz \
  --output results/my-baseline-study
```

Configuration: `configs/baseline_study.toml`; detector and ESKF parameters retain
their existing configurations. The dropout study permits a 6 s stress-only
radar hold and reports violations of the operational 0.6 s age limit. It does
not relax the normal baseline's outage handling. Latest checked runs:
`results/20261116-baseline-study-pilot-01/` and
`results/20261116-baseline-study-january-01/`.

Stop refresh gives small, mixed nominal changes; keep the unchanged baseline as
the primary nominal method. Higher-noise ESKF improves longer injected outages,
with local/global accuracy and recovery tradeoffs documented in the specification.
Neither recording is an untouched test.

The separate reference-assisted timing screen changes no estimator input:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  uv run --locked python scripts/check_baseline_timing.py \
  results/20261116-baseline-study-pilot-01 results/20261116-baseline-study-january-01 \
  --output results/20261116-baseline-study-january-01/my-timing-screen.json
```

## Supplied rain/night recording

`20231213/data1` is installed selectively: ARS548, raw IMUs and calibration.
Its complete original ZIP and per-file extraction manifest are retained under
`data/raw/snail/archives/20231213-data1.*`. Unused lidar/images/radar remain in
the ZIP. For a future supplied archive, the importer verifies identity, capacity,
all CRCs and hashes, and refuses existing destinations:

```bash
uv run --locked python scripts/import_snail_archive.py data1.zip
```

Audit a selectively extracted primary-radar recording explicitly:

```bash
uv run --locked dsp-project audit-snail data/raw/snail/20231213/data1 \
  --radar-streams ars548/points --robust-scale 0.25 --output results/my-rain-audit
```

The frozen `--frozen-test` trajectory protocol rejects this recording: the vehicle
starts moving before its fixed initialization window ends. Do not relax its gates.
To reproduce the separately labelled first-certified-window diagnostic (no claim
that the frozen protocol passed):

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \
  uv run --locked dsp-project baseline-study data/raw/snail/20231213/data1 \
  data/raw/snail/ref_trajs/fwd_bwd_loc/20231213/data1/ref_tls_T_xt32.csv \
  results/20261116-heldout-20231213-velocity-01/velocity.csv \
  results/20261116-heldout-20231213-transfer-01/covariance.npz \
  --first-stationary-init --output results/my-first-stationary-diagnostic
```

`--frozen-test` selects only the two previously chosen ESKF settings, together
with four fixed baseline cases; it cannot be combined with the revised
`--first-stationary-init` policy. Configurations and failed-protocol evidence are
retained in `results/20261116-heldout-20231213-protocol-01/`; checked revised run:
`results/20261116-posttest-20231213-first-stop-01/`.

Reproduce the evaluation-only drift/geometry/secondary-gyro diagnosis:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \
  uv run --locked python scripts/diagnose_vertical_drift.py \
  results/20261116-baseline-study-pilot-01 results/20261116-baseline-study-january-01 \
  results/20261116-posttest-20231213-first-stop-01 --compare-zed-gyro \
  --output results/my-vertical-drift-diagnosis
```

This compares reference-orientation and reference-velocity oracle controls;
they are not viable estimators or calibration fits. It also checks a raw ZED
gyro replacement, excluding unsupported gaps and all vendor orientation inputs.
Radar velocity dominates pilot vertical drift; gyro-derived relative tilt has
a larger contribution on January and rain/night. See the specification before
generalizing a cause or adding a height sensor.

## Gyro frame, synchronization and tilt stability

Fit small frame/time corrections only on the pilot first half, then apply the
same parameters to its second half and the other recordings:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \
  uv run --locked python scripts/calibrate_gyro.py \
  results/20261116-baseline-study-pilot-01 results/20261116-baseline-study-january-01 \
  results/20261116-posttest-20231213-first-stop-01 \
  --config configs/gyro_calibration.toml --output results/my-gyro-calibration
```

This is reference-assisted **offline calibration**, with frozen transfer and
observability checks; it changes no raw data, extrinsic files or active defaults.
All variants in this experiment use common lidar-origin evaluation. The raw
input/frame conventions and earlier IMU-origin metrics remain documented in the
specification. Fitted models, lag profiles, stop means, source snapshots and
trajectories are saved. Latest checked run: `results/20261116-gyro-calibration-03/`.

The `OFFLINE_future_stop_bias` curve uses future detected stops to interpolate
gyro bias. It is an explicitly noncausal explanatory control, not an online
improvement or an identified true bias history. Simple quiet-gravity checks
mostly find stops and do not justify assuming pure gravity during driving.
Small frame/time corrections do not remove drift; original estimator defaults
remain in effect.

## Acceleration-compensated tilt aiding

Run the fixed causal development comparison (baseline, uncompensated gravity,
and compensated gravity), retaining the original initialization and calibration:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \
  uv run --locked python scripts/evaluate_tilt_aiding.py \
  results/20261116-baseline-study-pilot-01 results/20261116-baseline-study-january-01 \
  results/20261116-posttest-20231213-first-stop-01 \
  --config configs/tilt_aiding.toml --output results/my-compensated-tilt
```

Source/config snapshots, input hashes, observation decisions, trajectories and
plots are saved. Latest checked run: `results/20261116-compensated-tilt-01/`.
Compensation improves development ATE/vertical drift on all three recordings;
local RPE gains are mixed. The candidate remains opt-in pending fresh-data and
dropout validation; original estimator defaults remain unchanged.

## Frozen candidate and radar-loss comparison

`configs/candidate_protocol.json` freezes common first-certified-5-s initialization,
radar covariance, tilt windows/gates/gain and evaluation for original radar–gyro,
compensated radar–gyro, ESKF and ESKF ×10. All installed recordings are development
data. Original historical baseline trajectories remain regression controls.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \
uv run --locked python scripts/evaluate_protocol.py \
  results/20261116-baseline-study-pilot-01 \
  results/20261116-baseline-study-january-01 \
  results/20261116-posttest-20231213-first-stop-01 \
  --output results/my-frozen-candidates
```

This runs matched nominal and masked-radar cases, recomputes all tilt observations,
checks full-window support, snapshots the protocol/source, saves inference outputs,
and only then evaluates against TLS. Outages exceeding the operational 0.6-s
radar-age limit use explicitly labelled extended-hold stress trajectories.

Use the same inputs with `--stage densities` for the separate 16-case ESKF
noise/spacing/gyro-stop development sweep. Use `--stage coasting --protocol
configs/coasting_protocol.json` for the separate short inertial-coasting extension.
Choose a new output directory for each run. Neither changes the frozen candidate.

Checked artifacts are `results/20261116-candidate-v1-dropouts-01/`,
`results/20261116-eskf-density-development-01/` and
`results/20261116-compensated-coasting-01/`. Reproduce combined tables/plots:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \
uv run --locked python scripts/summarize_protocol.py \
  results/20261116-candidate-v1-dropouts-01 \
  results/20261116-eskf-density-development-01 \
  results/20261116-compensated-coasting-01 \
  --output results/my-protocol-summary
```

Latest checked summary: `results/20261116-protocol-summary-02/summary.md`.
Fresh sensor recordings are not installed. For eventual `--fresh` evaluation,
input JSON fields are `sequence`, `velocity`, `covariance`, `reference`, `audit`
(paths relative to repository root or absolute); primary raw IMU audit must pass.
Velocity CSV needs `method,status,time,vx,vy,vz`; covariance NPZ needs `time`,
`covariance`, `expanded_covariance`, matching the frozen model. The manifest
interface is prepared, but is not a validated long-route preprocessing pipeline.
In particular, `compare-velocity` excludes scans without reference support: do
not use its gapped output for continuous long-route odometry. Available reserved
long SNAIL TLS files have large middle gaps; the frozen full-interval scorer
rejects them. Agree an explicit segment/endpoint protocol or assess a continuous
reference before claiming long-route results. See the specification for details.

## MSC-RAD4R Urban A0

The authorized subset is stored under `data/raw/mscrad4r/URBAN_A0/`:
`3_RADAR/PCD/`, `3_RADAR/timestamp_radar.txt`, `4_NAVIGATION/` and
`5_CALIBRATION_URBAN/`. The full multimodal bag and separate images/lidar are
excluded from this acquisition. `download_manifest.json` records completion,
file IDs, sizes and SHA-256 hashes; `source_inventory.json` records the expected
files. The total project budget is 40 GiB and this subset has a 1 GiB transfer cap.

After the download receipt reports `complete: true`, audit the full sequence:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \
uv run --locked python scripts/audit_msc.py data/raw/mscrad4r/URBAN_A0 \
  --max-iterations 200 --output results/my-msc-audit
```

Use `--max-scans 50` for a smoke test. Outputs include timestamps/gaps, input/source
hashes, native-axis Cauchy velocity diagnostics, an exploratory plot and a
five-second radar-stop screen. This is input QA; it does not establish calibrated
covariances, trajectory accuracy, synchronization or a valid stationary initializer.
The raw IMU loader ignores AHRS quaternion columns, even if unavailable. Shared
PCD I/O supports strict binary and field-major LZF-compressed scalar exports.

The resumable acquisition helper is `scripts/download_msc_urban.py`; its input
inventory is `results/20261116-mscrad4r-drive-inspection-01/inventory.json` and it
requires the complete public embedded PCD listing. To retrieve that small listing:

```bash
curl -L --fail --max-time 30 --max-filesize 5000000 \
  'https://drive.google.com/embeddedfolderview?id=17m28_k6Q-ArNIUbKey5zWGpsGV63r5W7' \
  -o results/msc-urban-pcd-listing.html
python scripts/download_msc_urban.py \
  --inventory results/20261116-mscrad4r-drive-inspection-01/inventory.json \
  --listing results/msc-urban-pcd-listing.html --workers 6
```

Existing validated raw files are reused; mismatched recorded hashes fail. The
helper caps transfers and per-file size, checks storage reserve, validates payload
lengths, and checkpoints progress. Network permission may be required by the
execution environment. The saved inventory/probe files are data artifacts, not
included in Git. See the specification for reference and initialization limits.

The checked full audit is `results/20261116-msc-urban-a0-audit-03/` (all 1,513
fits converge with a 200-iteration cap). `...audit-01/` is the 50-iteration control;
`...audit-02/` is marked invalid as an iteration ablation. The complete subset is
275.38 MiB across 1,524 files. No qualifying five-second stop was found. The separate moving-start comparison
below enables exploratory trajectory evaluation; the SNAIL trajectory runner
remains dataset-specific. Calibration/synchronization and reference-quality
limitations are documented in the specification.


## MSC model comparison with a moving start

Historical all-model reproduction, including ESKF; ESKF development is deferred.
Use the frozen radar–IMU command below for current work.

Urban A0 has no stationary initialization window. A separately declared development
protocol in `configs/msc_evaluation.json` bootstraps gravity/velocity from the first
five seconds of raw IMU and radar, with zero uncertain bias priors. It preserves
the original SNAIL controls. Evaluate all applicable estimator families and bounded
noise variants, including masked-radar sensitivity:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \
uv run --locked python scripts/evaluate_msc.py data/raw/mscrad4r/URBAN_A0 \
  --outages --output results/my-msc-models
```

For a smoke test, use `--max-scans 300` and omit `--outages`. Choose a fresh output
folder. Estimates are saved before reference scoring. Reproduce gating diagnostics,
readable comparison/divergence plots, velocity proxies and outage tables:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \
uv run --locked python scripts/review_msc_models.py results/my-msc-models \
  --output results/my-msc-review
```

Checked full nominal table: `results/20261116-msc-models-01/summary.md`;
review: `results/20261116-msc-models-review-03/`. The inertial and radar+ICP controls
share radar/raw-IMU initialization; they are not sensor-pure from the moving start.
RTK supplies a position proxy with unknown antenna–IMU lever arm and fix quality.
Metrics distinguish yaw-only and SE3 ATE, initial-segment-aligned endpoint/height,
position increments and travel-course proxies; independent attitude/full pose RPE
is unavailable. This is exploratory development, not frozen SNAIL transfer.


## MSC physical and initialization diagnostics

Reuse the verified full MSC Cauchy velocity/covariance receipt to compare causal
2/5/10-s bootstraps on a common later interval, explicit assumed-bias sensitivities,
robust radar geometry, spatial deletion stress, raw-sensor consistency and RTK QA:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \
uv run --locked python scripts/diagnose_msc.py data/raw/mscrad4r/URBAN_A0 \
  --models results/20261116-msc-models-01 --output results/my-msc-physical
```

Use `--max-scans 300` for a smoke run; 10-s metrics may be unavailable on short
intervals. `--geometry-stride 10` is the default sampled spatial stress protocol.
Checked findings: `results/20261116-msc-physical-01/findings.md`; this diagnostic
study does not calibrate covariance, identify semantic movers or promote a model.


## Frozen MSC radar–IMU protocol

`configs/msc_radar_imu_candidate.json` freezes Cauchy radar–gyro as the default
and original compensated tilt as a control. The expanded uncertainty gate rejects
all nominal Urban A0 tilt windows under current bias priors; coasting worsens both
two-second outage sites. Neither extension is enabled in the default candidate.
Independent MSC validation is pending. Checked scientific interpretation and
limitations: `results/20261116-msc-radar-imu-study-01/findings.md`.

Run directly from raw exports (Cauchy only, no ESKF), or add the shown cache option
for the already checked Urban A0 inputs:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \
uv run --locked python scripts/evaluate_msc_radar_imu.py data/raw/mscrad4r/URBAN_A0 \
  --config configs/msc_radar_imu_candidate.json \
  --velocity-cache results/20261116-msc-models-01 \
  --outages --output results/my-msc-frozen
```

Omit `--velocity-cache` for fresh data; use `--calibration PATH` for that recording's
calibration reports. Never reuse Urban extrinsics for another rig. Use
`--max-scans 300` without `--outages` for bounded raw-data smoke testing.
The configuration defaults to the frozen candidate. Unsupported raw streams
fail explicitly. Masked stress runs save `age_support` and `continuous_support`;
a stress trajectory after the operational age ceiling is not valid recovery.

To reproduce the seven-method development study, explicitly replace `--config`
with `configs/msc_radar_imu_study.json`. Its post-study selection is deterministic:

```bash
uv run --locked python scripts/freeze_msc_radar_imu.py results/my-msc-study \
  --output configs/my-msc-candidate.json --receipt results/my-freeze
```

Use new output paths; do not overwrite the existing frozen candidate. Recompute
all checked metrics, gap assertions and physical baseline regressions:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \
uv run --locked python scripts/verify_msc_radar_imu.py \
  results/20261116-msc-radar-imu-study-01 \
  --frozen results/20261116-msc-radar-imu-frozen-check-01 \
  --raw-smoke results/20261116-msc-radar-imu-raw-smoke-01 --snail \
  --output results/my-msc-validation.json
```


## MSC bias diagnostics

Fit conditional radar/raw-IMU consistency models without RTK/AHRS inputs:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \
uv run --locked python scripts/diagnose_msc_bias.py data/raw/mscrad4r/URBAN_A0 \
  --output results/my-msc-bias
```

Use `--case-limit 2 --max-nfev 8` for a bounded numerical smoke run (convergence
may be incomplete). Follow up iteration-limit cases explicitly, preserving the
original run:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \
uv run --locked python scripts/diagnose_msc_bias.py data/raw/mscrad4r/URBAN_A0 \
  --case-names second_2s_joint window1s --max-nfev 30 \
  --warm-start results/my-msc-bias/report.json --output results/my-msc-bias-refined
```

For converged first-block cases, test a later trajectory using fitted gravity and
consistent gyro propagation for its initial tilt:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \
uv run --locked python scripts/evaluate_msc_bias_correction.py data/raw/mscrad4r/URBAN_A0 \
  --fits results/my-msc-bias/report.json --output results/my-msc-bias-correction
```

These fits are conditional diagnostics, not confirmed sensor biases or default
corrections. Verified interpretation: `results/20261116-msc-bias-review-01/findings.md`.
No gyro-bias correction has been promoted.


## Geometry-aware velocity experiments

Compare the frozen radar–gyro trajectory with short gyro-transported velocity
priors and finite normal/lateral velocity priors:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \
uv run --locked python scripts/evaluate_msc_geometry.py data/raw/mscrad4r/URBAN_A0 \
  --outages --output results/my-msc-geometry
```

Use `--max-scans 300` without `--outages` for smoke testing. Settings and sensitivity
cases: `configs/msc_geometry_study.json`. Vehicle frame/point are unverified
hypotheses; these are experimental priors, not the default candidate. Shared-error
covariance is uncalibrated and no world vertical velocity is clamped. Verified
findings: `results/20261116-msc-geometry-review-01/findings.md`; modest improvements
are smaller than mounting-pitch sensitivity. Frozen candidate remains unchanged.


## Radar–IMU calibration and synchronization diagnostics

Use cached converged Cauchy/RANSAC fits; calibration inputs are raw radar velocity
and IMU only. The procedure does not run ESKF or fit to reference trajectories:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \
uv run --locked python scripts/diagnose_msc_calibration.py data/raw/mscrad4r/URBAN_A0 \
  --output results/my-msc-calibration
```

Use `--smoke` for a bounded smoke protocol. Full settings/bounds/blocks and
multistart policy are in `configs/msc_calibration_study.json`. Positive time shift
assigns a radar timestamp to a later IMU instant. Camera–IMU time shift is not
radar timing. Checked fits do not justify changing the supplied calibration.

Small original calibration exports are installed separately under
`data/raw/mscrad4r/CALIBRATION_URBAN_AUDIT/`; receipt there and public IDs/URLs in
`results/20261117-msc-calibration-source-01/sources.json`. No bags downloaded.
Validate the original reflector pairs under both declared image models:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \
uv run --locked python scripts/validate_msc_reflectors.py \
  data/raw/mscrad4r/CALIBRATION_URBAN_AUDIT \
  --driving-study results/my-msc-calibration --output results/my-msc-reflectors
```

These are original calibration observations with unresolved image conventions,
not independent in-drive mounting truth. Scientific conclusions and reproduction
artifacts: `results/20261117-msc-calibration-review-01/findings.md`. The experimental
raw-image refit is stored under `results/20261117-msc-reflector-check-01/derived_raw_image_calibration/`
and can be passed to the existing radar–IMU runner via `--calibration`; it is not
the default or a promoted correction. Frozen configuration remains unchanged.

### Bounded startup and independent MSC transfer

The original five-second control remains `configs/msc_radar_imu_candidate.json`.
The Urban-selected twenty-second bootstrap is `configs/msc_radar_gyro_20s.json`;
its pre-test decision receipt is `configs/msc_initialization_frozen.json`.
The twenty-second variant failed 3D transfer and is not promoted; original 5-s
remains the default research control. Both use Cauchy radar/raw gyro, supplied
sequence calibration, no fitted bias,
no ongoing tilt aiding and no inertial coasting. Startup is unavailable odometry,
not a retroactively reconstructed prefix. See the specification for validation
status and negative results.

Reproduce the bounded Urban development comparison (fresh output required):

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \
uv run --locked python scripts/evaluate_msc_initialization.py \
  data/raw/mscrad4r/URBAN_A0 \
  --calibration data/raw/mscrad4r/URBAN_A0/5_CALIBRATION_URBAN \
  --velocity-cache results/20261116-msc-models-01 \
  --output results/my-msc-startup
```

Validate the frozen pair without a development sweep or fresh-reference tuning:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \
uv run --locked python scripts/evaluate_msc_initialization.py \
  data/raw/mscrad4r/LOOP_A0 \
  --calibration data/raw/mscrad4r/LOOP_A0/5_CALIBRATION_LOOP \
  --frozen configs/msc_initialization_frozen.json \
  --output results/my-msc-loop
uv run --locked python scripts/verify_msc_initialization.py \
  results/my-msc-loop data/raw/mscrad4r/LOOP_A0
```

These runs save inference before loading RTK, source snapshots, hashes, rejected
initializations, native startup intervals and matched common-interval metrics.
`verify_msc_initialization.py` recomputes all metrics and additionally scores the
chosen pair on their earliest shared >=20-s interval. It does not reselect.

The historical `download_msc_urban.py` helper now handles both Urban/Loop A0
through `--sequence urban|loop`. Use `--metadata-only` first; then `--listing`
with the complete embedded Drive listing and `--timestamps` pointing to the
recording's own radar timestamps. `--cap-gib 3 --workers 16` bounds transfer and
I/O concurrency; interrupted requests resume through verified source hashes.
No full bags, lidar or camera images are needed. Never substitute Urban
calibration for Loop. The project storage budget remains 40 GiB.

The complete Loop command above is expected to fail at scan3131 under the frozen
200-iteration criterion; this negative result is preserved. To reproduce the
**diagnostic prefix only**, add `--max-scans 3131` and a fresh output directory.
This is not full-sequence validation. The common40-s initial yaw gauge is stationary
and unsuitable for local/endpoint interpretation; the verifier also reports the
previously declared matched moving-start20-s comparison. Horizontal metrics use
XY coordinates; discarding reported height cannot improve those coordinates.

### Endpoint-priority MSC replay

The selected offline pipeline uses radar-only confidence, the original and
smoothed-prior Doppler modes, and a fixed 0.3 s quadratic final smoother.
The stop update corrects gyro offset only. Reproduce the scored trajectories
from the existing MSC outputs:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --locked python \
  scripts/evaluate_msc_component_audit.py \
  --lean-inputs results/20261118-msc-endpoint-inputs-01 \
  --output results/new-msc-endpoint-model
```

To rebuild lean input stages, use the following pattern for Loop A0.
Use the corresponding archived recovery and offline paths for the other
two drives and label their lean stage folders with urban or b0.

```bash
seq=data/raw/mscrad4r/LOOP_A0
rec=results/20261117-msc-recovery-loop-01
off=results/20261117-msc-offline-loop-01
root=results/new-msc-lean-inputs/loop
uv run --locked python scripts/evaluate_msc_velocity_bridge.py "$seq" \
  --cascade "$rec" --offline "$off" --radar-seed-only --output "$root/bridge"
uv run --locked python scripts/evaluate_msc_doppler_hypotheses.py "$seq" \
  --cascade "$rec" --offline "$off" --bridge "$root/bridge" \
  --spatial-only --output "$root/hypotheses"
```

For a one-recording replay pass --scenes loop with the rebuilt root.
[Component audit](results/20261118-msc-endpoint-model-01/findings.md).

### Bounded-memory replay of the endpoint model

The selected rolling policy commits estimates at 4 Hz with a scheduled
delay of up to 4.25 s. It uses the existing per-scan cascade and raw radar
clouds. To regenerate the comparison and check that committed outputs
survive removal of future inputs, run:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --locked python \
  scripts/evaluate_msc_fixed_lag.py --config configs/msc_fixed_lag_boundary.json \
  --policy seed8-lag3-final1 --prefix-check --output results/new-msc-fixed-lag
```

Each archive contains the radar knot and the timestamp at which the replay
commits it. [Rolling replay findings](results/20261118-msc-fixed-lag-selected-01/findings.md).

### Accelerometer and recovery timing audit

Replay the stop-gate and startup leveling ablations on the same three
MSC clocks. The runner also compares quadratic and Huber Doppler reseeding.
The second command times both LAD backends on the recorded scans that
triggered the fallback. Use fresh output directories.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --locked python \
  scripts/evaluate_msc_accelerometer.py --output results/new-msc-accelerometer
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --locked python \
  scripts/benchmark_msc_recovery_solver.py --output results/new-msc-recovery-solver
```

To exercise the faster LAD backend in the MSC recovery runner, pass
`--l1-solver highs-ipm`. [Accelerometer audit findings](results/20261119-msc-accelerometer-01/findings.md),
[recovery timing findings](results/20261119-msc-recovery-solver-01/findings.md).

### Loop B0 smoothing validation

The selected road recording is stored under `data/raw/mscrad4r/LOOP_B0`.
The acquisition receipt and the check against all 3,687 radar timestamp
indices are required by the runner. This command creates a fresh result
directory and runs the strict startup check before the delayed-start
diagnostic if the strict gate fails.

```bash
bash scripts/run_msc_loop_b0_validation.sh results/my-loop-b0-validation
```

The final report is `comparison/report.json`. All smoothing cases share the
selected Doppler observations, calibration-specific attitude, RTK scoring
interval and initial yaw gauge. The delayed-start protocol bounds the
diagnostic at 60 s and reports the actual delay. It is a separate evaluation
from the frozen five-second startup test. See
[acquisition inventory](results/20261118-msc-loop-b0-acquisition-01/inventory.json)
and [comparison protocol](configs/msc_loop_b0_validation.json).

### Cauchy recovery development

The original frozen estimator remains unchanged. The follow-up compares strict
reject/hold, bounded Cauchy extension, L1 fallback, L1-initialized Cauchy and
candidate-selection policies under `configs/msc_velocity_recovery.json`.
Loop A0 is consumed development data; these are not new independent test results.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \
uv run --locked python scripts/evaluate_msc_velocity_recovery.py \
  data/raw/mscrad4r/LOOP_A0 \
  --calibration data/raw/mscrad4r/LOOP_A0/5_CALIBRATION_LOOP \
  --audit results/20261117-msc-loop-audit-01 \
  --output results/my-msc-recovery
uv run --locked python scripts/verify_msc_velocity_recovery.py \
  results/my-msc-recovery data/raw/mscrad4r/LOOP_A0 \
  --audit results/20261117-msc-loop-audit-01
```

Use `--method cascade` for actual lazy execution: extend failed Cauchy fits up to
1,000 iterations; if recovery guards reject, solve L1 and restart Cauchy; otherwise
reject the scan. Hold accepted radar velocity within 0.6 s, then permanently stop.
No zero velocity substitution, future measurements, restart or coasting. Retain
full pitch/roll and height diagnostics. Fallback covariances are not calibrated
or used in ESKF; the common first-five-second bootstrap is unchanged.

A successful solver or complete timestamp support does not establish correct
ego-motion. L1 can take seconds on difficult scans; this offline replay does not
model processing backlog or establish real-time availability. Findings and full
versus common-interval results: `results/20261117-msc-recovery-loop-01/`.

### Offline interpolation and smoothing

Future-data reconstruction is a separate experiment; the causal cascade remains
unchanged. It compares linear interpolation with quadratic/Huber acceleration and
discrete-jerk smoothing under `configs/msc_offline_smoothing.json`.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \
uv run --locked python scripts/evaluate_msc_offline.py \
  data/raw/mscrad4r/LOOP_A0 \
  --cascade results/20261117-msc-recovery-lazy-01 \
  --output results/my-msc-offline
uv run --locked python scripts/verify_msc_offline.py \
  results/my-msc-offline data/raw/mscrad4r/LOOP_A0 \
  --cascade results/20261117-msc-recovery-lazy-01
```

For Urban use its raw sequence and `results/20261117-msc-recovery-urban-01`.
A bounded smoke accepts `--max-seconds 20`; full runs include the predeclared masks.
A previously generated recovery cache containing `cascade.npz` and
`scan_velocities.npz` is required; create one with the preceding recovery command.

Offline integration uses exact areas under linearly interpolated world velocity.
Smoothing timescales are regularization parameters, not finite windows or online
delays. Only bracketed gaps up to0.8 s are filled; long gaps stop reconstruction.
The causal limit remains0.6-s measurement age. Shared clean-cascade scoring yaw
allows matched horizontal comparisons; reference does not enter inference.
Strong smoothing helps Loop but harms Urban local dynamics, and a bad boundary
can make plain interpolation worse. See the [offline findings](results/20261117-msc-offline-loop-01/findings.md).

### Local RaDICaL team exports

The supplied bags are in `data/raw/radical/bags/`. Both original Bartlett/Capon
ZIPs are in `data/processed/radical/2020-07-24-16-13-46/team_exports/`; their
10,030 timestamps exactly match the July bag. Read NPZ files directly from the
ZIPs with `zipfile`/`numpy.load(..., allow_pickle=False)`; no duplicate extraction
is needed. The supplied `ford_edge_1.bag` is incomplete and retained under
`data/raw/unclassified/incomplete/`.

`scripts/audit_radical_local.py --bags ... --archives ... --output results/new-audit`
repeats the bounded index and complete cloud/ZIP audit. Output must be fresh.
`--organize` is for new incoming files only and refuses existing destinations.
No ROS dependency or bulk image/ADC extraction is required.

These are planar clouds with unvalidated Doppler sign/calibration/aliasing;
do not run the MSC3D adapter directly. July has IMU; June does not. Neither supplied
bag contains ground-truth platform poses. See
[local audit findings](results/20261117-radical-local-audit-01/findings.md).


Run the bounded July planar feasibility experiment (fresh output directory):

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \
  uv run --locked python scripts/evaluate_radical_planar.py --output results/new-radical-pilot
uv run --locked python scripts/diagnose_radical_planar.py results/new-radical-pilot
```

The default evaluates every fifth frame with OLS/Cauchy/RANSAC. `--max-frames 100`
provides a real-data smoke run; `--config configs/radical_planar_coherence.json`
runs the separate coherence ablation. Inputs stay compressed; no ROS dependency.
Outputs are velocity diagnostics and conditional planar radar-origin segments,
with uncertain signs/mounting/yaw bias and explicit gaps, not validated full-route
odometry. See [feasibility findings](results/20261117-radical-planar-02/findings.md).


### MSC inertial consistency and adaptive gap smoothing

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \
  uv run --locked python scripts/evaluate_msc_inertial_consistency.py data/raw/mscrad4r/URBAN_A0 \
  --cascade results/20261117-msc-recovery-urban-01 \
  --offline results/20261117-msc-offline-urban-01 --output results/new-msc-inertial
uv run --locked python scripts/verify_msc_inertial_consistency.py results/new-msc-inertial \
  --offline results/20261117-msc-offline-urban-01 --sequence data/raw/mscrad4r/URBAN_A0
```

Use `--max-seconds 20` for an inference smoke run (omit full verification then).
For Loop use `LOOP_A0` and the corresponding `loop` result directories. This is
an offline development comparison, not enabled innovation gating or routine
inertial coasting. See [findings](results/20261117-msc-inertial-urban-03/findings.md).


### MSC reliability-weighted offline reconstruction

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \
  uv run --locked python scripts/evaluate_msc_velocity_bridge.py data/raw/mscrad4r/LOOP_A0 \
  --cascade results/20261117-msc-recovery-loop-01 \
  --offline results/20261117-msc-offline-loop-01 --output results/new-msc-bridge-loop
uv run --locked python scripts/verify_msc_velocity_bridge.py results/new-msc-bridge-loop \
  --cascade results/20261117-msc-recovery-loop-01 \
  --offline results/20261117-msc-offline-loop-01 --sequence data/raw/mscrad4r/LOOP_A0
```

Replace `LOOP_A0`/`loop` with `URBAN_A0`/`urban` for the guard recording. Optional
`--max-seconds 20` bounds reconstruction smoke; feature audit still covers native
accepted frames. `--quality-cache results/previous-run/quality_features.npz` reuses
source-linked radar diagnostics. All outputs require a fresh directory.
This quality-only comparison retains `quality_adaptive.npz`; bridge/lateral
variants are controlled ablations. This uses future data and does not replace
the causal cascade. [Findings and limitations](results/20261117-msc-bridge-loop-01/findings.md).


### MSC competing Doppler hypotheses

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \
  uv run --locked python scripts/evaluate_msc_doppler_hypotheses.py data/raw/mscrad4r/LOOP_A0 \
  --cascade results/20261117-msc-recovery-loop-01 --bridge results/20261117-msc-bridge-loop-01 \
  --offline results/20261117-msc-offline-loop-01 --output results/new-msc-hypotheses-loop
uv run --locked python scripts/verify_msc_doppler_hypotheses.py results/new-msc-hypotheses-loop \
  --cascade results/20261117-msc-recovery-loop-01 --bridge results/20261117-msc-bridge-loop-01 \
  --sequence data/raw/mscrad4r/LOOP_A0 --offline results/20261117-msc-offline-loop-01
```

`--pilot 12` runs a bounded generation smoke without scoring. Preferred new
experimental output is `spatial_support.npz`; temporal selection gave the same
result here. This is one offline reseeding/selection pass with frozen confidence,
not a validated final3D method. Urban uses the corresponding `URBAN_A0`/`urban`
paths. [Findings](results/20261117-msc-hypothesis-loop-01/findings.md).


To reproduce the read-only MSC normalized-error, historical-alignment and stopped
IMU consistency review from saved current results:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \
  uv run --locked python scripts/diagnose_msc_discrepancies.py --output results/new-msc-review
```

This computes evaluation diagnostics only; it applies no bias/tilt correction.
[Findings](results/20261117-msc-discrepancy-review-06/findings.md).


The preferred model for **Urban A0** uses the full gyro offset estimated from
Loop A0. This replay preserves Urban's own startup attitude and uses the offset
from startup. Reproduce it from the existing MSC pilot outputs.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \
  uv run --locked python scripts/evaluate_msc_bias_transfer.py --output results/new-msc-bias-transfer-urban
```

Use `loop_full.npz` as the preferred Urban trajectory and the corresponding
`loop_full` case in `report.json` for metrics. [Urban results](results/20261117-msc-bias-transfer-urban-01/findings.md).

The separate **stop-based model** estimates gyro offset and tilt within the
target recording and activates after the first confirmed stop.

First-stop gyro-offset/tilt ablations and matched radar/accelerometer height
comparison (uses existing MSC pilot outputs; writes a new directory):

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \
  uv run --locked python scripts/evaluate_msc_stop_validation.py data/raw/mscrad4r/LOOP_A0 \
  --cascade results/20261117-msc-recovery-loop-01 \
  --hypotheses results/20261117-msc-hypothesis-loop-01 \
  --bridge results/20261117-msc-bridge-loop-01 \
  --offline results/20261117-msc-offline-loop-01 --output results/new-msc-stop-loop
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  uv run --locked python scripts/verify_msc_stop_validation.py results/new-msc-stop-loop
```

`--max-seconds 60` provides a bounded inference smoke. For full Urban use
`URBAN_A0` and corresponding `urban` result paths/output name. The verification
entry point replays these named pilot inputs and expects an output name containing
`loop` or `urban`. Reports distinguish full-interval radar metrics from the
post-stop height comparison. Urban has no qualifying stop and retains control.
[Findings](results/20261117-msc-stop-loop-03/findings.md).

Local-gravity interpretation can be replayed separately after inference:

```bash
uv run --locked python scripts/diagnose_msc_local_gravity.py \
  results/new-msc-stop-loop data/raw/mscrad4r/LOOP_A0
```

This diagnostic uses reference latitude/altitude for an explicitly labeled
sensitivity analysis; it changes no estimated trajectory or frozen protocol.
