# Communication assessment — 2026-11-16

Initial evidence snapshot for planning future deliverables. The subsequent
[team progress deck](presentations/team-progress/radar_inertial_progress.pdf) also
includes the newer acceleration-compensated tilt study, which this snapshot predates.
The parent [specification](../project_specifications.md) remains authoritative.
Numbers below were checked against saved outputs; the existing 57-test suite
was rerun successfully. Estimators were not rerun on full recordings.

## 1. Current scientific state

The question is when radar–inertial fusion earns its added complexity over a
physical Doppler/gyro baseline. Three short SNAIL SUV recordings at Starlake Tower
have ARS548 detections, raw MTi3DK acceleration/gyro, supplied extrinsics and
TLS-map-based lidar reference trajectories. They provide repeated-route evidence,
not geographically independent or broad adverse-weather validation.

| Recording | Current evidence status | Trajectory interval / reference distance |
| --- | --- | --- |
| `20231208/data1` | Pilot development | 130.412 s / 274.616 m |
| `20240113/data1` | Initially frozen transfer; now revised-protocol development | 197.059 s / 540.663 m |
| `20231213/data1` | Frozen velocity transfer; frozen trajectory initialization failed; later post-test diagnostics | 113.186 s / 275.779 m for revised start only |

Implemented and tested: OLS, Doppler-only WLS, RANSAC/refit, Cauchy/Welsch IRLS;
radar–gyro and inertial dead reckoning; a radar-only Doppler + planar-ICP-yaw
baseline; a loosely coupled 15-state ESKF; stationarity/stop updates, bounded
noise/outage studies, conditional covariance and offline gyro diagnostics.
The current decision is to retain unchanged radar–gyro for nominal local
accuracy and ESKF as a bounded outage comparator. Online attitude/bias stability
and fresh initialization validation remain ongoing. Tight Doppler filtering,
smoothing, non-holonomic constraints, barometric aiding and learned weighting
are conditional ideas, without validated project results.

### Physical and mathematical thread

With positive-away Doppler, static target bearing \(u_j^R\), and radar-origin
velocity \(v_R^R\),

\[
d_j=-{u_j^R}^{\!T}v_R^R+\epsilon_j,\qquad
v_R^R=R_{IR}^{T}\left(R_{WI}^{T}v_I^W+
 (\omega_m^I-b_g^I)\times\ell_{IR}^I\right).
\]

Here \(R_{AB}\) maps B vectors into A; \(\ell_{IR}^I\) points from IMU to radar.
SI units, world z up, and xyzw quaternion interchange are used. The body used
in earlier specification equations is IMU-centered; the dataset's lidar origin
is different. A scan constrains translation through diverse lines of sight;
it does not directly measure arbitrary angular velocity.

OLS/WLS and robust fits solve this scan model using SVD. Robust influence weights
reduce inconsistent returns but are not physical inverse variances. Constant
ARS548 Doppler sigma (0.25 m/s) makes Doppler-only WLS identical to OLS.
The radar–gyro baseline integrates raw bias-corrected gyro on SO(3), subtracts
the rotational lever-arm velocity, rotates translation into world, and integrates
position. It holds radar-axis velocity between arrivals and rejects radar age
above 0.6 s in nominal use. It does not integrate accelerometer translation
during driving.

The ESKF propagates \((p^W,v^W,R_{WI},b_g^I,b_a^I)\) from raw IMU and updates
with fresh radar velocity/full covariance. Its right attitude error is
\(R_{true}=R_{nom}\operatorname{Exp}(\delta\theta)\). Joseph updates and SO(3)
covariance reset preserve numerical structure; they cannot establish real-data
stochastic consistency. Reference orientations, GNSS/INS outputs and vendor IMU
quaternions are excluded from inference. Radar-only yaw uses scan geometry and
fixed roll/pitch; it is not a Doppler-only orientation estimate.

## 2. Main results suitable for presentation

**Robust velocity estimation transfers across the three recordings.** Vector
RMSE is \(\sqrt{N^{-1}\sum\|\hat v-v_{ref}\|^2}\), in radar axes at the radar
origin. Each row uses a common supported scan mask for all methods; no fitted
scale or time shift. RANSAC entries below use seed 0.

| Recording | Common scans | OLS/WLS | Cauchy | Welsch | RANSAC |
| --- | --- | --- | --- | --- | --- |
| `20231208` | 2505 | 0.61084 | 0.07571 | 0.07550 | 0.08385 |
| `20240113` | 3841 | 0.61409 | 0.07658 | 0.11752 | 0.08190 |
| `20231213` | 2076 | 0.68383 | 0.06650 | 0.06653 | 0.07332 |

All values are m/s. Pilot ten-seed RANSAC RMSE is 0.083809 ± 0.000298 m/s
(sample SD across seeds, not a confidence interval). Welsch's January fit
converges yet has a large tail failure; its near-best pilot RMSE does not
establish universal superiority. Robust velocity improvements also need not
produce comparable horizontal trajectory gains: the original pilot OLS/Cauchy
horizontal trajectory RMSE was 0.696/0.690 m.

Sources: [pilot seed 0](../results/20261116-snail-velocity-reference-10seeds/seed-00/metrics.json),
[ten-seed summary](../results/20261116-snail-velocity-reference-10seeds/summary.json),
[January](../results/20261116-validation-20240113-velocity-01/metrics.json),
[rain/night](../results/20261116-heldout-20231213-velocity-01/metrics.json),
[original trajectory comparison](../results/20261116-snail-trajectory-01/metrics.json).

**Fusion has a measurable local/global tradeoff.** The following matched revised-
initialization cases use IMU-origin trajectories, one rigid SE(3) ATE alignment
without scale, and 1 s translation RPE with starts every second. Comparisons are
within each recording; rain/night uses a post-test initialization revision.

| Recording | Radar–gyro ATE | Default ESKF ATE | ESKF x10 ATE | Radar–gyro RPE 1 s | ESKF x10 RPE 1 s |
| --- | --- | --- | --- | --- | --- |
| `20231208` | 0.9467 | 2.7471 | 0.8381 | 0.06585 | 0.08656 |
| `20240113` | 1.6337 | 4.1272 | 0.5043 | 0.06527 | 0.15862 |
| `20231213` (post-test) | 0.6844 | 1.9987 | 0.3948 | 0.05430 | 0.06579 |

All values are metres. “x10” multiplies all four process-noise densities;
variances increase by 100. It is a development comparator, not an identified
physical noise model. Stop-bias refresh is mixed (pilot ATE 0.9467→0.9611 m;
January 1.6337→1.5861 m); combined ESKF stop updates worsen the x10 case in both
development recordings. These negative results should remain visible.

**Inertial propagation helps during long injected radar outages.** Local 5 s
displacement error, without fitted local alignment:

| Recording / moving location | Held radar–gyro | ESKF x10 |
| --- | --- | --- |
| `20231208` / first | 6.872 | 0.326 |
| `20231208` / second | 3.102 | 0.964 |
| `20240113` / first | 3.435 | 0.307 |
| `20240113` / second | 1.039 | 0.957 |

Metres; two input-selected motion locations per development recording. Baseline
holds use a declared 6 s **stress-only** age cap and violate its nominal 0.6 s
limit. Recovery remains mixed. A simple inertial-coasting comparator is still
missing, so this does not isolate the benefit of full ESKF state adaptation.

Sources for matched trajectory/outage tables:
[pilot](../results/20261116-baseline-study-pilot-01/report.json),
[January](../results/20261116-baseline-study-january-01/report.json),
[post-test rain/night](../results/20261116-posttest-20231213-first-stop-01/report.json).

**Vertical drift has sequence-dependent contributors.** Evaluation-only oracle
endpoint z errors expose cancellation between velocity and relative attitude:

| Recording | Baseline | Reference orientation only | Reference velocity only |
| --- | --- | --- | --- |
| `20231208` | +2.975 | +2.788 | +0.145 |
| `20240113` | -4.038 | +1.107 | -5.123 |
| `20231213` (post-test) | -2.476 | +1.887 | -4.353 |

Metres, IMU origin and initial-pose alignment. Radar velocity dominates the pilot
contrast; relative gyro tilt contributes more on the other recordings and is
partly cancelled by radar error. These controls do not uniquely identify sensor
faults. Weak LOS geometry is nearly vertical, but actual vertical velocity RMSE
is comparable to lateral RMSE. Small frozen frame/time fits improve short angular
increments without removing drift. Future-stop bias interpolation is noncausal,
helps January and worsens the pilot; it is an explanatory control only.
Sources: [drift diagnosis](../results/20261116-vertical-drift-diagnosis-03/report.json),
[calibration study, common lidar-origin metrics](../results/20261116-gyro-calibration-03/report.json).

## 3. Figures and quantitative comparisons

Six current PNGs were visually reviewed. They are useful diagnostic sources;
dense panels, small legends and overlapping controls need redesign for projection.

| Priority / figure | Existing material | Communication requirement |
| --- | --- | --- |
| Essential: frames, LOS and lever arm | Equations and `velocity.py` / `eskf.py` | New vector schematic; show static-scene assumption and velocity origin explicitly |
| Essential: robust velocity and tails | [Pilot component errors](../results/20261116-snail-velocity-reference-10seeds/seed-00/velocity_errors.png); three velocity CSVs | Per-sequence RMSE plus error ECDF/inset; expose Welsch January tail, retain full-range view |
| Essential: global versus local accuracy | [January comparison](../results/20261116-baseline-study-january-01/comparison.png); matched reports/NPZ | Separate ATE/RPE plot and equal-aspect XY/height trajectories; display protocol status |
| Essential: outage and recovery | Same comparison and saved dropout metrics | Pair methods at each location; distinguish outage from next-5-s recovery and flag nominal age violations |
| Essential: vertical-error diagnosis | [Oracle comparison](../results/20261116-vertical-drift-diagnosis-03/oracle_comparison.png) | Split nine panels into readable figures; label every oracle and secondary-gyro control |
| Supporting: calibration/bias | [Lag profiles](../results/20261116-gyro-calibration-03/calibration_profiles.png), [trajectory transfer](../results/20261116-gyro-calibration-03/trajectory_transfer.png), [endpoints](../results/20261116-gyro-calibration-03/vertical_endpoints.png) | Separate frozen correction from noncausal future-stop control; retain common lidar-origin label |
| Supporting: uncertainty and initialization | Transfer covariance NPZ/reports; [frozen failure](../results/20261116-heldout-20231213-protocol-01/frozen_failure.txt) | Coverage/calibration plot, innovation correlation and a start-window timeline; mark failed and revised protocols |

Reuse original numerical outputs and plotting functions; no data copies or new
visualization pipeline are needed now. Future figures should carry sequence,
units, evaluation interval, alignment and origin, and identify all privileged
information. Do not clip tails, flatten height, fit scale or independently align
route fragments to improve appearance.

## 4. Missing information and scientific uncertainties

- **Fresh validation:** the rain/night fixed-start protocol correctly rejected
  motion in its 5–10 s window. The first-certified-window revision began at
  5.0439 s and requires untouched validation. Longer reserved SNAIL routes and
  NTU `loop2`/`loop3` sensor recordings are absent; available TLS references alone
  do not establish their usable coverage. No cross-platform result is validated.
- **Stochastic/physical model:** frozen covariance has descriptive nominal-95%
  coverage of 96.59%/97.93% on January/rain, yet errors remain biased/correlated
  and vertical uncertainty conservative. Bearing-std export units, process noise,
  gyro stability, synchronization and reference phase need further QA. Standstill
  cannot separately identify transverse accelerometer bias and tilt.
- **Reference and sampling limits:** TLS references are lidar/LIO-derived, not
  perfect independent truth; forward/backward deviations are consistency measures.
  ARS548 gaps, effective IMU rates, secondary-IMU duplicates and ZED gaps preclude
  nominal-rate assumptions or silent sensor substitution. Runtime evidence mixes
  per-fit timings and whole-study costs; no matched deployment benchmark exists.
  The planned 100/500 m distance-based drift metrics and temporally blocked
  uncertainty summaries are absent from the principal reports; repeated-seed
  variation is established on the pilot only.
- **Historical material:** the Russian HTML's substantive body is in
  `../Радарная одометрия_ два датасета_files/a_002_QCLp.html`, with embedded PNGs.
  It concerns handheld SNAIL/Oculii enhanced and NTU handcart `cp`, distinct
  references and speed-MAE/vector metrics, and unrecovered S1/S2/N1/N2 notebooks.
  Scale/ML/reference-cleaning claims remain unverified; its plots cannot support
  current automotive accuracy claims. Reuse explanatory concepts only after review.
- **Documentation inconsistencies:** earlier specification subsections still say
  Doppler sign, ESKF, independent covariance transfer or test sensors are pending,
  despite later completed studies. Pilot 0.998 m ATE belongs to the original
  initializer; 0.9467 m uses revised initialization. Gyro-calibration metrics use
  the lidar origin rather than the earlier IMU origin. Saved velocity reports
  can say `revision: HEAD` although Git has no commits; cite retained source
  snapshots/hashes, not that placeholder as a revision. January's old generic
  “development pilot” purpose string also does not encode its actual transfer role.

Requests for the research agent: validate the revised initializer on fresh inputs;
investigate gyro/tilt and reference timing with observable, finite-uncertainty
models; add an inertial-coasting outage control if comparing fusion complexity;
consolidate stale specification status and invalid Git-revision fallback. No
research fixes, experiments or acquisition were performed by this assessment.

## 5. Proposed narrative

1. Automotive radar offers direct radial velocity; the research question is how
   much navigation accuracy that information supports with raw inertial sensing.
2. Derive LOS projection, sign, rigid extrinsics and rotational lever arm before
   introducing OLS, WLS and robust outlier handling.
3. Show transferred velocity gains and Welsch's tail failure; distinguish scan
   accuracy, calibrated uncertainty and integrated trajectory quality.
4. Establish radar–gyro as the interpretable baseline; show why tilt/heading and
   correlated velocity errors accumulate despite small framewise RMSE.
5. Compare ESKF fairly: default negative result, x10 local/global tradeoff and
   a concrete long-outage benefit, with operational age limits disclosed.
6. Use oracle and offline controls to explain competing drift contributions;
   expose initialization failure and avoid promoting diagnoses to deployed fixes.
7. Conclude with bounded evidence and the next validation gate. Tight fusion,
   smoothing and constraints enter only as conditional responses to diagnosed limits.

The theoretical motivation and research results should be separate from
literature benchmarks. [BRIO](https://arxiv.org/abs/2408.05764v1) motivates robust
Doppler factors/IMU preintegration and optional barometry, but is a multicopter
system. [Temporal-delay RIO](https://arxiv.org/html/2503.02509v1) motivates checking
timing without proving a clock fault here. [Gaussian RIO](https://arxiv.org/html/2412.13639v5)
adds scan matching and uses different evaluation/information; its published
numbers are not a matched baseline. See [reading notes](references/README.md).

## 6. Document-generation workflow

Use the installed LaTeX/Beamer + Matplotlib + BibTeX workflow documented in
[README](README.md). Preserve editable source and verified PDF for each future
commission; render and visually inspect every page. Start with the evidence
checker and source freeze, then the audience-specific outline. No new dependency,
custom theme, full deliverable or empty directory scaffold is needed now.
