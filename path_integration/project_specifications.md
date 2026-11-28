# Radar–inertial odometry: research specification

Last updated: 2026-11-28. This document is authoritative for current scope,
sensor conventions, experimental protocol, and validation status. `goal.md` is
the original statement of intent; `diary.md` records significant changes.

## Objective and research questions

Reconstruct automotive velocity, orientation, and metric trajectory from FMCW
radar detections and raw IMU measurements, without GNSS, lidar, or camera inputs
during inference. **MSC-RAD4R Urban A0 is the primary development recording**
(user decision, 2026-11-16). Existing SNAIL automotive recordings are secondary
regression/transfer benchmarks; NTU acquisition is deferred. Establish when fusion
improves on simple physical baselines,
with accuracy, failure rate, uncertainty, and computational cost considered
together. A rigorously established negative result is a successful outcome.

Primary questions:

1. When do WLS, RANSAC, and robust M-estimation improve Doppler ego-velocity
   over OLS, especially during dynamic traffic and poor observation geometry?
2. What limits radar/gyro trajectory reconstruction: velocity bias, heading
   drift, timing, lever arms, or reference error?
3. How can raw-IMU tilt aiding, bias validation and physically justified automotive
   constraints improve radar–gyro accuracy and radar-loss robustness?

The completed deliverable is a reproducible radar-plus-raw-IMU baseline,
controlled comparisons and documented negative transfer results. No general
improvement over the original radar–gyro control is established.
**ESKF work is deferred by user decision (2026-11-16)**, including further tuning,
repair experiments and new comparison sweeps. Its implemented code, tests, frozen
configurations and existing results remain reproducibility assets. Tightly coupled
filtering, multi-radar fusion and learned weighting are outside the active queue.
User-authorized fixed-attitude offline velocity smoothing is a bounded evaluated
experiment, distinct from full radar/IMU state smoothing or factor graphs. No mapping or loop closure is currently planned.

## Current state and milestones

### Endpoint-priority MSC model (2026-11-18)

The preferred model is the lean endpoint recipe in
results/20261118-msc-endpoint-model-01/findings.md. Use the same physical
IMU-origin projection, initial gravity estimate, prior or stop gyro bias, and
bounded Doppler recovery. Stop updates correct gyro offset only. Maintain radar
confidence from geometry and recovery, choose spatial support between the
original Cauchy result and the smoothed-prior Cauchy reseed, then apply fixed
moderate quadratic velocity smoothing (0.3 s) and linear-velocity integration.
The active recipe omits accelerometer-based confidence, the far/RANSAC seeds,
the experimental temporal path search, the stop tilt reset, and robust IRLS
in the final smoother. Robust seed smoothing remains.

Same-clock endpoint/RMS (m): Urban 4.255/2.595; Loop A0 7.605/13.027;
Loop B0 14.986/10.092. Endpoint ratios are 0.523%, 0.301%, and 0.703%.
The preceding Loop A0 model gives 10.558/9.679 m. Prefer the 28% endpoint
gain under the user-specified endpoint-first ranking. Removing gyro correction
worsens all endpoints. Removing spatial selection or all recovery fails on
Loop A0, and removing radar confidence regresses B0. Its 33.68 s startup delay
remains part of the scoring protocol. Reproduce with the lean flags in README
and the matched archived recovery and initialization inputs.

### MSC nominal field-of-view ablation (2026-11-19)

The Oculii Eagle nominal 113° × 45° coverage defines a symmetric native
bearing crop. Relative to all-point endpoint model results, the matched
±56.5° azimuth and ±22.5° elevation refit gives horizontal endpoint/RMS
4.77/2.48 m on Urban A0, 6.54/12.20 m on Loop A0 and 17.58/12.35 m on
Loop B0. The tighter ±45° azimuth crop gives 4.47/2.35, 6.71/11.90 and
16.84/12.32 m. Both crops retain full trajectory coverage and worsen
median inlier ray conditioning. The nominal crop lowers 1 s increment
RMS on all three. Keep the all-point recipe for shared endpoint-first
ranking. See results/20261119-msc-fov-01/findings.md.

### Fixed-lag streaming replay

For the bounded-memory replay use 4 Hz updates, 8 s past radar history and
3 s look-ahead for Cauchy reseeding, then 1 s final look-ahead. Retain
0.25 s explicitly in the final stage and condense older quadratic terms
into one information weight and 3-vector. Commit knots once and integrate
with the previous committed velocity and current pose only. The measured
buffer span is at most 11.46 s (170 radar records), with scheduled commit
delay at most 4.25 s. The bench timing covers rolling reseeding and final
smoothing on supplied per-scan cascade and causal gyro inputs.

Compared with the batch endpoint model, rolling endpoint/RMS (m) is
4.257/2.637 Urban, 5.545/12.387 Loop A0, and 15.568/9.961 Loop B0. Both
metrics pass the 5% per-recording degradation guard, including the common
last committed prefixes before explicit end-of-stream flush. Truncated-input
replay produced identical committed output. Loop A0 is sensitive to reseed
look-ahead: with the same offline mode choices, the short final smoother
passes. A 9.60 s peak memory option also passes with 5.25 s scheduled delay.
The selected setting is the shortest tested shared pass. Batch remains
the comparison control. See results/20261118-msc-fixed-lag-selected-01/
findings.md and README; no embedded timing or fresh-drive result is claimed.

### Accelerometer dependency and reseed ablation (2026-11-19)

The selected MSC estimator uses raw specific force to establish gravity at
startup. It transports force with gyro increments and subtracts the change
in radar-derived IMU-origin velocity over the five-second window. During
motion, radar supplies translation and gyro propagates SO(3). There is no
accelerometer translation, continuous tilt feedback or stop tilt reset.
The stored full gyro offset is a gyro mean. The original detector also
checks accelerometer magnitude and block scatter before accepting that mean.

On the same three fixed-lag replays, retaining only radar and gyro stop
checks reproduced every window decision and the Loop A0 bias and activation
exactly. Urban and B0 still confirmed no stop. Replacing the startup gravity
direction with nominal radar up failed the existing 5% horizontal
endpoint/RMS screen on Urban and Loop A0. Loop A0 endpoint rose 5.54 to
13.56 m. B0 horizontal scores improved but height RMS rose 41.34 to 88.24 m.
Rotating the alternative paths back by the paired initial attitudes leaves
at most 24 micrometres of path difference. The error changes primarily come
from how the fixed local path is projected onto the physical horizontal.
Keep the startup gravity estimate. Extending the radar–gyro-only stop
decision to deployment requires independent stops and slow-motion cases.

Replacing robust seed smoothing with quadratic smoothing sped up the seed
stage but raised the Loop A0 endpoint from 5.54 to 67.88 m and reduced
accepted Doppler mode replacements from 221 to 130. Keep robust reseeding.
The final smoother already has a quadratic objective. Matched scores, timing
and reproduction are in `results/20261119-msc-accelerometer-01/findings.md`.

### Recovery solver timing (2026-11-19)

On all 105 Loop A0/B0 scans that entered the cascade's LAD fallback,
explicit HiGHS interior point preserved every acceptance and cascade label.
The maximum selected velocity difference was 4.3e-13 m/s. P95 total
compute on those scans fell from 1.54 to 0.79 s on A0 and from 2.02 to
0.93 s on B0. Use `--l1-solver highs-ipm` to request the faster backend in
the MSC recovery runner. It is opt-in for development. A matched rolling
rerun on A0 agreed within 7e-14 m, with identical mode replacement totals.
All B0 LAD calls preceded its delayed startup. The fallback tail still
exceeds the 250 ms rolling period, and the reported rolling replay begins
from completed scan fits. See
`results/20261119-msc-recovery-solver-01/findings.md`.

### Go-RIO horizontal benchmark (2026-11-19)

Built public Go-RIO revision `ed459ee` and replayed the installed radar
and IMU exports for Urban A0, Loop A0 and Loop B0 with the upstream
extrinsics and loop closure disabled. Scored all trajectories at shared RTK
fixes within their common time interval, with yaw fitted from the first
two seconds. Go-RIO XY RMS was 4.22/49.75/32.73 m and the local
accelerometer-initialized control scored 2.62/12.23/9.40 m. Best-fit
planar XY RMS was 2.35/38.93/10.25 m versus 1.73/2.87/4.43 m.
Loop A0's long keyframe gaps coincide with stops or near-stops. Excluding
those fixes preserves the ranking. The scores apply to the pinned public
revision on matched local exports. B0 retains the control's delayed
startup. See `results/20261119-msc-go-rio-01/findings.md`.


### MSC competitor horizontal benchmark (2026-11-24)

Replayed EFEAR-4D, DeRO, EKF-RIO and the 4DRadarSLAM APD-GICP front end
on Urban A0, Loop A0 and Loop B0. Scored these methods, archived Go-RIO
and all three local variants on common native RTK fixes. Initial-yaw XY
RMSE (m), Urban / Loop A0 / Loop B0: EFEAR-4D 19.76 / 57.24 / 81.70,
DeRO 11.54 / 246.94 / 31.53, 4DRadarSLAM 29.56 / 224.20 / 180.94.
EKF-RIO diverged under sustained radar innovation rejection with the
tested moving-start configuration. The local variants had lower initial-yaw
and fitted planar RMS on all three shared intervals. These are measured
local replays. Revisions, initialization, coverage, normalized metrics and
independent verification are in `results/msc-competitor-replays/findings.md`.

### Fixed moderate smoothing and horizontal accuracy by motion regime

This historical comparison uses fixed moderate Huber smoothing with
tau 0.3 s and the previous confidence and stop tilt settings.

The fixed-smoothing RTK chord decomposition in
`results/20261118-msc-turn-errors-02/findings.md` finds higher one-second
errors on turns in every recording. Straight/turn local XY RMS is
0.169/0.409 m on Urban, 0.265/0.613 m on Loop A0, and 0.164/0.521 m on
Loop B0. The turn component is mainly cross-track. Straight sections dominate
net endpoint drift in each drive, while the turn contributions are smaller
and partly cancel. The Loop A0 258–268 s speed-error interval consists of
straight windows. Keep local turn displacement and net straight drift
separate when diagnosing the estimator. This analysis uses the saved
calibrations and original time/yaw gauges. No sensor attribution is inferred
from the geometry labels alone.

### Steering-motion diagnostics and soft turn aiding

On the three fixed-moderate MSC trajectories, common-support ±50/100 ms
radar clock shifts do not improve 0.5 s radar–IMU turn delta-v consistency
over the zero-offset control. Symmetric short-window accelerometer transport
has negligible benefit over the matched radar-only neighbor average.
A soft lateral-velocity proxy using projected radar forward reduces one-second
turn cross-track RMS 0.378→0.318 m Urban, 0.572→0.528 m Loop A0, and
0.455→0.405 m Loop B0. The tentative coupled forward-speed condition
a_y ~ yaw_rate * v_forward fails the global/endpoint guards in Urban.
The nominal lateral-only test passes the guards but ±1 m origin or ±3 deg
axis probes can erase gains. Calibrated chassis/axle and antenna geometry
remain unavailable. Keep the IMU-origin fixed-moderate control and hold the
lateral-only proxy as a development candidate pending independent geometry
and held-out validation. See `results/20261118-msc-turn-aiding-02/findings.md`
and `configs/msc_turn_aiding.json`.

### Gyro calibration variants and earlier Urban control

Both variants use offline spatial-support Doppler selection with the fixed
moderate smoothing default above and confidence weights described below. They differ in where the
gyro offset comes from and when it becomes available.

| Variant | Calibration and activation | Current use |
|---|---|---|
| Precalibrated gyro | Load a fixed gyro offset estimated before the target recording. For Urban A0, use the full three-axis mean from Loop A0's first confirmed stop, expressed in raw IMU axes. Apply it at Urban startup and use Urban's own startup attitude and extrinsics. | Preferred model for Urban A0. The canonical result is the `loop_full` case of the transfer replay. |
| Stop-based gyro and tilt | Estimate the gyro offset and tilt from the target recording's first confirmed 10 s stop. Apply the correction at confirmation and freeze the estimate for the rest of the recording. Use the startup estimate until confirmation or throughout a recording without a qualifying stop. | Separate variant, evaluated on Loop A0. On Urban A0 it follows the zero-offset control because no stop was confirmed. |

The precalibrated model improved Urban XY RMS from 3.435 to 2.595 m, horizontal
endpoint error from 6.598 to 4.255 m, 1 s XY displacement RMS from 0.2811 to
0.2524 m, and height RMS from 8.317 to 6.592 m. Signed vertical endpoint error
worsened from −2.021 to −3.556 m. The Loop gravity-transverse offset alone gave
XY RMS 3.494 m and height RMS 6.592 m. All cases share the scoring interval
of 95.182 s and the fixed scoring yaw.

The Urban preference is based on horizontal accuracy, with the height RMS
improvement and vertical endpoint regression reported separately. Direct
transfer assumes equivalent raw IMU axes. Sensor identity and cross-session
bias stability remain unverified, so the fixed offset is scoped to this tested
Urban replay. Preserve the zero-offset pipeline as the regression control.
The two variants are evaluated independently. Combining a prior offset with
later stop updates would be a separate experiment.

Reproduce the precalibrated Urban result with
`scripts/evaluate_msc_bias_transfer.py`. The exact inputs, bias vector,
matched metrics and saved trajectories are in
`results/20261117-msc-bias-transfer-urban-01/`. The stop-based protocol and
entry point are documented below.

### Loop B0 smoothing transfer and startup failure (2026-11-18)

Road Loop B0 is installed and scored. Native subset: 3,687 radar scans plus
seven navigation/calibration text exports, 628.6 MiB, checksum-verified.
See `results/20261118-msc-loop-b0-validation-01/findings.md` and
`configs/msc_loop_b0_validation.json`. Urban D0 and Urban A1 remain
unscored backup candidates.

Frozen five-second startup rejects at original scan 1 (Cauchy fails to
converge in 200 iterations). A separately labeled delayed-start diagnostic
accepts the earliest five-second all-original-fit window with the same
gravity gates at 33.68 s (scans 429–505). Results cover 211.49 s and
2,131.89 m post-start only. Cascade maintains continuous support after
startup. No stop qualified, so stop-based calibration follows zero offset
exactly. Precalibration uses the earlier Loop A0 offset and B0's own startup
attitude. Supplied extrinsics match exactly; physical IMU identity and bias
stability are unverified. Comparison settings were frozen for the full
diagnostic replay, following the startup amendment tested on a short prefix.

With the prior gyro offset, raw/fixed moderate/adaptive smoothing give
XY RMS 10.41/10.09/9.41 m and endpoint 15.90/14.99/13.41 m.
Normalized XY RMS is 0.488/0.473/0.441%; normalized endpoint is
0.746/0.703/0.629%. Adaptive improves whole-track error but fixed moderate
improves 10 s and right-turn displacement (1.43 m and 0.493 m vs
adaptive's 1.51 m and 0.522 m). Raw and fixed moderate are nearly tied
at 1 s. A universal fixed or adaptive smoothing preference is unsupported.
The Loop A0-specific preference remains scoped to its validated failure window.
Nine saved metric sets independently reproduced; 145 tests, lint, format and
build passed. A recording with a confirmed stop is still needed to validate
the stop-based branch beyond Loop A0.

### Horizontal follow-up and preferred Loop smoothing

The replay in `results/20261117-msc-horizontal-followup-03/` isolates the
258–268 s Loop failure to excessive adaptive smoothing of largely accurate
selected radar data. All 133 raw selected knots in the window agree within
1 m/s of the RTK chord proxy, and choosing the closest available mode with
RTK or replaying the existing IMU transition gives the original choices.
Inherited confidence is at its 0.05 floor for 95.5% of those knots. Adaptive
regularization suppresses the acceleration peak.

Use fixed moderate smoothing (0.3 s with the original measurement confidence)
as the preferred Loop development candidate. Its 1 s/10 s XY displacement
errors are 0.254/2.23 m, XY RMS 9.68 m and endpoint 10.56 m (0.418% of
reference length). The previous adaptive control is 0.502/4.32 m, 17.17 m
and 20.93 m respectively. The 258–268 s error falls from 24.57 to 4.80 m.
Height RMS rises from 45.26 to 46.24 m. Keep the previous adaptive replay as
the regression control. Urban already uses an identical smoothing penalty
because its confidence is one throughout. Reproduce with
`scripts/diagnose_msc_horizontal_followup.py`. The saved `loop_fixed_moderate.npz`
uses the same selected modes, sample times and stop-corrected attitude.

Urban's forward-axis error relative to RTK course grows from a median
+0.59 deg on early straights to +1.45 deg on late straights. During left
turns the estimated velocity direction differs from the projected radar
forward axis by a median −3.17 deg. There are no eligible right turns, and
the calibrated chassis reference point and radar latency remain unresolved.
Keep Urban's precalibrated gyro and require independent evidence before
changing yaw/latency or adding a lateral prior. Validate the Loop smoothing
choice on an untouched recording before generalizing it.

### Residual horizontal error in the selected models

The matched fixed-gauge replay in `results/20261117-msc-horizontal-review-02/`
shows different priorities. Urban's moving one-second along/cross displacement
RMS is 0.098/0.231 m. Removing cross-track error with the reference reduces grid
XY RMS from 2.62 to 1.34 m in an evaluation-only decomposition. Diagnose startup
heading, gyro drift, mounting, latency and lateral radar velocity separately
before adopting another correction.

Loop moving along/cross RMS is 0.548/0.269 m. The worst 10 s window (258–268 s
after startup) has 24.57 m displacement error, with 150.79 m estimated travel
versus 175.35 m in the reference. Median moving chord speed ratio is 1.003 across
the full sequence, so a global speed rescaling is a poor match to the observed
failure. Prior Doppler ambiguities motivate a targeted static-support and
velocity-change check in this interval. Use fixed-gauge XY RMS, 1 s and 10 s
displacement error and endpoint/distance for validation, with vertical drift
retained as a secondary diagnostic. The review is reproducible with
`scripts/diagnose_msc_horizontal.py`.

### First-stop gyro-offset and tilt validation (2026-11-17; completed ablation)

Authoritative outputs `results/20261117-msc-stop-{loop,urban}-03/report.json`,
`inference.json`, `verification.json`, `comparison.png`; detailed Loop
`findings.md`. Reproduce with `scripts/evaluate_msc_stop_validation.py` and
`verify_msc_stop_validation.py`; protocol `configs/msc_stop_validation.json`.
The spatial-support/quality-adaptive control below remains unchanged. Stop
correction is a validated development ablation, not an automatically promoted
replacement or a final height solution. ESKF remains deferred.

Detection uses causal native cascade body velocities (not offline smoothed
velocities), raw IMU, 2-s nonoverlapping windows and 10-s confirmation, explicit
coverage/gap/speed/stability guards. Fit first confirmed 10 s only; no GNSS/AHRS
or reference inputs, no refitting on later stops. Engineering radar covariance
is 0.1 m/s isotropic, not an empirically certified noise model. Loop fit is
30..40 s after original startup; correction activates at first subsequent IMU
sample (+0.0101 s). Full mean gyro offset is
[0.00010256,0.00097911,0.00015028] rad/s. Gravity-observable transverse projection
is also tested; full offset requires actual zero angular rate, especially for
yaw. Gyro block-mean covariance includes 0.00005 rad/s floors. Covariance-aware
shortest tilt correction uses 5-deg prior and 0.2 m/s² latent transverse accel
bias, 0.02 m/s² mean-force floor, gain 0.94763 (observation std 1.175deg), 10-deg
rejection guard. These are engineering uncertainty assumptions, not calibrated
confidence. Roll/pitch are aided; gravity does not supply independent yaw truth.

All selected native radar modes and original confidence are frozen. Reproject
using corrected SO(3) attitude and corrected gyro in lever-arm term, then apply
unchanged offline velocity smoother. Attitude before activation is bitwise
unchanged; smoothing may revise earlier positions, so the whole estimator is
still offline. Full scored interval, initial gauge and fixed scoring yaw remain
matched. Full Loop results (XY RMS / 1-s XY increment / height RMS, metres):

| Variant | XY RMS | 1-s XY | Height RMS |
|---|---:|---:|---:|
| Unchanged control | 26.169 | 0.636 | 72.016 |
| Transverse offset only | 29.949 | 0.671 | 55.727 |
| Full offset only | 21.973 | 0.512 | 55.776 |
| Transverse offset + covariance tilt | 26.241 | 0.670 | 45.200 |
| Full offset + covariance tilt | 17.171 | 0.502 | 45.258 |
| Transverse offset + unit-gain tilt | 26.060 | 0.670 | 44.760 |

Independent later stop (224..244s, no refit): gravity-direction drift improves
0.945deg -> 0.066deg transverse / 0.064deg full; absolute gravity disagreement
with covariance tilt is about 0.70deg. Prespecified drift guards (<0.3deg and
<30% control) pass. All corrected variants except transverse-only pass the
<=10% XY/global and 1-s local regression guards. First-stop held-out 54s drift
2.993deg -> 0.146deg. Unit-gain tilt gives slightly better integrated height
but worse later absolute gravity agreement (0.98deg); no gain sweep justified.
Urban has no qualifying stop: all six paths are exactly control (XY3.435m,
local0.281m,height8.317m); this tests fallback, not transfer of learned offset.

Accelerometer comparison uses exact integration of piecewise-linear world
acceleration, gravity removed, no GT fitting. Shared Loop interval starts at
activation with h=0 and stationary vz=0, about299s; causal-radar vz sensitivity
also retained. Full-offset + covariance tilt: radar height RMSE63.92m,
endpoint+132.38m; raw accel RMSE110.87m,endpoint-254.71m; effective radial-offset
corrected accel RMSE62.84m,endpoint+132.73m. These post-stop errors must not be
mixed with full-interval radar endpoint+109.87m. Effective radial correction
(norm(mean force)-g)u is approximately -0.00864 m/s² along force; it conflates
local gravity, scale and bias and does not identify a full accelerometer bias.
Similar corrected radar/IMU endpoints do not validate height: both use the same
attitude and stop initialization. One-second RTK height chords are only a noisy
vertical-velocity evaluation proxy; corrected full-offset radar/accel RMSE
0.780/0.543m/s, both mean error about+0.44m/s.

Urban radar/accel height RMSE8.32/24.05m (original bootstrap vz=-0.5944m/s);
unverified zero-vz sensitivity gives9.43m. Moving-start initial velocity is a
major confounder; no stationarity or radial calibration is inferred there.
Do not replace radar height with uncorrected accelerometer double integration.

Separate local-gravity diagnostic `scripts/diagnose_msc_local_gravity.py`:
reference location is used AFTER inference only for this evaluation sensitivity,
not an odometry input. WGS84 normal gravity at Loop latitude36.41669deg and
reported altitude61.357m is9.798360m/s², versus stopped force norm9.798014m/s².
Most of the -0.008636m/s² mismatch with standard9.80665 is consistent with the
regional gravity value, not proven accelerometer bias (remaining difference
-0.000346m/s²; gravity anomaly/altitude datum/scale/tilt confounded).
[Formula and height expansion](https://stcorp.github.io/harp/doc/html/algorithms/derivations/gravity.html).
Replacing gravity only in saved raw acceleration integrals yields full-offset+tilt
Loop heightRMSE55.96m/endpoint+117.31m and Urban9.71m/-8.21m with original vz.
These privileged-location diagnostics do not alter frozen paths. Before further
inertial comparisons, declare regional gravity metadata or an effective-gravity
model; standard9.80665 must not be interpreted as measured local gravity.

145 tests, Ruff formatting/lint and build pass; independent rotation-increment,
native projection, 12 smoother/path and exact acceleration-polynomial replays
pass. Fit replay with no data after activation is identical. All 12 radar paths
are bitwise identical across initial/final full runs. CPU runs ~9.6s Loop/~1.8s
Urban; disk106GiB free. No raw data/config controls changed, no downloads.

Next: retain both observable-transverse and zero-angular-rate full variants,
freeze this protocol before transfer to a recording with independent stops.
Residual height error requires separate elevation/vertical-velocity and
attitude-stability attribution; these results establish an IMU offset/tilt
contribution, not sole radar or IMU fault. Repeated stop updates and height
fusion are separate future experiments, not completed here.


### Discrepancy and stop-stability review (2026-11-17; estimator unchanged)

Read-only findings `results/20261117-msc-discrepancy-review-06/findings.md`;
reproducible `scripts/diagnose_msc_discrepancies.py`. Current model below unchanged.
Horizontal endpoint/XY distance: Loop24.926/2523.172m=0.988%,Urban6.598/813.595m=
0.811%. Trajectory XY RMS/distance differs1.037% vs0.422%;3D endpoint ratios
6.318% vs0.848%. Endpoint similarity hides Loop's12% local error at255..270s
and partial along/cross error cancellation. A single endpoint has a norm,not RMS.

Pre-cascade5s prefix and cascade prefix are bitwise identical. On common188.529s
moving-start prefix,old5s ENU endpoint error(+73.39,-22.91)m versus current
(+21.19,-2.44)m; same quadrant,changed components. Old20s bootstrap differs by a
constant initial3D rotation: intrinsic paths match within6.1e-12m after undoing it.
Old >=40s stop-start yaw gauge was unobservable. Do not compare old prefix
endpoints/plot gauges directly with full-current endpoints.

NEW inertial evidence:42 radar/IMU-selected stationary windows,RTK confirmed
<0.009m/s,show world gravity-direction disagreement2.35..5.85deg. During30..94s
stop,raw body-force direction changes0.00354deg but propagated world direction
3.578deg; transverse mean gyro0.001013rad/s. Later224..244s gives0.01058deg versus
0.94469deg and0.000934rad/s. This supports an unmodelled gyro offset/gyro–accel
inconsistency; not a certified bias or sole-fault attribution. Zero-bias gyro
model is still unchanged. Urban has no comparable stop windows.

Loop height change decomposes96.89m effective radar-y +60.68m horizontal-axis
orientation projection -0.14m lever,versus-0.20m reference height. Decomposition
is frame/model dependent,not sensor-fault separation. Constant initial rotation
alone cannot fix3D drift: endpoint displacement norms differ123.84m.
142 tests,lint/format/build pass; exact kinematic closure/old-prefix regressions.

This historical review applied no correction. The subsequent first-stop
validation is documented above; elevation/vertical velocity and mounting
attribution remain open. No calibration is inferred from trajectory agreement.

### Shared offline radar velocity pipeline: competing Doppler modes (2026-11-17)

User-authorized multihypothesis study completed. Findings:
`results/20261117-msc-hypothesis-loop-01/findings.md`; Urban guard in
`results/20261117-msc-hypothesis-urban-01`. Protocol
`configs/msc_doppler_hypotheses.json`, runners
`evaluate_msc_doppler_hypotheses.py`, `verify_msc_doppler_hypotheses.py`.

The shared one-pass selector uses the previous quality_adaptive velocity as a seed;
refit full-cloud Cauchy from alternative seeds in reliability-selected weak
contexts; choose spatially distributed support; rerun unchanged quality_adaptive
smoother with original confidence.646 Loop frames examined,225 with distinct
converged/admissible modes. All221 selected alternatives are temporal-prior seeded.
RANSAC/far seeds add no selected improvement. Both old/new solutions in all221
changed frames have small gradient and positive Hessian: genuine Cauchy local
minima, not just loose convergence. Distinct support groups observed; moving-
object contamination plausible but semantic identity unproved.

Selection: fixed0.5m/s support band,mean inlier fraction over occupied10deg/10m
azimuth/range tiles (>=10 points),geometry/speed guards; Cauchy0.25m/s,1000-step
cap,tolerance1e-7. Data-only contexts from previous confidence plus0.5s; cap800
frames. Frozen gyro/startup/extrinsics,nominal timestamp weights/confidence/scoring
and original0.8s bracket limit. No reference during inference or threshold tuning.
Urban has no target flags and stays exactly unchanged. Both datasets consumed.

Loop control->spatial: XY RMS32.511->26.169m,1-s XY0.741->0.636m,endpoint
38.736->24.926m,XY yaw ATE15.612->10.829m. Urban3.435m/0.281m/6.598m unchanged.
Minimum full Cauchy cost gives26.627m RMS;28 preferred alternatives have higher
cost but better distributed support. Temporal finite-state selector is identical
to spatial alone; no additional benefit,so not selected for added complexity.

Main blocks improve5.748->1.879m and38.061->29.591m displacement error; remaining
error still substantial. Vertical RMS worsens69.236->72.016m; attitude unchanged.
No final3D/generalization claim.140 tests,lint/format/build pass;879 raw hypothesis
checks,221 fixed-point checks,8 exact path replays and invalid-candidate poisoning.
No acquisition/ESKF/raw changes; original causal/quality-only controls preserved.

Next: freeze the one-pass spatial selector; untouched-recording validation and
remaining heading/elevation/bias versus Doppler-mode attribution before further
state complexity or confidence promotion. RaDICaL remains paused.

### MSC reliability-weighted reconstruction: previous quality-only offline candidate (2026-11-17)

User success criterion: improve Loop while retaining reasonable Urban metrics.
Implemented/evaluated configs/msc_velocity_bridge.json with8 matched methods;
findings `results/20261117-msc-bridge-loop-01/findings.md`, Urban guard in
`results/20261117-msc-bridge-urban-01`. Separate20-s bridge-cap negative ablation
in `20261117-msc-bridge-long-{loop,urban}-01`. No original causal/baseline changes.

Preferred DEVELOPMENT candidate `quality_adaptive`: downweight finite-confidence
weak static support/geometry, numerical recoveries and robust IMU-detrended
neighbor deviations; use moderate tau0.3s normally, near1s locally with confidence.
Loop390 flags (335 originally converged),10.5% of retained knots downweighted;
Urban0 flags. Rules: residual-band support<0.5/condition>20; +/-1s temporal
neighbors,error>max(1m/s,4*1.4826 radial deviation); recovered scans; confidence
floor0.05,0.5s taper,first10s protected. Engineering weights, not probabilities.
Nominal time weights/Huber/gyro/startup/extrinsics/reference/scoring yaw unchanged.
Reference enters only evaluation; both recordings remain consumed development data.

Loop strong->candidate XY RMS64.180->32.511m,1-s XY increment1.208->0.741m,
endpoint86.667->38.736m,XY yaw ATE33.779->15.612m. Urban equals moderate exactly:
3.435m RMS/0.281m local/6.598m endpoint. Predeclared95%-Loop/110%-Urban guard met.
Numerical convergence is demonstrably insufficient to assign measurement trust.

Two-sided linear/inertial bridges with trusted smoothed endpoints and bounded
inertial curvature tested; constant-world-acceleration offset cancels, not arbitrary
body bias. Short bridges add no material gain;20-s cap also fails to improve the
simpler candidate. Finite V=IMU lateral prior gives32.033m RMS but unverified frame/
point, so not selected for a0.5m aggregate gain. No height clamp or availability
extension. Original0.8s offline long-gap support bound retained.

Important local exception: data-selected189.56..197.97s block error47.15->5.75m,
but255.57..270.23s worsens33.77->38.06m. Loop vertical RMS66.98->69.24m;
attitude/course unchanged. No claim every interval or3D reconstruction improves.
137 tests,lint/format/build pass;32 real masked-poison fit/path replays exact,
original strong/moderate regressions and frozen config hashes preserved.

This quality-only stage is extended by the competing-hypothesis study above.
Keep these results and settings as unchanged controls. Untouched-recording
validation is still required; RaDICaL/ESKF remain paused/deferred.

### MSC adaptive smoothing and inertial consistency: evaluated (2026-11-17)

User resumed MSC work and paused RaDICaL. Primary Urban A0, secondary Loop A0;
ESKF remains deferred. Current findings:
`results/20261117-msc-inertial-urban-03/findings.md`; companion Loop report in
`results/20261117-msc-inertial-loop-03`. Protocol
`configs/msc_inertial_consistency.json`; runners
`evaluate_msc_inertial_consistency.py`, `verify_msc_inertial_consistency.py`.

Implemented exact velocity/double integrals of piecewise-linear world raw-IMU
acceleration, frozen gyro/startup,gravity9.80665,zero bias means. Radar velocities
already corrected to IMU origin. Diagnose e=v_next-v_previous-integral(a_world)
at requested0.1/0.5/1/2s with raw-gap exclusion and exact endpoint interpolation.
Engineering scale includes radar floor,bias,tilt,noise,time allowances; not a
calibrated covariance/NIS. Common correlations/extrinsic uncertainty unresolved.
Threshold from first half; second half is consumed development data, not a new
independent test. Reference never enters inference or threshold selection.

Shortest-horizon injected1m/s jumps detected100% Urban/94.6% Loop, but natural
Loop speed-mismatch proxy flags only4/39 endpoints (>3m/s versus0.5s RTK chord).
Constant world radar velocity bias cancels in endpoint differences. No innovation
rejection/confidence adaptation enabled. Nominal flag rates are not certified
false-positive rates. Longer-horizon residuals include growing bias/tilt errors.

Gap-only offline adaptation: tau0.3s normally,1s across accepted-knot gaps>0.15s,
0.5s taper; unchanged Huber measurement weights,maximum bracket0.8s and original
initialization/scoring yaw. Native moderate/strong controls reproduce within
1e-11m. Urban no-gap nominal adaptive equals moderate (XY RMS3.435m); Loop
89.299->87.281m and1-s XY increment2.184->2.039m. Short masked outages give mixed
local benefits; no universal policy promoted.2s gaps remain unsupported.

Isolated inertial outage-displacement tests use no masked values;0.2/0.5s effects
small/mixed,2s worse than world-velocity hold at all4 sites. No routine inertial
coasting or claimed full recovery.134 tests,lint/format/build pass;42 poisoned
real-data fit/path replays exact. No raw-data/download/ESKF change.

This stage is extended by the reliability-weighted study above. Original
moderate/gap-only controls and diagnostic results remain reproduction assets;
no automatic NIS-style rejection or long inertial coasting is enabled.

### Local RaDICaL/team-cloud audit and organization (2026-11-17)

Local files supplied by the user resolve the previous remote-access blocker.
Audit `results/20261117-radical-local-audit-01/findings.md` and `report.json`.
Both Bartlett/Capon ZIPs derive from `2020-07-24-16-13-46.bag`: all10,030 exported
integer timestamps exactly match all chronological radar bag timestamps; each
has618,871 points. ZIP SHA256 and every member CRC verified,all essential cloud
fields checked. Same recording/two processing methods,not independent sequences.

Original complete bags are in `data/raw/radical/bags/`; original compressed team
exports in `data/processed/radical/2020-07-24-16-13-46/team_exports/`.
`ford_edge_1.bag` is a truncated5-MiB prefix with index offset21.1GB beyond EOF;
retained in `data/raw/unclassified/incomplete/`,not repaired or falsely attributed.
All5 moves are atomic,inode/size/device preserved; no extra large copies/extraction.
User inputs total~93.5 GiB and exceed the historical40-GiB agent acquisition scope;
no silent budget increase or further acquisition. Free space~106 GiB. Large-bag
checksums cover edges/index only,not all payloads; no full-payload validation claim.

July:10,030 radar frames/330.97 s,132,222 gyro,83,151 accel,RGB/aligned depth.
June:9,595 radar frames/316.61 s,RGB/aligned depth but NO IMU topic. July sampled
road images confirm a moving vehicle qualitatively. Gyro and accel use different
optical frame IDs; sample quaternions are zero/invalid,no fused attitude input.
Raw radar lacks a header; exported times are bag recording times. Acquisition
latency/synchronization remains unverified,despite exact source-record matching.

Clouds contain x/y,range/azimuth,Doppler and processing diagnostics,but no measured
vertical component (zero elevation assumed). Require a planar adapter/model;
existing full-rank3D Doppler solver cannot be applied as equivalent data.
Doppler sign/array geometry/left-right/channel calibration are explicitly unverified.
Doppler spacing0.480 m/s,wrapped ambiguity+/-15.36 m/s with no validated alias
resolution.73.028% zero-bin detections is not a semantic motion fraction.
Angle-stage TX compensation is declared; correctness not independently validated.
Radar–IMU and gyro–accel extrinsics,CameraInfo/depth scale and mounting calibration
are absent from the supplied bag topics and cloud metadata.

Neither complete bag nor cloud archive supplies GNSS,odometry,Pose/Path,TF or
motion-capture platform reference. No supplied trajectory ground truth is present;
separate references elsewhere remain unverified. RGB-D-derived odometry could be
an estimated comparison after calibration,not automatically ground truth. July is
promising for planar radar–IMU work after these checks; June lacks IMU for that
pipeline. The import audit made no estimator/accuracy claim; see the later planar
feasibility study below. Source metadata,counts,timing,
three bounded image previews and sampled raw message channels retained.
Audit CLI `scripts/audit_radical_local.py`; no ROS/new dependency or network needed.

### RaDICaL external calibration check (2026-11-17)

Inspected the linked SDK, paper section IV-D and public calibration issues.
Camera–radar image projection calibration exists; this does not establish a
metric radar–IMU rigid transform or lever arm. The paper leaves decomposition
into rotation/translation outside its scope and explicitly identifies ambiguous
vertical translation under its orthographic radar projection. SDK
`CameraRadarCoordinateTransform` is a stub; constants load F/P projection arrays.
Issues #7 and #13 expose unresolved projection/height questions, not author-
validated extrinsics. No numerical radar–IMU transform was adopted.

Firefox user-agent resolves access. Bounded follow-up inspected README/exporter
and exactly1MiB of calibration archive (206 Range; total18.70GiB). Findings:
`results/20261117-radical-calibration-inspection-01/findings.md`. Root code fits
camera-to-radar homogeneous projection using [x,z,1,1], discarding height and
creating duplicated design columns; no unique metric SE(3)/lever arm follows.
Saved D435 P has cancelling columns; do not interpret as translation. Archive
f_matrix.npy is CAMERA INTRINSICS per code, despite its filename. Exporter uses
bag record times with no extrinsic/latency correction. No full archive download.

Only prefix/D435 files inspected; D435i-specific remainder and July mount identity
remain unverified. A30.9GB raw bag blocks further bounded sequential listing.
Do not acquire all18.70GiB solely for ready-made extrinsics. Prefer small
D435i-specific calibration files, camera–IMU extrinsics and mounting measurements;
need units, axes and transform direction verified before calibration adoption.
Source metadata confirms July `d435i/in_car/front`, June `RS_d435/static`; do not
generalize motion to June. No numerical extrinsics adopted or estimator changed.

### RaDICaL planar feasibility: implemented and evaluated (2026-11-17)

User-authorized secondary experiment; MSC remains primary, ESKF deferred.
Report `results/20261117-radical-planar-02/findings.md`, numeric report/NPZ/plots
and matched-path diagnostics; exploratory coherence follow-up in
`results/20261117-radical-coherence-01`. Configurations
`configs/radical_planar_feasibility.json` and `radical_planar_coherence.json`.

Implemented separate2D SVD OLS/Cauchy/RANSAC and trapezoidal segmented integration
in `planar_velocity.py`, runners `evaluate_radical_planar.py` and
`diagnose_radical_planar.py`.2,006 matched frames per method (every5th native
frame,~6Hz) across331s, no reference inputs. Cauchy scale0.480m/s,100 iterations,
RANSAC48 trials/0.600m/s threshold,seed1729+frame; >=8 points/inliers andcondition<=20
are algebraic engineering gates, not physical validity or covariance. Failures
retained. All/near-range-excluded/nonzero-only supports evaluated separately.

All-point Cauchy median speeds Bartlett5.240 vs Capon0.019m/s; paired RMS velocity
discrepancy8.047m/s. Range>=8m does not fix it. Bartlett often explains dominant
zero bins through spurious nominal lateral motion (median|vy|4.867m/s vs|vx|0.827).
Nonzero-only diagnostic gives paired discrepancy0.920m/s and32.51-s common paths
within1.046m RMS, but admission only51.4%/49.7%, occasional huge velocities and
shared RD inputs preclude an accuracy claim. Genuine stops exist: zero bins
cannot universally be discarded or missing detections interpreted as stationary.
Near-wrap Doppler occurs in~10.3% of eligible nonzero detections; aliases unverified.
Full-resolution count:451,949 zero-bin vs166,922 nonzero detections in10,030
frames (73.028% pooled;74.476% unweighted frame mean). Frame median73.016%,
5–95%57.692–93.750%,range43.478–100%;17 all-zero frames. Both exports exactly
match these counts. Exhaustive451,949 zero-bin pair checks also match timestamp,
range/Doppler-bin identities,range,power,noise and power/noise exactly. Angles
differ for92.93% of pairs (median absolute3.5deg,P95=67.5deg), giving median
XY separation1.17m,P95=22.10m. Same RD detections,not identical spatial points;
not proof that each RD cell represents one physical object. Evidence in
`cross_export_identity.json`. Per-frame CSV/NPZ/plot in
`results/20261117-radical-zero-doppler-ratios-01`.

Full-resolution nonzero angular/coherence audit (2026-11-18), reported in
results/20261118-radical-nonzero-01. All 166,922 nonzero ranges and Doppler
values match across exports, but azimuths differ on 85.7% of pairs. Among
frames with at least eight returns, median azimuth span (P05–P95) is
79.3° Bartlett and 76.2° Capon, with substantial points on both sides in
56.4% and 52.4%. Median per-frame radial velocity IQR is 3.36 m/s.
A common planar fit predicts 68.8% and 58.3% of held-out points within
0.60 m/s, respectively. This supports a usable subset with uneven geometry
and consistency. The comparison tests angular/Doppler agreement, with no
independent ego-velocity truth.

Read all raw IMU; strict header monotonicity,max gaps2.518/4.006ms gyro/accel.
Paths are explicitly conditional planar RADAR-origin segments: nominal optical
-y gyro yaw,zero bias,zero initial yaw,no full tilt integration. Radar-origin
output avoids assuming a velocity lever-arm correction to IMU origin. Missing fits
or >0.25s radar gaps split/restart local paths; >0.03s gyro gaps end yaw support.
Saved sign/time(+/-0.2s)/lever(+/-0.5m) sensitivity scenarios do not fit calibration.
A de-meaned acceleration/turn diagnostic, with guarded contiguous halves and
common IMU-clock shift, prefers inconsistent lags across angle methods; no
extrinsics/time shift adopted. Its residuals are not accuracy metrics.

Coherence>=0.6/0.8 ablations retain coherent zero returns, but paired velocity
discrepancy3.51/2.74m/s, declining coverage and spikes persist. No protocol
promoted. Twelve RGB-D pairs show driving/stops/traffic;5..38% of all sampled
depth pixels equal65535. July camera intrinsics/depth scale/extrinsics remain
unverified, so no metric visual reference generated. No local trajectory GT.

130 tests pass; new synthetic Doppler,turn/gap,clock,mask/split-isolation and
coherent-zero tests;18 summaries independently checked,36,108 fit rows reproduced
exactly. Main/coherence runs~20/17s on one CPU worker,~106GiB free,no data download.
Earlier -01 IMU diagnostic is superseded by -02 clock/split guards; fits unchanged.

Next: bounded raw-ADC/RD audit on driving and stopped windows to establish decoder,
FFT,DC/rig-fixed clutter and alias behavior; test conservative preprocessing with
explicit stop handling. Require reliable directional static consensus/continuity
before full reconstruction. Seek small July-specific calibration in parallel;
no complete calibration archive,ESKF or vertical estimator justified yet.

### RaDICaL continuity trajectory comparison (2026-11-28)

Four upright comparisons combine existing or continuity-selected velocities
with seeded or rolling integration. At the single 0.363 s radar-support gap
near 243.5 s, position is carried forward unchanged and the gap is marked.
This assumes zero displacement across the gap and is not ground truth.
See results/20261128-radical-continuity-trajectories-01/report.json.

### RaDICaL velocity-mode continuity experiment (2026-11-28)

Observed opposing radar-frame modes around +17 and −14 m/s during
213–250 s, approximately one 30.725 m/s Doppler period apart. An
exploratory selection of forward-component alias candidates using current
modular residuals and up to 0.5 s previous velocity reduced full-drive
adjacent jumps above 10 m/s from 10 to 6, and in 213–250 s from 6 to 2.
The score is heuristic, mode direction is assumed, no independent truth
establishes correctness, and prior reuse can lock an incorrect mode.
See results/20261128-radical-mode-continuity-01/report.json.

### RaDICaL fallback trajectory replay (2026-11-28)

Reconstructed upright seeded and rolling radar–gyro paths using accepted
current-scan alias fits with the Cauchy-windowed past prior as fallback.
Both have 10,015 supported frames and two separately anchored segments
separated by a 0.363 s gap near 243.5–243.9 s. No external trajectory
reference or verified radar–IMU lever arm is available. See
results/20261128-radical-fallback-trajectories-01/report.json.

### RaDICaL causal Cauchy velocity prior (2026-11-28)

A trailing one-second Cauchy location with 1 m/s scale, at least five
samples and 0.15 s age limit smooths past-pooled velocities after nominal
gyro rotation into world axes. Past-prior P99 adjacent vector jump decreased
from 9.57 to 0.11 m/s. Current-frame fits using the smoothed alias prior
admit 8,586 frames versus 8,588 previously, and 290 versus 289 in 213–250 s.
These data share radar input and no independent truth. The one-second
window can introduce acceleration lag; retrospective gyro calibration and
right-bracket interpolation prevent a fully causal sensor pipeline claim.
See results/20261128-radical-cauchy-prior-01/report.json.

### RaDICaL past-only alias prior (2026-11-28)

For each scan, fit the strictly previous 0.20 s of radar detections after
nominal gyro rotation. Use that velocity to assign current radial Doppler
aliases, then fit the current frame with an eight-inlier guard. The past
prior is available on 10,007 frames and current fits on 8,588, including
148 not admitted in the prior baseline. Median and P90 velocity difference
from the baseline on 8,440 matched frames are near zero and 0.0695 m/s.
These are shared-radar consistency checks, not accuracy. At 213–250 s only
289/1,121 current fits pass. Retrospective gyro calibration and right-bracket
gyro interpolation prevent an end-to-end causal claim. See
results/20261128-radical-past-unwrap-01/report.json.

### RaDICaL full-drive unwrap comparison (2026-11-28)

Extended the previously sampled brute and two-second last-accepted-prior
unwrap experiments to all frames. The comparison includes ungated converged
Cauchy and prior pooled velocity, with future pooling and unverified nominal
gyro mapping. The four-panel figure uses raw velocity magnitudes. It clips
one ungated Cauchy speed and two pooled speeds above 65 m/s. See
results/20261128-radical-wrap-full-01.

### RaDICaL prior-guided Doppler unwrap (2026-11-28)

Compared multistart modular Doppler consensus with selection using the
last accepted radar velocity and current-frame consensus, with 0.2 s future
pooling and a 2 s maximum prior age. On alternate frames in 213–250 s,
brute/prior admitted 552/414, and their speed P90 was 45.89/21.47 m/s on
their respective samples. The prior is radar-derived and not ground truth,
and longer dropouts lack a prior-guided output. These are exploratory
hypotheses. See results/20261128-radical-wrap-prior-01/report.json.

### RaDICaL Doppler-wrap diagnostic (2026-11-28)

Tested periodic Doppler residuals on 365 sampled frames, initialized and
regularized around the existing pooled radar estimate. For 233 samples in
213–250 s, fitted median speed was 16.84 m/s versus 16.58 m/s previously.
The median and 90th percentile vector changes were 0.68 and 10.10 m/s.
Discrete wrap assignments may include dynamic reflections and are not
independently verified. Do not adopt these local hypotheses as corrected
velocities. See results/20261128-radical-wrap-01/report.json.

### RaDICaL future-scan pooling (2026-11-28)

For rejected Capon scans, pool current and up to 0.20 s future detections
after nominal gyro bearing rotation and require eight pooled inliers. With
the requested trigger of fewer than eight eligible detections, 160 scans
were recovered. An additional all-rejected diagnostic recovered 1,516 and
removed gaps above 0.25 s. Recovered velocities cluster near the 15.36 m/s
Doppler ambiguity boundary and remain unverified. Overlapping measurements
are correlated. Existing admitted velocities are frozen. See
results/20261128-radical-future-scans-01/report.json.

### RaDICaL four-inlier velocity experiment (2026-11-28)

Lowering the consensus minimum from eight to four while retaining at least
eight eligible detections admits 9,718/10,030 frames versus 8,498.
Six accepted-velocity gaps exceed 0.25 s versus 24 before. Newly admitted
speeds have median 15.38 m/s and maximum 124.82 m/s, with 61 above
20 m/s. This high outlier rate limits the value of the extra coverage.
See results/20261128-radical-four-inliers-01/report.json.

### RaDICaL full-drive trajectory comparison (2026-11-28)

Three provisional radar-origin reconstructions use the Capon cloud and
RANSAC-seeded Cauchy, with RANSAC fallback and retrospective gyro calibration.
They compare nominal upright gyro rotation with and without 0.3 s bounded
quadratic smoothing, and a fixed gravity-derived initialization with the same
smoothing. The local smoother uses 8 s history and 1 s lookahead. The stop
accelerometer frame mapping and transfer of tilt to startup are assumptions.
Gaps exceeding 0.25 s yield 25 independently anchored segments, so this is
not a continuous full-drive trajectory. No trajectory ground truth exists.
See results/20261128-radical-three-trajectories-01/report.json.

### RaDICaL full-drive stop calibration (2026-11-28)

The full Hann Capon drive has low-motion candidates at 134–195, 196–202,
269–285 and 322–327 seconds relative to the first radar frame. A provisional
gyro bias from the 134–195 s interval is [-0.0015294, -0.0038424,
-0.0019950] rad/s in raw gyro axes. Its two halves provide a stability
check. The second candidate has larger one-second gyro variation. Stationarity
is unverified by a separate pose reference. The raw accelerometer mean and
magnitude are retained in results/20261128-radical-stops-01/calibration.json.
Gravity direction and accelerometer bias remain confounded, and sensor frame
IDs differ. No lever arm, timing or radar calibration is inferred.

### RaDICaL Hann pilot integration (2026-11-19)

The new some_new_dataset Bartlett and Capon archives cover 300 moving and
300 stopped/slow July RaDICaL frames, timestamp-matched to the earlier
exports. Same nominal radar-origin gyro yaw integration. All-return RANSAC
retains 298/300 moving frames per export. Two short-bracket interpolations
give continuous 9.87 s paths of 48.02/47.84 m and 0.23 m endpoint separation
across methods. This is agreement, with shared observations and unverified
metric extrinsics, lever arm and latency. The stop is a useful contrast:
Hann Capon ends 0.018 m from its origin, while one admitted 16.3 m/s
Bartlett spike drives a 0.54 m apparent endpoint. Nonzero-only fits have
no valid stopped output. Earlier moving all-return fits disagree much more.
No estimator or calibration promotion. See
results/20261119-radical-hann-pilots-02/findings.md for the runner and artifacts.

### RaDICaL endpoint-model transfer (2026-11-19)

Applied the MSC batch endpoint strategy in the observable radar plane,
including bounded Cauchy recovery, radar-only confidence, spatial selection
and fixed 0.3 s quadratic smoothing. First 5 s of the later stopped pilot
provide a three-axis gyro offset and conditional initial leveling. Full
SO(3) uses the nominal optical-axis mapping with zero time offset and
reports horizontal motion at the radar origin. The stop cannot identify
metric extrinsics, lever arm or latency.

All 300 moving fits per cloud converged with no fallback and yielded
47.87/47.73 m paths. Export endpoints differ by 0.406 m versus 0.228 m
for planar RANSAC. On the separately replayed last 4.85 s of the stop,
endpoint displacement is 1.39/0.60 m versus 0.53/0.018 m for RANSAC.
Converged high-speed Doppler modes explain the stop regression even after
reseed and smoothing. Keep RANSAC as the RaDICaL control. No independently
referenced moving trajectory ranking or MSC model change follows from this
replay. See results/20261119-radical-endpoint-02/findings.md.

### Completed offline interpolation and smoothing experiments (2026-11-17)

User-authorized study executed under `configs/msc_offline_smoothing.json` on both
consumed MSC recordings: 49 cases each, plus a bounded real smoke. Findings:
`results/20261117-msc-offline-loop-01/findings.md`; per-sequence reports/plots in
`20261117-msc-offline-urban-01` and `...-loop-01`. No independent-validation claim.

Accepted radar velocity is lever-corrected and rotated into world at observation
timestamps using unchanged raw-gyro attitude. Position integrates piecewise-linear
world velocity exactly (trapezoidal at knots). Offline alternatives use future
observations from the whole connected segment: linear, quadratic acceleration
0.3 s, Huber acceleration0.1/0.3/1 s and discrete jerk0.3 s. Timescales are not
finite windows or delays. Engineering sigma0.3 m/s/Huber delta1.5 are not calibrated
covariance. Nominal timestamp weights are retained under masking. Sparse IRLS
weights are numerical weights, not precision. No ESKF, pose endpoint, scale,
height clamp or orientation correction. Startup pose/attitude stay fixed; offline
startup velocity may be revised by future data.

Only bracketed accepted-knot gaps<=0.8 s are filled; no extrapolation or smoothing
across long gaps, permanent stop at first unsupported interval. Causal cascade
retains0.6-s age bound. These distinct explicit support rules limit availability
comparisons. Masks0.2/0.5/2 s at two radar-selected moving sites are removed before
fits. Initial5-s bootstrap/per-scan cascade outputs cannot leak masked values.
All inference saved before raw reference scoring; all methods use shared clean
causal first2-s scoring yaw. Historical metric defaults and control outputs remain
unchanged. No online/real-time or true posterior-uncertainty claim.

Matched nominal results (XY RMS /1-s XY increment /XY endpoint, metres):

| Method | Urban | Loop |
|---|---:|---:|
| Causal cascade |3.455 /0.289 /6.680|88.246 /2.188 /143.903|
| Linear |3.451 /0.285 /6.608|89.490 /2.223 /147.456|
| Moderate Huber acceleration0.3 s |3.435 /0.281 /6.598|89.299 /2.184 /147.098|
| Strong Huber acceleration1 s |3.631 /0.477 /6.846|64.180 /1.208 /86.667|

Moderate Urban gains are small; strong smoothing helps Loop but worsens Urban
local motion by~65%, consistent with distortion of genuine dynamics. No universal
setting promoted. Height remains~8.3 m Urban/~66 m Loop; fixed tilt/bias remain.
All offline variants cover8/8 short masks, causal5/8. All methods stop at4/4 long
masks under the chosen rules, not a fundamental limit. Simple interpolation fails
one Loop0.5-s case: bad boundary speed15.95->3.49 m/s yields4.646-m displacement
error versus causal0.469 and moderate robust0.467 m. Future data need quality
control; masks do not automatically improve trajectory accuracy.

120 tests, Ruff/format/build pass.196 exact metric recomputations,98 support,
70 monotone converged solver,72 masked-value invariance,53 outage/recovery and
6 replay checks pass. Causal positions/time/attitude are bitwise unchanged and
metrics reproduce historical results. Runtime10.1/37.1 s including QA/plots;
artifacts31/85 MiB,109 GiB free,no downloads or new dependencies. Source/config/
data hashes, snapshots and failure rules saved. No communication or raw data edits.

Causal cascade remains the reference development method; offline variants remain
conditional research options. Further meaningful work would protect true turns/
acceleration with a justified motion prior and address sustained wrong converged
radar fits, then freeze before untouched validation. No further same-test sweep,
ESKF experiment or data acquisition is scheduled by this completed task.

### Completed bounded numerical-recovery follow-up (2026-11-17)

User-authorized comparison executed on consumed Loop A0, with Urban regression.
Protocol `configs/msc_velocity_recovery.json`; findings:
`results/20261117-msc-recovery-loop-01/findings.md`. Original frozen control and
its batch-admission failure remain unchanged. Seed argument extends the single
existing Cauchy implementation; no new dependencies or ESKF work.

Same scale0.25 m/s,tolerance1e-7,200-step start. Extension uses up to1000 total;
L1-seeded retry up to1000 additional iterations from that seed. Sparse full-scan
LAD LP has5-s cap. Recovery-only support guards20 points/10%/rank3/condition100
use original engineering Doppler/bearing assumptions,not calibrated probabilities.
A radar-only pilot justified explicit numerical-only extension and lowest-cost
Cauchy ablations before full scoring,without changing thresholds. Existing
converged scans are unchanged. No fitted fallback covariance or ESKF application;
first5-s gravity bootstrap and original Cauchy startup covariance are identical.

New reject/hold wrappers skip failed scans, hold last accepted radar velocity only
up to0.6-s age,then stop permanently. They explicitly differ from original batch
admission. Inference and support decisions precede RTK scoring. Full gyro/lever
handling retained,no height clamp,tilt updates or coasting.

All79 failed scans converge by1000 iterations (median275,max973). Guarded extension
admits38,L1 admits6,L1-seeded Cauchy admits55. Full339.600-s Loop scored interval:
numerical extension XY RMS98.471 m,guarded92.104,L1-seeded87.948,cheap cascade
88.246,lowest-cost87.948. Their XY endpoints168.678/153.343/143.407/143.903/143.407 m.
All five have100% timestamp support,including held gaps; direct L1 and strict
reject/hold only60.02%. Compare full-method scores on identical intervals; the
shorter cases also have common-interval metrics,not directly ranked by native RMS.
No independent accuracy/generalization claim. Height RMS remains65–66 m.

**Practical development candidate:** extension-first guarded cascade,then
L1-initialized Cauchy,then guarded L1 or reject. Real lazy CLI `--method cascade`
performs41 LP solves,avoids38,bitwise identical to exhaustive cascade trajectory.
Measured complete replay113.57 s;LP can take seconds. Offline timestamp coverage
does not model computational backlog or certify real-time availability. The
original five-second frozen control remains the regression reference,not replaced.
No candidate covariance is certified; do not reuse Cauchy covariance for LAD.

Failure-only recovery leaves174 already-converged scans with >3-m/s scalar-speed
mismatch against2-s RTK chord proxy (lever/smoothing caveats). Severe native velocity
steps persist. Correct convergence can still represent wrong motion; sensor-only
consensus/temporal plausibility checks on converged scans are the priority for a
future authorized follow-up. Targets/Doppler processing/calibration/reference remain
possible confounds,not identified causes. Further same-test tuning cannot establish
transfer; freeze before any later untouched MSC recording. No acquisition scheduled.

112 tests,lint/format/build pass;6693 original raw scan fits exactly match audits,
7 Urban trajectories and Loop original prefixes bitwise unchanged.30 exact metric
recomputations across Loop/Urban/lazy,common times,age stopping and lazy equivalence
verified. Snapshots/status/config/runtime receipts retained,plots inspected;
about109 GiB free,no original data/frozen config/communication changes.

**Previous research round closed (2026-11-17).** Final research control remains
original five-second Cauchy radar–gyro; full 3D performance is not solved. The
Urban-selected twenty-second bootstrap was frozen and tested on fresh MSC Loop
A0, failed 3D transfer and is not promoted. Full-recording admission also fails
strict per-scan convergence; prefix results are explicitly conditional. No new
ESKF or parameter sweeps are active. Post-test horizontal-only analysis requested
by the user is reported separately; dropping z does not change x/y. This is a
reporting assessment, not a silent change to the original3D selection protocol.
Final findings, negative-result ledger and limits:
`results/20261117-msc-study-closure-01/findings.md`.
Historical plans below describe completed/deferred research, not a new work queue.
The 52-case moving-start comparison is the primary experimental starting point:
`results/20261116-msc-models-01/`, with diagnostics in
`results/20261116-msc-models-review-03/`. Cauchy radar–gyro and compensated aiding
remain complementary controls; the current ESKF does not demonstrate consistent
benefit. Urban A0 is already consumed development data, not a held-out test.
Its short duration and incomplete reference metadata limit generalization claims.

The SNAIL recordings remain useful lower-speed regression and transfer controls;
keep their frozen configurations, raw inputs and verified results. Do not tune
primary MSC settings to recover SNAIL scores or rerun full SNAIL sweeps for every
MSC parameter change. No data/code is archived merely because its dataset role
changed. `configs/candidate_protocol.json` remains the historical SNAIL control;
`configs/msc_evaluation.json` records the current MSC exploratory comparison.

The current acquisition+processing budget is 40 GiB, with about 111 GiB free at
this planning update. Primary inference remains radar plus raw IMU; wheel data
may support independent diagnostics and a separately labelled future aiding
control. GNSS/AHRS remain excluded from estimator inputs. Further filter states,
tightly coupled estimation, factor graphs and ML are conditional, not scheduled.
The following work plan supersedes earlier dataset-acquisition priorities.

### Final bounded initialization, frozen transfer and closure

Executed `configs/msc_initialization_study.json`:5/10/20/40-s prefixes, identical
available raw radar/IMU, common >=40-s primary scoring, native startup disclosure,
maximum practical requested delay20 s. Original5-s control is unchanged; short
nuisance accel-offset/gravity fits reject and40-s fits exceed delay limit. Initial
selection accidentally omitted full-prefix family; corrected before fresh-reference
access under identical numeric criteria, with preliminary outputs retained.
Urban20-s bias-free bootstrap improved common >=40-s local0.573->0.499 m,
height14.534->11.444 m. Chosen-pair >=20-s scores height7.716->5.805 m.
SE3 ATE remains identical: initialization changes global tilt, not intrinsic path.
`configs/msc_initialization_frozen.json` and `msc_radar_gyro_20s.json` were frozen
before Loop reference scoring. No new bias, aiding, covariance or time correction.
Actual startup Urban5.072/20.066 s; Loop5.068/20.092 s; no pre-start odometry.

Loop A0 complete selective exports:5,192 files,872,730,948 bytes,all hashes
verified;5,180 clouds/345.26 s and69,068 raw IMU samples;own Loop calibration.
Timestamp gaps max radar98.1 ms,IMU24.5 ms;RTK coverage345.19 s,2,587.07 m,
turns/low-speed periods. RTK height span9.59 m is not verified slope truth;
endpoints106 m apart are not assumed identical poses. Unknown reference lever,
fix status/covariance/datum and physical calibration accuracy remain limitations.
Native XYZ/range used; rounded projected angles become ill-conditioned near z=0.
No AHRS/GPS/wheel input. Data/audit receipts in `20261117-msc-loop-acquisition-01`
and `20261117-msc-loop-audit-01`. Storage21 GiB data+1.1 GiB results,109 GiB free,
within40-GiB budget. No bags/images/lidar download; resumable helper generalized
without a second downloader implementation.

**Full frozen admission fails** at Cauchy scan3131 (~208.7 s):79/5180 scans fail
200-iteration termination. Reproduced in `20261117-msc-loop-frozen-check-02`
with pre-processing source snapshot/failure receipt. No full recording trajectory
or recovery claim. Three post-test diagnostic fits converge after220/250/244
iterations with tiny changes; extra iterations NOT applied to frozen inference.
This is a numerical termination portability failure, not proof of bad sensors.

Explicit diagnostic prefix scans0..3130: `20261117-msc-loop-supported-prefix-01`.
The planned >=40-s initial2-s yaw gauge occurs during a stop (reference3 mm net,
6.5 mm span), so its raw initial-gauge local/endpoint/course metrics are not valid
accuracy evidence. They remain saved; no silent protocol revision. Whole-interval
yaw ATE remains interpretable. Predeclared secondary common >=20-s comparison
starts with26.4 m motion,188.529 s/1271.000 m:5-s versus20-s yaw3D ATE
35.032/44.741 m,height RMS37.574/58.770 m,3D endpoint106.450/122.521 m.
SE3 ATE12.851 m both.20-s initialization is not a general3D improvement.

**Post-test horizontal assessment (user request):** keep full gyro attitude,
report XY only without asserting accurate height. Omitting z integration leaves
horizontal positions/metrics bitwise unchanged. Matched >=20-s Urban XY RMS
3.239/3.256 m,XY yaw ATE1.780/1.776 m,1-s XY increment0.296/0.298 m;
Loop-prefix XY RMS20.239/17.083 m,XY yaw ATE11.827/11.438 m,1-s XY increment
1.525/1.519 m,horizontal endpoint76.884/69.579 m. Longer startup has mixed 2D
benefit and no universal promotion. XY RMS uses initial moving2-s yaw gauge;
XY ATE fits whole-path yaw+translation,no scale.2D emphasis is a reporting/scope
choice, not repaired odometry. Full pitch/roll are retained for slopes; hard flat-
world/body-vertical constraints remain untested different estimators.

104 tests,lint/format/build pass;20 Urban+4 Loop-prefix exact metric recomputations,
common times,bitwise original control and ordinary20-s runner equivalence checked.
Negative tilt/coasting/ESKF/bias/geometry/calibration results preserved and linked
in final findings. No obsolete duplicated pipeline introduced,no original data
or communication files modified. Future work is not scheduled: operational 2D
would need justified scan convergence/rejection and dynamic-scene velocity checks
before another frozen untouched test; dependable 3D needs independent attitude/
calibration/reference evidence. This round ends with the baseline and limitations.

### Frozen radar–IMU candidate: completed four-step study

Completed sensor/model diagnostics, uncertainty-aware tilt implementation and
validation, radar-loss/coasting experiments, and candidate freeze. Executed
results: `results/20261116-msc-radar-imu-study-01/findings.md` (49 cases),
`validation.json` (exact metric/regression checks), and
`results/20261116-msc-radar-imu-frozen-check-01/` (14-case round trip).
**No new trajectory improvement is established.** Frozen candidate
`configs/msc_radar_imu_candidate.json` (`msc-radar-imu-candidate-v1`) defaults to
the original Cauchy radar–gyro; compensated tilt remains a fixed control.
ESKF remains deferred. Independent Loop validation was attempted and failed full
admission; see final closure above. No full-Loop success is claimed.

Expanded tilt uncertainty includes constant bias Jacobians, doubled endpoint
covariance for unknown endpoint correlation, accelerometer white density and
gyro transport/lever allowances. Bias priors remain engineering assumptions
(0.01 rad/s gyro, 0.2 m/s² accel), not independent calibration. Constant bias
uncertainty is not divided by sample count. Gain ablation scales the old maximum
complementary gain by old/expanded directional variance; it is not a Kalman gain.
All 47 post-bootstrap windows fail the existing gates (angular sigma median
1.609°, P05/P95 1.533°/1.673°, existing limit 1.5°). Both new variants collapse
exactly to the baseline and are not promoted as distinct methods. This diagnoses
an uncertainty/threshold mismatch under current priors; it does not prove those
priors describe actual sensor noise. No threshold loosening or fitted bias.
Shared bias/trend confounds adjacent-window gravity correlations, so measured
variation is not a stationary-noise estimate or an isolated radar/IMU fault.

On the original 95.18-s interval, baseline versus original compensated aiding:
yaw ATE 6.962/5.109 m, 1-s increment 0.601/0.475 m, height RMS 8.384/12.911 m,
peak absolute height 17.270/21.321 m, endpoint 7.028/22.230 m. These differ from
the preceding common-after-10-s sensitivity interval. Keep sustained height
metrics: compensated aiding improves local motion while worsening height/end.

Masked radar is removed before recomputing observations. No accepted window
crosses a gap; accepted uncertainty-aware synthetic windows also verify causality.
Coasting after age 0.6 s with operational age ceiling 2.6 s worsens two-second
outage displacement at both sites: hold/coast 1.635/2.361 and 0.777/1.107 m.
It fails predeclared promotion criteria and is disabled by default. Five-second
outputs are explicit six-second-age stress continuations; they cannot count as
operational recovery. Saved continuous support stays false after the first age
violation. One 0.5-s mask slightly exceeds the 0.6-s age ceiling because of scan
spacing/jitter; mask duration is not measurement age.

The frozen protocol contains complete initialization, covariance, tilt/control,
gain/gate/rejection, coasting/failure and evaluation settings plus a hashed
selection receipt. Default runtime CLI is `scripts/evaluate_msc_radar_imu.py`;
raw fitting uses only Cauchy, bounds smoke processing before fitting, and accepts
sequence-specific calibration via `--calibration`. Original seven-variant study
requires explicit `--config configs/msc_radar_imu_study.json`. No ESKF runs.
All 85 tests pass; 49 metric recomputations, 14 frozen outputs, fresh 300-scan
covariance/baseline and MSC/SNAIL physical controls match exactly. Source/config
snapshots distinguish executed versions; no raw data or historical configuration
changed, no downloads/dependencies, about 111 GiB free.

This historical freeze is retained unchanged as a regression control. Final
Loop transfer and closure above supersede its former acquisition/validation queue.

### Calibration and synchronization: investigated, no validated correction

Completed multistart timing profiles, spatial/lever fits, original-calibration
source audit and reflector checks. Full findings/derivation:
`results/20261117-msc-calibration-review-01/findings.md`. Moving fits:
`results/20261116-msc-calibration-01/`, protocol
`configs/msc_calibration_study.json`; all 170 fixed-offset profile fits and 16
calibration fits converge. RTK/AHRS/wheels are excluded from fitting. ESKF remains
deferred; supplied transforms and zero radar time correction remain the control,
**not a certificate of exact physical calibration/synchronization**.

Positive tau means `t_IMU=t_radar+tau`. Integrated raw-IMU/radar consistency tests
first 6–50 s and second 52–98 s, 0.5/2-s windows, Cauchy/RANSAC, free/fixed accel
and gyro-bias nuisance, and independent small IMU-axis rotation/lever changes.
Relative-time queries preserve timing derivatives at Unix epochs; synthetic
known 40-ms shift/rotation recovery and analytic Jacobians pass. Multiple starts
avoid mistaking a local time minimum for a stable offset.

Time-only estimates differ: -114.1 ms first, -48.6 ms second; second rotation/time
fit +89.7 ms, first gyro-nuisance sensitivity +4.6 ms. Profile minima also depend
on window and radar method. Time-only fit residual improves but opposite-block
residual does not. This cannot establish a constant device latency or clock drift.
The camera0–IMU report's -14.549-ms shift is not applied to radar.

All 12 spatial-bearing fits reach rotation/lever bounds (component rotation +/-2°,
lever +/-0.25 m, rotation norm >2° also ineligible). Forward-axis rotation is the
weakest projected mode. Pure-yaw lever height is unobservable; noisy real pitch/
roll sensitivity does not certify physical 3D calibration. Do not expand bounds
and label the resulting mismatch absorber a measured mounting correction.

Retrieved 36 small original calibration files (686,544 bytes) and public listing
metadata, no bags. Raw:
`data/raw/mscrad4r/CALIBRATION_URBAN_AUDIT/`; IDs/URLs/hashes:
`results/20261117-msc-calibration-source-01/`. Original reports match installed
values; high-precision Kalibr matrix differs from print by <=3.92e-9. Sensor-frame
composition round trip is 2.22e-16. Original reflector data folder DATA_230619 and
Urban A0 April timestamps do not independently verify unchanged mounting.

Fifteen original captures / 45 reflector pairs give supplied reprojection RMS
12.04 px (pinhole) or 7.58 px (raw radtan). Pixel/rectification convention remains
unconfirmed; original fitting observations are not independent truth. Raw-model
refit reaches 6.54 px, but transferring it to unchanged five-second radar–gyro
protocol worsens local error 0.601->0.609 m, height RMS 8.384->8.443 m, endpoint
7.028->7.175 m, despite slightly better ATE. It stays a derived exploratory
artifact, not the new calibration. Driving-derived first rotation/time fit also
worsens static raw-model agreement to 29.18 px. The camera–IMU leg's in-drive
physical accuracy is not independently certified by these checks.

All 100 tests pass; seven exact trajectory metric recomputations, 45 point pairs,
nominal/common alias and unchanged frozen SHA verified. No original recording,
frozen config or dependency changed; no large download. Remaining requirements:
confirm original image convention, rig stability and camera–IMU uncertainty;
obtain radar acquisition/scan-reference/driver timestamp semantics or a suitably
excited independently synchronized radar–IMU calibration recording. Neither
camera–IMU time calibration nor static reflectors resolve radar latency.

### Gyro-bias investigation: no validated correction

Executed `scripts/diagnose_msc_bias.py` and consistent-initialization correction
checks on Urban A0. Findings and derivation:
`results/20261116-msc-bias-review-01/findings.md`; checked 12 converged conditional
fits (including two numerical refinements), eight exact metric recomputations,
source receipts and synthetic tests. All 89 tests pass. No ESKF research runs.

**Conclusion:** systematic inconsistency is compatible with bias, but current
data do not establish a stable constant gyroscope bias or a reliable correction.
There is no verified stationary interval, temperature/internal-bias export or
independent IMU attitude/rate truth. Whole-record mean gyro is actual motion plus
error, not a bias estimate. AHRS is excluded as correlated truth; no RTK is used
for fitting. Integrated radar/IMU consistency uses exact full-rate gyro/force
preintegrals, lever correction and unknown constant-norm gravity. Nonzero
conditional Jacobian sensitivity does not settle physical attribution.

With accel bias fixed zero, first/second-block gyro estimates are
[0.001351,0.001523,0.004616] / [0.001237,0.001137,0.000372] rad/s. Joint gyro/accel
fits give [0.000784,0.001648,0.009183] / [-0.000353,0.000563,-0.005735] rad/s.
Window, radar and timing assumptions change the estimates. Two 25-evaluation
fits were nonconverged; warm-start follow-up converged, and those refined values
are used above. An interrupted follow-up is labelled and excluded. A radar-offset
nuisance fit reaches its offset bound; it is diagnostic, not a calibrated solution.

Corrections fitted only on 6–50 s and tested from >=52 s fail to improve gyro
odometry: one-second increment error 0.577 m uncorrected versus 0.893/1.814 m for
fitted gyro-only/joint bias with consistent gravity initialization. Their course
proxies and endpoints also worsen. A separate **zero-gyro-bias** accel/gravity
calibration improves later-segment local error to 0.478 m and height RMS from
7.699 to 2.698 m. This uses substantially more startup data than the original
five seconds; it is preliminary initialization evidence, not proof of true accel
bias or a full-route/independent improvement. Do not interpret inferred accel
bias [-0.2481,-0.1110,-0.0030] m/s² as independently calibrated sensor error.

Keep the frozen candidate and its zero-bias assumption unchanged; that assumption
is not a claim that true bias is zero. Next direct verification requires same-rig
stationary gyro data after warm-up, preferably before/after driving with temperature,
or independent angular-motion truth. Accel calibration needs multiple known
orientations or independent tilt. Longer sensor-only gravity initialization is a
promising bounded experiment, with matched startup information and no RTK fitting.
No bias correction, new dataset or updated candidate is promoted by this task.

### Geometry-aware priors: modest conditional improvement, no promotion

Implemented geometry-conditioned velocity priors in
`src/dsp_project/geometry_velocity.py`, runner `scripts/evaluate_msc_geometry.py`,
predeclared `configs/msc_geometry_study.json`. Verified 300-scan smoke and full
17 nominal + 6 masked cases: `results/20261116-msc-geometry-02/`; derivation,
limitations and verification in `results/20261116-msc-geometry-review-01/findings.md`.
No ESKF or default/frozen protocol change.

Reuse Cauchy means, conditional covariance/floors and optional angular-tile common
Doppler error covariance `tau²(KB)(KB)^T`, tau 0/0.05/0.1 m/s. This is an
uncalibrated spatial-correlation hypothesis with fixed robust influences, not an
inverse robust Hessian or calibrated posterior. Gaussian approximate finite-prior
fusion uses linear solves and Joseph covariance. The causal temporal control
transports the previous raw velocity through gyro/lever motion, uses finite
acceleration uncertainty and resets rather than bridging gaps >0.2 s. It gives
no material improvement on Urban A0.

Vehicle-point model is
`v_C^V = R_VI [R_IR v_R - omega x ell_IR + omega x r_IC]`.
Normal/lateral components get finite uncertainty; no world vertical component is
zeroed. A calibrated chassis/axle frame is **not verified** in installed reports
or the inspected official platform overview. Nominal V=I, C=IMU is an explicit
proxy hypothesis. Finite sigma includes lateral/normal 0.3/0.15 m/s floors,
3-degree mounting uncertainty times speed, 1-m point uncertainty times angular
rate and gyro-rate uncertainty. +/-3-degree frame and point probes are declared
sensitivity cases, not estimated physical extrinsics.

Full-interval baseline / normal shared-tile-sigma-0.1 prior: yaw ATE
6.962/6.769 m, 1-s increment 0.601/0.584 m, height RMS 8.384/8.249 m, endpoint
7.028/7.099 m. Lateral addition has little further benefit. Mounting pitch +/-3°
changes height RMS to 9.653/7.723 m; that sensitivity dominates nominal gains.
The -3° case lowers ATE while worsening height, so it is not a calibrated winner.
Do not select mounting angle or stronger prior by reference agreement.

Slope/lever and finite-heave synthetic tests pass: a body-normal prior preserves
world climbing motion when frames are correct, and strong measurements can
override it. Unobserved genuine heave/slip can still be biased by a weak-geometry
prior; there is no independent real-data attitude/slope truth here. Fixed
orientation remains identical in every case; velocity-only regularization leaves
most height discrepancy and cannot repair wrong initialization/tilt.

All 95 tests pass; 23 metric recomputations, 17 exact causal prefixes, two exact
post-gap resets, unchanged baseline/covariance and frozen SHA checked. Final full
run 46.03 s, smoke 7.16 s; no downloads/dependencies, about 111 GiB free. Earlier
smoke/full runs used full-record timestamps for sample-noise scaling and are
labelled superseded; final scaling uses only the initialization prefix.
Next prioritize independent chassis-frame/point verification and controlled
sensor-only gravity initialization, then fresh MSC validation. Keep these priors
experimental; do not flatten height or promote a new candidate from this small gain.

### Candidate finality assessment (after bias, geometry and calibration studies)

The best defensible default remains `msc-radar-imu-candidate-v1`: Cauchy per-scan
velocity, five-second moving gravity initialization, full SO(3) gyro integration,
supplied extrinsics/lever correction, zero assumed bias/time correction, and
0.6-s radar-age fail-stop. Tilt aiding, coasting, geometry priors and recalibration
remain experimental controls. This is the strongest validated compromise among
tested methods under current assumptions, not a winner on every metric or proof
of best-achievable performance.

It can be closed as a **final reference baseline for the present Urban A0 study**
if the deliverable is reproducible methods/negative comparisons with explicit
limitations. It cannot be called a fully validated final 3D automotive odometry
solution: initial-gauge horizontal RMS is 3.455 m, height RMS 8.384 m and peak
height discrepancy 17.270 m against RTK; radar loss beyond 0.6 s is unsupported.
RTK lever/status/datum and independent attitude remain unresolved. Endpoint
error cancellation and full-SE3 alignment can conceal important height error.

The subsequent investigations narrow, rather than eliminate, improvement space:
constant gyro-bias estimates do not transfer reliably; calibration/time estimates
are assumption dependent; soft normal-motion priors give small gains dominated
by mounting-pitch sensitivity; calibrated-reflector refit worsens local/height/
endpoint odometry. Those results justify retaining the simple default, not
claiming that true bias/delay is zero or accurate calibration has been certified.

The bounded initialization and fresh Loop tests are now completed as described
in the closure section. Longer startup improves consumed Urban height but fails
3D transfer;2D effects are mixed. No new blind bias/offset/prior sweeps are queued.
The final control is a reproducible study baseline with failures, not a solved
3D or universally validated2D navigation system.

### MSC audit progress: physical conventions and initialization sensitivity

Executed `scripts/diagnose_msc.py` on Urban A0; checked results and limitations:
`results/20261116-msc-physical-01/findings.md`, quantitative cases in `summary.md`,
source/config/input receipts and checkpoints in the same folder. This is
**development diagnostic evidence**, not a promoted estimator or independent test.
MSC1 is partial (metadata/physical calibration accuracy unresolved), MSC2's
2/5/10-s prefix and one-prior-std bias sensitivity is complete, and MSC3's first
robust-geometry/spatial-contamination analysis is complete. MSC4/MSC6 were subsequently tested as detailed above; MSC5 remains deferred.

- Native optical radar axes and explicitly directed camera reports support the
  existing `T_I_R` composition. No sign, field, extrinsic or time correction is
  adopted. Rotational lever speed reaches 0.667 m/s in diagnostic samples. Added
  a synthetic moving/turning test with rotated extrinsics and nonzero lever.
- Scoring starts after the latest (10-s) bootstrap for all 24 cases; shorter
  prefixes causally propagate to that common sample. Transported tilt differs
  from the 5-s control by only 0.139°/0.276° for 2/10 s. Compensated 1-s increment
  error is stable (0.477/0.474/0.476 m). Both 5-s physical controls reproduce
  their original positions/rotations exactly. Keep 5 s; do not tune the prefix
  by ATE. Hypothetical ±0.01-rad/s gyro and ±0.2-m/s² accel cases establish
  sensitivity, not measured biases or calibration corrections.
- ESKF all-x10 / accel-x30 still have 10.48–12.18 m maximum position steps across
  all prefixes despite 99.5%/99.9% radar acceptance. Changing initialization
  duration alone does not repair the filter, and high-acceptance failures are
  distinct from previous low-noise gate lockout.
- In 152 sampled robust geometries, the weakest direction's median absolute
  native-y component is 0.9982; condition median/P95 is 8.58/12.76. Vertical
  velocity is weakly observed. Azimuth-sector deletion gives median/P95/max
  maximum-per-scan velocity changes 0.702/2.628/9.227 m/s. These change geometry
  and fit basins: they are sensitivity, **not calibrated covariance**, and do
  not establish a moving-target percentage. Conditional covariance with frozen
  robust weights cannot certify resistance to structured contamination.
- All 49 existing 2-s gravity gates pass, yet gyro-transported observations
  disagree with the 5-s prefix by median/P95/max 2.44°/4.29°/6.98°. This reveals
  model/measurement inconsistency without isolating radar, gyro, bias, timing
  or extrinsics. Cauchy's +0.385-m common-interval endpoint height masks a
  14.70-m peak absolute height error; compensated peak is 18.81 m. Keep sustained
  height metrics alongside endpoint and ATE; neither control is a universal winner.
- A ±100-ms sensor-only smoothed acceleration-consistency grid is nearly flat;
  half-recording minima disagree. No radar/IMU latency estimate is justified.
  RTK has plausible sample steps but missing status/covariance, antenna lever,
  altitude datum and independent attitude remain unresolved. GPS disagreement
  and unverified wheel scale cannot resolve these uncertainties.

The subsequent four-step study above tested the uncertainty/gate mismatch and
froze the physical control. Remaining: seek same-rig stationary/rig/RTK metadata; do not
assume an axle frame or fit corrections to trajectory ATE. No extra driving
sequence is required for this diagnosis; independent MSC driving validation
remains necessary after candidate freeze. Full run: 46.14 wall seconds with
one BLAS thread; 24 finite trajectories and exact metric recomputations, 80 tests
pass; raw data, original algorithms and frozen protocols are unchanged.

### Historical MSC work plan (closed/deferred; final status above)

| Priority | Work and concrete output | Validation / exit criterion |
|---|---|---|
| MSC1: physical and reference audit | Verify native cloud origin/axes, Doppler semantics, composed extrinsics and lever arm; inspect raw timestamp jitter/latency and RTK origin/status/altitude provenance. Produce an explicit convention/timing/reference report. | Synthetic transforms/turns pass; independent measurement consistency supports each adopted correction. Mark unresolved quantities and restrict metrics accordingly; never select a correction solely by better ATE. |
| MSC2: initialization and bias/tilt stability | Audit the current 5-s moving bootstrap, compare predeclared 2/5/10-s prefix windows and plausible bias priors, and quantify gravity/velocity uncertainty. Seek independent same-rig stationary calibration if biases remain unobservable. | Common causal initialization per comparison, no AHRS/GNSS leakage or false standstill; prefix sensitivity and failure rates reported. Do not treat moving-sample variance as stationary sensor noise. |
| MSC3: robust Doppler and usable uncertainty | Keep fixed Cauchy and repeated-seed RANSAC controls; inspect residuals against bearing/range/SNR, turns and suspected multipath/dynamics. Track robust geometry singular values and temporal correlation. Replace assumed uncertainty only with a validated model. | Improved velocity proxies/residual predictability and supported-scan coverage without losing vertical information. Held-out contiguous blocks or independent data check any fitted model; outlier fraction is not semantic motion truth. |
| MSC4: automotive baseline improvement | After MSC1/2, test finite-uncertainty non-holonomic constraints at a defined vehicle/axle point, including lever-arm and slope/turn effects. Compare with original and compensated radar–gyro; assess inertial coasting separately. | Improve local increments and sustained height behavior without unacceptable endpoint/global regression. No hard global zero-height/zero-vertical-velocity assumption or endpoint-forcing loop closure. |
| MSC5: ESKF — deferred | Retain existing implementation, tests, configurations and verified negative results. No new tuning, repair or ESKF sweeps in the active work queue. | Reconsider only after a later scope decision supported by stable radar–IMU baselines and a concrete unmet requirement. |
| MSC6: frozen independent MSC validation | Freeze initialization, calibration/noise, constraints, gains, gates and failure policies before scoring another MSC recording. Executed Loop B0 on a delayed-start diagnostic after frozen startup rejection. Loop A0 and B0 are now both consumed. Retest selected SNAIL controls only after freezing. | Untouched sequence(s) with longer driving, turns, slopes/stops where verified; per-sequence metrics, availability, repeat variation and runtime reported without test tuning. One Urban A0 result cannot establish general automotive performance. |

MSC1 precedes physical corrections; its raw-sensor audit can inform MSC3 while
reference quality is still unresolved. MSC2 and MSC3 precede promotion of MSC4
results. MSC5 is deferred. MSC6 remains a mandatory gate before claiming
improvement beyond development data.

**Four-step execution order (completed development pass; freeze described above).** (1) Diagnose radar vertical-velocity sensitivity and
gyro-transported gravity inconsistency; quantify temporal/spatial correlation and
bias sensitivity. (2) Validate uncertainty-aware gravity/tilt aiding and its
rejection rules against the original radar–gyro control, reporting sustained
height and local motion errors. (3) Recheck masked-radar support, stale-window
rejection and bounded inertial coasting; consider finite automotive constraints
only after verifying their vehicle frame and reference point. (4) Freeze the
radar–IMU candidate before independent MSC validation and selected SNAIL regression
checks. Improve one major factor at a time; no automatic ESKF runs are required
for these new experiments. Historical reproduction commands may still include
ESKF cases and do not define the active scope.

**Specific experiments and safeguards.** Identify calibration/time-offset modes
that the available motion actually excites; a single Doppler radar does not
observe arbitrary angular velocity. Compare gyro increments and radar-derived
turn information where geometry is reliable, and distinguish transport delay
from physical extrinsics. Any reference-assisted or AHRS-assisted diagnostic
must be labelled oracle-assisted and cannot become a core estimator input.
Camera/IMU calibration time shift is not radar/IMU synchronization. Obtain RTK
quality/antenna-offset metadata through small exports where possible; do not
fetch a full multimodal bag just to inspect metadata without a size/scope decision.
If full pose reference remains unavailable, keep position/course proxies and do
not fabricate attitude or full pose RPE. RTK altitude disagreement alone cannot
identify radar versus gyro/gravity faults.

Use separate diagnostics for vertical radar velocity bias, tilt error, initial
accelerometer/gyro bias and timing. Do not flatten trajectories or presume every
radar point below a nominal ground plane is noise: ground returns can provide
vertical information. Analyze degeneracy after robust weighting, not just raw
point count. Examine threshold sensitivity/temporal structure before interpreting
the 32.32% Doppler-outlier proxy as a traffic statistic or covariance calibration.
SNR-only WLS and vendor denoise flags remain diagnostic until their meaning and
uncertainty are established. No learning or object-tracking system is needed for
the first robust-estimation improvements.

Vehicle-frame lateral/normal constraints require a verified rigid vehicle frame,
finite uncertainty and a defined reference point. Account for angular-rate lever
velocity, slopes, suspension and slip; relax or reject the constraint where these
assumptions fail. Wheel exports can cross-check longitudinal speed/yaw rate only
after verifying units, scale, track geometry and slip; using them for inference
is a separately labelled additional-sensor method, not hidden radar–IMU aiding.
Finite normal/lateral proxy constraints are implemented as conditional development
experiments described above; none is promoted without verified vehicle geometry.

**Protocol and success criteria.** Urban A0 is development data: contiguous
prefix/tail or blocked comparisons support controlled experiments, not a new
claim of unseen validation after its full trajectory has already been inspected.
Predeclare calibration/tuning intervals and freeze each candidate before the
next validation recording. All methods in a comparison share initialization,
measurement availability, reference interval and permitted inputs. Report yaw-only
and SE3 ATE, 1/10-s position increments, endpoint and sustained height error,
travel-course proxy where supported, innovation/uncertainty diagnostics, radar
coverage/gate acceptance, outage error/recovery, maximum position steps and
runtime. Full pose RPE/attitude metrics require an independent pose reference.
Preserve negative results; neither error cancellation at the endpoint nor a lower
ATE with multi-metre state jumps meets the success criterion. Set numerical
acceptance margins once reference uncertainty is characterized, before scoring
new candidates, rather than invent precision unsupported by the present RTK export.

**Execution/resources.** Reuse the existing dataset/geometry/estimator/evaluation
modules and MSC runners; no new framework or repository restructuring. Begin
changes with synthetic tests and a 300-scan smoke test, then the complete 1,513-scan
recording. Current full 52-case suite takes about three CPU minutes; benchmark
new work rather than assuming its cost. Use CPU/one BLAS thread and streaming
scans; no GPU is required for planned classical experiments. Retain the 40 GiB
budget, filesystem reserve and bounded downloads/jobs; inspect size/quality
before any additional sensor acquisition. No new data download is required for the current diagnostics. MSC1 remains
partly unresolved; MSC2 sensitivity and initial MSC3 diagnostics are reported above.

The table below records the already completed foundation; it is not the new
primary-dataset priority queue.

| Stage | Status | Acceptance criteria / next action |
| --- | --- | --- |
| M0: reproducibility foundation | Validated | Pinned environment; four install/CLI/numerical/plot smoke tests; lint, format, build, and isolated wheel install pass |
| M1: automotive data audit | Pilot inputs and reference checked | Archives verified, frames/coverage checked, Doppler sign supported; residual timing and initialization checks continue into M3 |
| M2: Doppler velocity | Pilot comparison implemented | OLS, justified WLS, RANSAC/refit, Cauchy/Welsch IRLS; synthetic validation then real-data smoke test |
| M3: trajectory baselines | Pilot implemented and tested | Radar/gyro integration and inertial dead reckoning; turning/lever-arm tests and real trajectory diagnostics |
| M4: loose ESKF | Implemented; pilot comparison negative at default settings | 15-dimensional error state; verified Jacobians/covariances; dropout tests and fair comparison with M3 |
| M5: constraints and transfer | Candidate-v1 frozen; matched three-recording and masked-radar studies validated on development data | Fresh sensor data needed; assess reference gaps before long-route evaluation; non-holonomic and independent height aiding remain conditional |

Validated M0 runtime: CPython 3.12.16, NumPy 2.5.5, SciPy 1.18.1, Matplotlib
3.11.2, pytest 9.2.0, and Ruff 0.17.5, resolved in `uv.lock`. Four tests pass:
installed CLI, missing-path error handling, linked numerical/SO(3) operations,
and headless PNG generation. Ruff lint/format, lock consistency, installed
dependency compatibility, source/wheel builds, and an independent wheel import
and CLI run outside the checkout pass. Distribution contents were inspected:
no datasets, caches, or third-party clones are included. These checks establish
runtime readiness only, not scientific estimator validation.

The pilot recording and TLS reference are installed. OLS, Doppler-only WLS,
RANSAC, Cauchy and Welsch IRLS are implemented and compared on this development
sequence. Radar/gyro and IMU-only reconstruction are implemented on the pilot; independent-recording noise/calibration validation is recorded below. The initial source was a console placeholder; no redundant research
implementation required archiving. Existing reports, paper, and third-party
documentation clones remain in place. The root Git repository has no commits;
do not represent the initial working tree as a versioned baseline.

## Data, sequences, and provenance

Raw inputs remain immutable under `data/raw/`; derived files use
`data/processed/`; outputs use unique `results/<experiment-id>/` directories.
External data roots must also be configurable. References are accessed only by
evaluation code. Dataset documentation is evidence about intended formats,
not proof of the contents or integrity of an acquired sequence.

### Secondary SNAIL-Radar benchmark roles

| Sequence | Role | Metadata |
| --- | --- | --- |
| `20231208/data1` | Development pilot | SUV; clear/day; 275 m, 147 s; Starlake Tower |
| `20240113/data1` | Frozen-model validation completed; now revised-protocol development | SUV; clear/day; 541 m, 214 s; Starlake Tower |
| `20231213/data1` | Frozen short test completed; post-test initialization/drift diagnostics | SUV; light rain/night; 276 m, 126 s; Starlake Tower |
| `20231201/data3` | Deferred secondary development; sensor data absent | SUV; clear/day; 4,631 m, 946 s |
| `20231213/data2` | Deferred secondary reserve; sensor data absent | SUV; light rain/night; 4,603 m, 938 s |
| `20240123/data2` | Deferred stress test | SUV; highway/tunnel; 8,539 m, 1,743 s |

Sequence metadata come from the local documentation clone at commit `39b7f20`.
These are retained secondary benchmark/reserve roles; they are not acquisition
commitments under the MSC-first plan. Inputs/reference QA still govern use. Any substitution or split
change must be documented before tuning or evaluating it. Repeated routes are
not geographically independent; report that limitation. No frame-level random
splits. Calibration and tuning use development data; validation chooses settings;
held-out tests assess frozen settings.

SNAIL supplies sensor folders and ROS1 bags. Intended inputs include binary PCD
radar scans, IMU text with acceleration (m/s²), gyro (rad/s), timestamps (seconds),
and `tf_static.launch`. Nominal radar rates are 15 Hz; X36D and MTi3DK IMUs
100 Hz, ZED IMU 400 Hz. Verify measured rates rather than assuming them.

Start with ARS548 detections and MTi3DK raw acceleration/gyro if the pilot audit
confirms their usability. ARS548 provides Doppler and angular standard-deviation
fields. Compare Oculii raw `pcl` as an additional radar when feasible. Treat
Oculii `enhanced` as a separate input condition: proprietary aggregation,
history/correction flags, and cross-frame correlation need investigation.
Do not pool radars or substitute clouds silently.

SNAIL's body origin is the XT32 lidar with forward/left/up axes; Oculii Cartesian
coordinates are forward/left/up, unlike its native angular frame. Exact per-run
extrinsics and Doppler signs require verification. Raw inertial channels may be
used; quaternions and GNSS/INS solutions must not become estimator inputs.

Prefer TLS references (`ref_tls_T_xt32.csv`) where available. They describe the
XT32 pose/velocity and require origin/frame conversion. TLS coverage on long
routes can be limited to beginning/end segments. Full PGO and GNSS/INS references
are separate products with distinct accuracy and shared-sensor limitations.
Published residual timestamp corrections are already applied to released data
and references: verify versions and never apply them twice.

### NTU4DRadLM transfer

Documentation clone: `9f95475`. The full multimodal collection is approximately
50 GB; it is not locally installed. `cp`, `garden`, and `nyl` are handcart runs;
`loop1`, `loop2`, and `loop3` are car runs. Use `loop2` as the first automotive
transfer test and `loop3` for confirmation. Reserve both from tuning initially.
Defer `garden` and `loop1`: subsequent literature reports large IMU and radar
gaps respectively. Confirm actual release integrity before making exclusions.

Bags contain radar `PointCloud` topics and raw Livox/VectorNav IMU channels;
calibration and `gt_odom.txt` are supplied separately. The reference is derived
from SLAM/graph correction, so discontinuities, derivative noise, and shared-IMU
errors must be investigated. Do not copy undocumented coordinate corrections
from external implementations.

### Mandatory M1 audit

Retain input identifiers, sizes/hashes, calibration/reference versions, fields,
units, coordinate directions, header vs record timestamps, monotonicity,
duplicates, rate distributions, gaps, overlap, clipping/invalid data, and
stationary intervals. Verify whether motion compensation or temporal aggregation
is present. Associate/interpolate within supported time intervals only; do not
bridge sensor outages or extrapolate references. Set gap tolerances after
inspecting sampling and freeze them before evaluation.

## Frames, measurement model, and estimator design

Use SI units. Define world `W`, IMU-centered body `B`, radar `R`, and an explicit
vehicle constraint point/frame `V`. `R_WB` maps B vectors into W; `R_BR` maps R
vectors into B. `ell_BR_B` points from the IMU origin to radar, expressed in B.
World z is up and gravity is `[0, 0, -g]` with the configured local magnitude.
Store rotations as proper matrices internally; quaternion interchange order
is explicitly `qx, qy, qz, qw`. Do not conflate dataset body and IMU origins.

With positive-away Doppler `d_j`, static target unit direction `u_j_R`, raw gyro
`omega_m_B`, gyro bias `b_g_B`, and IMU-origin world velocity `v_B_W`:

```text
v_R_R = R_BR.T @ (R_WB.T @ v_B_W + cross(omega_m_B - b_g_B, ell_BR_B))
d_j   = -u_j_R.T @ v_R_R + noise_j
```

Validate the sign from actual data. Assumptions: rigid calibrated extrinsics,
static-scene inliers, correctly synchronized observations. A scan estimates
radar-origin translation, not arbitrary 3D angular velocity. Transform it to
the IMU origin before integration/fusion; include lever-arm uncertainty where
material. Angular errors make the scan problem errors-in-variables.

Use SVD/QR solves, report rank/singular values and weak directions, and flag
degenerate scans explicitly. Robust influence weights are not inverse physical
variances. WLS must use a justified noise model, not arbitrary power weighting.
Account for angle uncertainty and enhanced-cloud correlation before claiming
calibrated velocity covariance. Do not use explicit matrix inverses.

Trajectory baseline: integrate full SO(3) gyro orientation, initialize tilt and
gyro bias from verified stationary raw measurements, set initial yaw as a gauge,
and initialize velocity from radar unless verified stationary. IMU-only dead
reckoning shares a documented initialization policy. Any reference-assisted
initialization is a separate, explicitly labeled oracle experiment.

ESKF nominal state: position, world velocity, body-to-world rotation, gyro bias,
and accelerometer bias. Error state is 15-dimensional. Derive and document the
perturbation/Jacobian convention before implementation. Use stable covariance
updates; propagate inertially with growing uncertainty during radar outages.
Non-holonomic constraints use finite uncertainty at the defined vehicle point;
stops are detected using radar/raw IMU, never ground truth. Global position and
yaw are gauges; bias/calibration observability requires excitation analysis.

Implementation remains a small Python package: dataset adapters; geometry;
velocity/trajectory/ESKF functions; shared metrics and plots; thin CLI and
configuration files. No framework, factories, duplicate pipelines, or full ROS
installation is required. NumPy/SciPy/Matplotlib are runtime dependencies;
pytest/Ruff are development tools. Add ROS-independent `rosbags` only when bag
ingestion is needed and GTSAM only after a smoothing decision.

## Evaluation and experiment records

Use identical inputs, reference product, valid intervals, initialization, and
association for each controlled method comparison. Changing a major input is
a separate ablation. Never clean reference data solely by estimator agreement.
Keep raw and corrected references and their masks distinguishable.

Report per sequence:

- Velocity component/vector RMSE and MAE, speed error, bias, and tails.
- Translation ATE after one rigid SE(3) alignment without scale; horizontal
  results separately. RPE at 1 and 10 seconds; relative translation/rotation
  drift over 100 and 500 m where supported. Freeze exact association and segment
  sampling in the metric implementation before the first evaluated experiment.
- Initial-pose-aligned final position drift and heading error; failures,
  availability, dropout recovery; valid duration and reference coverage.
- Median/P95 latency, total runtime, peak memory, and hardware/thread settings.
- Ten fixed seeds for stochastic RANSAC and paired comparisons with temporally
  blocked uncertainty summaries; no independent-frame uncertainty assumptions.

Do not bridge reference gaps or independently align fragments to hide drift.
Endpoint-only reference tests are reported separately from continuous-reference
ATE/RPE. Claim improvements only beyond stochastic/reference variation, with
failure rates disclosed. No fixed absolute odometry accuracy target is assumed
before reference and baseline quality are established.

Every meaningful run retains resolved configuration, seed, data/calibration/
reference versions, revision and dirty status (or source hashes before a first
commit), initialization and masks, runtime/resources, numeric metrics, and plots.
Outputs must not silently overwrite previous experiments.

Validation proceeds from known synthetic solutions to small real smoke tests
and then held-out sequences. Cases include rest, straight motion, constant-rate
turns, moving-target outliers, noise, rank deficiency, bias, timestamp offsets,
and dropouts. Verify rotations, lever arms, finite-difference Jacobians, and
covariance symmetry/PSD. Inspect numerical outputs and figures, not only exit
status. Maintain regression tests for verified baselines.

## Resource policy and conditional extensions

Initial inspected hardware: i7-1255U (12 logical CPUs), approximately 15 GiB RAM,
129 GiB free of a 225 GiB project filesystem. Available RAM was about 7.8 GiB.
Intel graphics are visible in sysfs; no usable GPU runtime was established.
`/tmp` is RAM-backed (about 7.7 GiB); do not extract datasets there.

Use CPU processing with one worker and bounded BLAS threads initially; target
less than 4 GiB process memory. Current acquisition+processing budget is 40 GiB
(user increased it from 20 GiB on 2026-11-16), including archives, extraction,
caches, and results. Urban A0 radar/navigation/calibration acquisition is authorized
with a separate 1 GiB cap; no full bag or Loop recording is authorized by that scope. Keep at least 10% of the
target filesystem free, preferably at least 10 GiB. Inspect free disk/RAM before
each intensive stage and periodically during long jobs. Preserve existing data.

After M0, the project environment occupied about 288 MiB and caches/interpreter/
isolated wheel-check environment about 635 MiB (hard-linked content may overlap).
The target filesystem still had about 129 GiB free; no recordings were acquired.

Determine exact remote sizes before downloading. Prefer separate radar/IMU/
calibration/reference files. Ask before unknown/large acquisitions, exceeding
the current 40 GiB budget, or running a job projected beyond 30 minutes. Benchmark
pilot timing before extrapolating full runs; no runtime claim is validated yet.

After M5, diagnose the remaining error before selecting an extension:
poor geometry/scan compression may justify tight Doppler filtering; temporal
relinearization may justify a 5-second robust fixed-lag smoother with IMU
preintegration; consistent held-out bias may justify offline calibration;
complementary radar baselines may justify multi-radar fusion. A dense smoother
requires bounded bearing-stratified detections and a cap sensitivity study.
Stop adding methods if the evidence does not justify complexity.

## Evidence, limitations, and references

The saved two-dataset HTML report describes unavailable notebooks S1/S2/N1/N2.
It reports SNAIL handheld speed MAE of 0.148 m/s (RANSAC), 0.146 (Cauchy IRLS),
and 0.063 after scalar calibration; NTU handcart vector errors near 0.085 m/s.
It also reports SNAIL speed bias and NTU reference discontinuities. These are
historical, unverified claims, not reproduced results. The metrics differ and
neither recording establishes automotive trajectory performance. ML remains
deferred; source recovery was unavailable according to the user.

### Verified pilot input audit and preliminary velocity diagnostic

The user supplied `data1.zip`; the embedded calibration identifies
`20231208/data1`, consistent with its Unix timestamps. The original archive
(2,272,910,610 bytes) is preserved at
`data/raw/snail/archives/20231208-data1.zip` with SHA-256 and extraction manifest.
All ZIP CRCs passed. The complete sensor export (5,567,466,094 uncompressed bytes)
is under `data/raw/snail/20231208/data1/`; original sensor layout is preserved.
The sensor archive contains no TLS/PGO trajectory; a separate reference archive
is now installed (see below). GNSS/INS fixes and ZED odometry
remain separate raw products and were not used as estimator inputs or truth.

The latest checked run is `results/20261116-snail-20231208-data1-audit-03/`:
`audit.json` records source/input metadata hashes, archive provenance, transforms,
configuration, versions, threads, runtime/memory, and per-field/timing statistics;
CSV files retain every scan's velocity/status and conditioning; the diagnostic
PNG was visually inspected. Existing run directories cannot be overwritten.

| Stream | Samples | Median / average rate (Hz) | Maximum timestamp gap (s) |
| --- | --- | --- | --- |
| ARS548 | 2,588 | 19.05 / 17.94 | 0.5000 |
| Oculii pcl | 2,119 | 15.00 / 15.00 | 0.0855 |
| Oculii enhanced | 2,119 | 14.32 / 15.00 | 0.1300 |
| MTi3DK | 12,545 | 100.00 / 88.80 | 0.0248 |
| X36D raw IMU | 14,718 | 100.00 / 100.00 | 0.0110 |
| ZED raw IMU | 48,197 | 401.91 / 341.09 | 0.0224 |

All radar indexes exactly match their files and increase strictly; all used
radar fields and raw IMU channels are finite. All 6,826 scans have full-rank OLS
geometry, which does not guarantee reliable velocity. ARS548 has 40 intervals
longer than three median periods (a descriptive diagnostic, not an exclusion
rule). Do not assume the documented nominal 15 Hz rate. The MTi3DK rate deficit
requires integration at actual timestamps; do not resample by sample number.

ARS548 `doppler_std` is constant at 0.25 m/s in every detection: Doppler-only WLS
is algebraically identical to OLS here. Angle-dependent uncertainty remains to
be modeled. Oculii pcl has 913,593/1,829,784 detections with nonzero
`historyFrameFlag`; it cannot be assumed to contain independent instantaneous
returns. Enhanced flags differ and do not establish absence of aggregation.

Cauchy IRLS uses OLS initialization, scale 0.25 m/s, at most 50 iterations and
relative velocity-step tolerance 1e-7, without sigma weighting. The scale is an
exploratory setting, not tuned or validated measurement uncertainty. It converged
on all 2,588 ARS548 scans. OLS radar-z velocities range from -12.85 to 4.30 m/s;
Cauchy ranges from -0.321 to 0.104 m/s. This is a numerical suppression of spikes,
not demonstrated accuracy improvement. Doppler sign remains a hypothesis pending
independent validation. Residual-driven filtering alone cannot establish truth.
The run took 7.81 s with approximately 269 MiB peak RSS including plotting,
on this machine with one numerical-library thread; this is end-to-end audit
cost, not estimator-only latency. Fifteen automated tests pass, including binary
parsing, bad timestamps, transform direction, synthetic velocity/sign recovery,
rank loss, outlier robustness, IRLS nonconvergence, and end-to-end failed-scan and
output-preservation behavior.

### TLS reference and first quantitative development comparison

`ref_trajs.zip` is preserved under `data/raw/snail/archives/`, with SHA-256
`e9440761caa641280388c53779268948a1f2bb9d29fbda90c7eeaaa52aeb644d` and verified
ZIP CRCs. Its 618,757,155 uncompressed bytes are under `data/raw/snail/ref_trajs/`,
retaining the archive's `fwd_bwd_loc/` layout. The pilot reference is
`fwd_bwd_loc/20231208/data1/ref_tls_T_xt32.csv`; its matching `deviations.csv`
reports forward-vs-average localization differences, not absolute truth error.

The reference has 1,403 finite, strictly increasing samples over 140.200 s,
with approximately 0.100 s periods and unit xyzw quaternions. Position deviation
median/max is 0.00615/0.0662 m; rotation deviation max 0.00302 rad; velocity
deviation max 0.157 m/s. Reference position differentiation differs from the
provided velocity by 0.0143 m/s median and 0.0531 m/s P95. Preserve it unchanged;
no estimator-dependent cleaning or extra timestamp correction was applied.

Evaluation-only reference conversion uses world-from-lidar quaternion Slerp,
linear interpolation of the provided world velocity, and reference angular
increments at interval midpoints. Transform to the radar origin by the published
lidar/radar extrinsics, including omega cross lever arm, then express in radar
axes. Association excludes unsupported endpoints and bracketing/adjacent gaps
above 0.2 s (two measured reference periods); no extrapolation. Of 2,588 ARS548
scans, 2,505 are supported and 83 excluded; no reference quality samples were
removed. All methods use exactly the same finite positive-range detections
with positive Doppler sigma. Reference data never enter a velocity solver.

The first pilot result is in `results/20261116-snail-velocity-reference-01/`:

| Method | Vector RMSE (m/s) | Mean vector error (m/s) |
| --- | --- | --- |
| OLS | 0.61084 | 0.27720 |
| Doppler-only WLS | 0.61084 | 0.27720 |
| Cauchy IRLS | 0.07571 | 0.05926 |
| Welsch IRLS | 0.07550 | 0.05888 |
| RANSAC/refit, seed 0 | 0.08385 | 0.06433 |

Every method succeeded on the same 2,505 scans. Robust scales and RANSAC
threshold are fixed at 0.25 m/s; IRLS uses OLS initialization, 50 iterations
maximum and relative velocity-step tolerance 1e-7. RANSAC uses 100 three-point
samples per scan, largest consensus, residual tie-break, and one inlier refit.
Doppler-only WLS is identical to OLS because sigma is constant. Cauchy's opposite
Doppler sign has 3.981 m/s mean vector error vs 0.0593 with the selected physical
sign, supporting the positive-away convention. No scale, timing, or extrinsic
parameters were fitted. The first comparison took 11.50 s end-to-end; individual
estimator latencies are recorded separately. The error plot was inspected.

These are development results from one sequence and one reference product.
They support robust outlier handling here; they do not establish superiority
of Welsch over Cauchy, automotive generalization, or calibrated uncertainty.
The ten-fixed-seed replication is stored separately under
`results/20261116-snail-velocity-reference-10seeds/`; its `summary.json` aggregates
stochastic variation and per-seed failures. All ten runs succeeded on all
2,505 supported scans. RANSAC vector RMSE is 0.083809 ± 0.000298 m/s
(mean ± sample standard deviation across seeds); deterministic metrics match
across runs. A source snapshot matching all per-run source hashes is retained
with the repetition results because the repository has no commits. Nineteen
automated tests, Ruff checks, and source/wheel builds pass. Results remain untracked outputs;
configuration/source/input hashes accompany each run.

The M3 baselines below implement radar/gyro and IMU-only reconstruction with
actual timestamps, stationary initialization and explicit radar-dropout handling. Angle-aware WLS requires an explicit bearing-noise
model; Doppler-only WLS adds no information on this sequence. Residual timing
sensitivity, uncertainty, held-out sequences, and ESKF remain to be evaluated.
Use MTi3DK as the primary IMU; do not silently replace it with X36D. Approximately
124 GiB remains free; raw sensor/reference archives and extraction occupy about
8.1 GiB, within the 20 GiB pilot budget. No additional datasets were downloaded.

### Comparison with historical velocity results

The saved HTML report is unverified historical evidence, not a regression test.
It used handheld SNAIL `20230920/data1` / Oculii enhanced and slow NTU `cp` /
Oculii; the current pilot is SUV SNAIL `20231208/data1` / ARS548. References,
platform motion, detection processing, noise, calibration and evaluation masks
also differ. Cross-recording numbers do not establish causal method improvement.

| Method | Old SNAIL speed MAE | Old NTU mean vector error | Current mean vector error |
| --- | --- | --- | --- |
| OLS | 0.160 | 0.086 | 0.2772 |
| RANSAC | 0.148 | 0.085 | 0.0643 (seed 0) |
| Cauchy | 0.146 | 0.085 | 0.0593 |

All entries are m/s. Old SNAIL's fitted-scale RANSAC speed MAE was 0.063 m/s;
no scale was fitted in the current comparison. Old speed MAE, mean vector
error, and current vector RMSE are distinct metrics. The supported conclusion
is that robust fitting has a larger effect on the current pilot than was
reported for those earlier scenes. Old claims about scale bias and ML remain
unverified. WLS equivalence here follows the actual constant sigma field.

### M3 radar/gyro and inertial dead reckoning

Estimator interfaces accept only raw IMU channels, framewise radar velocities,
and rigid extrinsics. References are loaded for evaluation after unaligned
trajectory outputs have been saved. Fused orientation columns are discarded.
Raw output NPZ files retain IMU-origin positions, world-from-IMU xyzw rotations,
actual timestamps, and radar measurement age. Source snapshots/input hashes,
initialization, environment, Git state and configurations accompany each run.

Initialization uses the first 10 s of MTi3DK acceleration/gyro and Cauchy radar
velocity as a stationary check, then begins evaluation after warmup. Gates
fixed for this pilot are gyro std-norm <=0.01 rad/s, accel std-norm <=0.2 m/s²,
and radar speed P95 <=0.05 m/s; this recording passes. Gyro bias is
[-0.0195557, 0.0180062, 0.00499263] rad/s. Initial tilt aligns mean specific force
with up; yaw is a gauge. With g=9.80665 m/s², a gravity-magnitude consistency
correction is applied to acceleration. This cannot identify tangential accel
bias separately from tilt and is not a full accelerometer calibration.
All compared methods share this initialization and zero initial velocity.

Use midpoint SO(3) gyro propagation with actual dt. Transform radar-origin
velocity into the IMU frame and subtract omega cross radar lever arm before
world rotation. The baseline predicts constant radar-axis velocity between
arrivals, with gyro rotation continuing at IMU rate. This is explicit model
propagation, not interpolation of missing observations. Updates occur at the
first IMU sample at/after radar arrival. Stop on IMU gaps >0.03 s or radar age
>0.6 s; these are development limits, not validated uncertainty bounds. The
observed maximum age is 0.4924 s; 2.13% of IMU timestamps have age >0.15 s.
No outage intervals were silently removed or independently realigned.

IMU-only integrates midpoint specific force minus consistency correction,
plus world gravity; velocity and position start at zero. It uses the same raw
gyro orientation and no external motion updates. Radar trajectories do not
integrate accelerometer translation and have no tilt/yaw/bias feedback.

Evaluation transforms the reference from lidar to IMU origin. Samplewise ATE
uses one fitted SE(3), no scale; initial-pose metrics use the first reference
pose only for evaluation alignment. Both are reported to expose drift hidden
by global alignment. RPE uses exact 1 s / 10 s intervals at 1 s start spacing,
with linear positions and Slerp rotations. Heading is wrapped azimuth of the
IMU x-axis. Horizontal error and signed vertical final error are separate.
All methods cover 11,583 IMU timestamps, 130.412 s and 274.616 m reference path.

Pilot seed-0 results (`results/20261116-snail-trajectory-01/`):

| Method | SE3 ATE RMSE (m) | Initial-pose final error (m) | Final horizontal error (m) |
| --- | --- | --- | --- |
| OLS / Doppler-only WLS | 1.651 | 4.646 | 1.098 |
| Cauchy | 0.998 | 3.155 | 0.258 |
| Welsch | 1.140 | 3.624 | 0.314 |
| RANSAC seed 0 | 1.276 | 4.036 | 0.297 |
| IMU-only | 192.062 | 723.214 | 722.966 |

Cauchy's horizontal trajectory RMSE is 0.690 m, essentially the same as OLS's
0.696 m on this run, despite the large framewise 3D velocity improvement. Its
signed final vertical error is +3.144 m and dominates final 3D drift (1.149%
of distance). Shared final heading error is +0.283 degrees. Cauchy's 1/10 s
translation RPE RMSE is 0.0658/0.5397 m. Welsch's slightly better framewise
velocity RMSE did not produce the best integrated trajectory. Do not flatten
height or apply scale correction to conceal drift. Bias and attitude errors
are candidates for controlled diagnosis, not established causes from this
comparison alone. IMU-only drift is consistent with the vulnerability to bias
and tilt; synthetic rest and acceleration tests validate its integration.

`results/20261116-snail-trajectories-10seeds/` repeats reconstruction using all
ten stored RANSAC velocity seeds; each subdirectory has a full source snapshot,
metrics, raw trajectories and a plot; representative plots were inspected. Its summary retains repeated
trajectory variation. RANSAC SE3 ATE RMSE is 1.2836 ± 0.0112 m
(mean ± sample standard deviation); deterministic methods are controls. These are development
results only; no held-out accuracy claim is made. Twenty-four tests pass,
including turning/lever-arm integration, stationary tilt/bias, constant
acceleration, explicit dropout rejection, and metric rigid invariance with
scale error preserved.

Next: diagnose vertical velocity/attitude sensitivity and dropout effects with
controlled ablations; introduce physically justified geometry/measurement
covariance before loosely coupled ESKF. Retain these fixed baselines and test
on the reserved recordings when available. No GNSS/lidar/camera inference or
new learned method is warranted by these results.

### Vertical drift, dropout sensitivity, and covariance development

Latest reproducible experiment: `results/20261116-snail-sensitivity-04/` (CLI
`sensitivity`). The matched diagnostic integrator reproduces the previous
Cauchy trajectory within 2.2e-8 m. Source snapshots, input/archive provenance,
configuration, diagnostics NPZ and plots accompany the JSON report. Source
02 fixed an output-key collision in preliminary 01 that mislabeled injected
burst duration; 03 adds deviation-from-baseline metrics to distinguish added
error from accidental cancellation; 04 also checks gyro lever-arm uncertainty.
Earlier generated outputs remain preserved and are not active conclusions.

Four matched cases distinguish measured velocity and orientation contributions:

| Diagnostic case | Final vertical error (m) | SE3 ATE RMSE (m) |
| --- | --- | --- |
| Baseline measured radar + raw gyro | +3.144 | 0.998 |
| ORACLE reference orientation only | +2.788 | 0.895 |
| ORACLE reference velocity only | +0.313 | 0.174 |
| ORACLE both | -0.028 | 0.073 |

Oracle cases are evaluation-only diagnostics, not additional viable estimators.
They retain radar timing/hold policy and raw-gyro lever correction. Reference
velocity/orientation are interpolated by the existing reference adapter; its
velocity and pose derivative are not exactly identical. Thus oracle-both need
not integrate to zero error. On this recording measured radar velocity error
is the principal contributor to vertical drift; orientation also contributes.
The reference-frame vertical velocity error averages +0.0216 m/s. These
ablations do not distinguish Doppler/elevation bias, mounting error, temporal
processing, or correlated returns. Do not fit a vertical bias or flatten height
on the full evaluated sequence. Bias correction requires separate development
and validation recordings and excitation/observability checks.

Dropout protocol: remove all radar frames in bursts of 0.25/0.5/1/2/5 s starting
20/50/90 s after reconstruction start; separately remove 10/30/50% of frames
with seeds 0..9. Keep time interval, initialization, gyro and reference unchanged.
Use explicit constant-body-velocity prediction during missing observations;
report age violations of the operational 0.6 s limit rather than hiding them.
Long-hold trajectories are stress diagnostics only: the operational baseline
still raises beyond its age cap. No ZOH value is a new radar observation.

Maximum horizontal change relative to the no-injection baseline ranges from
0.003–0.014 m for 0.25 s bursts, 0.019–0.050 m for 0.5 s, 0.023–0.198 m for 1 s,
0.081–0.787 m for 2 s, and 0.610–6.353 m for 5 s. These depend on motion phase;
final reference error can even decrease by cancellation and is not evidence
that losing measurements helps. Random 10/30/50% removal gives final horizontal
error mean ± sample SD of 0.273±0.039 / 0.337±0.048 / 0.465±0.156 m. The 0.6 s
operational age cap is violated in 1/7/10 of those ten runs respectively.
ESKF must propagate IMU state/covariance during outages and update only on fresh
radar frames; it must not repeatedly fuse a held velocity as independent data.

Covariance candidate implemented in `uncertainty.py`:

```text
sigma_eff_j² = sigma_d_j² + (v·du/daz_j)² sigma_az_j²
                         + (v·du/del_j)² sigma_el_j²
K = (U.T W U)^-1 U.T W          [computed by SVD, not explicit inverse]
C_cond = K diag(sigma_eff²) K.T
```

Here W is fixed Cauchy influence, NOT inverse physical noise variance. This is
conditional propagation assuming independent detection noise and frozen
weights/bearings, not the full sampling covariance of an M-estimator. It excludes
weight-selection variability, common calibration bias and temporal correlation.
Angular standard deviations are interpreted as radians, consistent with the
magnitude and ARS548 coordinate processing; exact SNAIL-export conversion/unit
provenance remains to be verified before claiming physical calibration. Range
uncertainty does not directly enter a direction-only Doppler model.

Finite-difference bearing Jacobians, independent-noise Monte Carlo, weak-elevation
geometry, and PSD/lever-arm transport tests pass. Robust covariance must remain
an explicit approximation: inverse IRLS Hessian alone is not justified.
For an IMU-origin measurement, rotate C_cond and add `[ell]_x Q_gyro [ell]_x.T`
under independence of sample errors. Gyro-bias state uncertainty belongs in the
measurement Jacobian/state covariance and must not be counted again in R.
Shared gyro noise in propagation and lever correction needs correlation handling
or an explicitly bounded approximation; calibration uncertainty is separate.
Using the initial stationary gyro sample covariance as a development proxy, the
lever-arm gyro term is at most 0.166% of the expanded radar covariance in the
worst normalized eigen-direction. This supports a small-term approximation on
this pilot only; it does not validate neglecting all process/measurement
correlations during dynamic driving.

A conservative DEVELOPMENT candidate is R = alpha*(C_cond+diag(floor_variance)).
Floor variances are max(first-half component MSE minus mean C_cond diagonal,0),
then alpha is at least one and fitted to the first-half 95th percentile of
squared Mahalanobis reference errors. Fit only before the temporal midpoint:
1,330 calibration scans; diagnose on the remaining 1,175. This is a contiguous
within-development-sequence check, not independent held-out validation. No mean
bias is subtracted. Reference error is part of these empirical diagnostics.

Fitted floor variances are [0.000362,0.001817,0] m²/s² and alpha=1.0533.
On the second half, nominal 95% ellipsoid coverage is 85.3% with C_cond alone
and 96.0% with expansion. Expanded median std is [0.0248,0.0567,0.1662] m/s;
vertical uncertainty is deliberately conservative. Component coverage is
[96.7%,96.4%,100%]. These percentages are descriptive; no independent-frame
confidence intervals are claimed. Lateral reference errors have correlation
0.659 at 0.5 s lag and mean bias -0.0274 m/s on the second half. Covariance
inflation does not remove bias or make repeated errors independent. The model
is suitable for controlled ESKF development, not yet a validated noise model.

Next ESKF gate: freeze this covariance candidate and retain full matrices;
reject invalid/nonconvergent/degenerate scans, preserve gyro noise/cross-correlation
assumptions, propagate through outages, and inspect innovations/serial correlation
and uncertainty on untouched recordings. Do not add online extrinsic/scale or
radar-bias states before an observability study. Verify angular-std export units.
Twenty-nine tests validated that stage. ESKF pilot results are recorded below;
its candidate covariance remains unvalidated on independent recordings.

### Data requirements after these diagnostics

A new dataset family is not needed for the next ESKF pilot: existing ARS548,
raw MTi3DK and TLS reference suffice for derivation, synthetic tests and local
smoke tests. Additional independent recordings ARE needed before claiming a
calibrated covariance or estimator improvement. Priority is the already reserved
SNAIL `20240113/data1` validation recording, then `20231213/data1` held-out
rain/night test. References and required sensor inputs for both are now installed
and evaluated below. Prefer radar/IMU/calibration-only extraction and check
archive/extraction sizes against the resource policy.
Do not retune on the held-out test or delete existing archives to make room.
Current raw storage is about 19.44 GiB with about 113 GiB filesystem space free.
Including environments/cache/results, the user-supplied third archive raises
the footprint to roughly 21 GiB, exceeding the initial 20 GiB pilot allowance.
This task-specific expansion preserves the supplied ZIP and extracts only
43.6 MiB; it does not authorize further acquisitions. Larger future acquisition
requires an explicit budget decision even though the filesystem has capacity.

The acquisition ordering described at this historical stage is superseded by
the MSC-first work plan. NTU remains a possible later cross-platform benchmark;
no further NTU/SNAIL acquisition is currently prioritized. Existing original
results and data are retained for regression and transfer checks.

### M4 IMU/radar/ESKF comparison and remaining drift

Latest experiment: `results/20261116-snail-fusion-05/`, reproducible via CLI
`fusion` and `configs/eskf_pilot.toml`. Intermediate exploratory outputs remain
preserved. All estimators cover the same 11,583 timestamps / 130.412 s /
274.616 m reference path, use fixed extrinsics, and have no fitted scale/time
shift. Outputs retain unaligned trajectories, source snapshots and input hashes.
TLS is loaded only after non-oracle estimators finish and outputs are saved;
reference-assisted regressions and ORACLE cases are separately labeled.

Information and initialization policy:

- IMU-only: raw accelerometer/gyro, zero initial velocity, 10 s stationary
  initialization. Bias/tilt values use raw IMU only; the stationary interval is
  a fixed protocol assumption previously checked in the input audit.
- Radar-only: ARS548 Cauchy Doppler translation plus 2D consecutive-scan ICP yaw.
  No raw IMU channels or reference orientation enter it. Roll/pitch are fixed;
  3D Doppler velocity is retained (height is NOT clamped). Point clouds are
  transformed by mounting calibration, filtered to 3–60 m and static Doppler
  residual <=0.5 m/s, then voxelized at 0.5 m. ICP uses Doppler translation
  initialization, a 2 m nearest-neighbor gate, 70% trimming, and <=30 iterations.
  Eighteen of 2,504 pairs reach the iteration cap; estimates are retained and
  flagged, not silently declared converged. This baseline uses scan geometry
  unavailable to the loosely coupled ESKF; it is not Doppler-only orientation.
- Radar–gyro: preserve the earlier baseline with shared raw-IMU initialization,
  gyro SO(3) propagation and Doppler translation, with rotational lever arm.
- ESKF: raw inertial propagation plus fresh Cauchy radar-velocity updates. No ICP,
  non-holonomic constraint, stop updates, or online radar calibration is added.

The ESKF nominal state is (p_W,v_W,R_WI,bg_I,ba_I); its error ordering is
[dp_W,dv_W,dtheta_I,dbg_I,dba_I] with R_true=R_nom Exp(dtheta). The model is:

```text
p_dot=v; v_dot=R_WI(a_m-ba)+[0,0,-g]; R_dot=R[omega_m-bg]_x
h_R = R_IR.T (R_WI.T v + (omega_m-bg) cross ell_IR)
H_v=R_IR.T R_WI.T; H_theta=R_IR.T [R_WI.T v]_x
H_bg=R_IR.T [ell_IR]_x
F_pv=I; F_vtheta=-R[f]_x; F_vba=-R
F_thetatheta=-[omega]_x; F_thetabg=-I
```

Nominal propagation uses midpoint IMU integration, split at exact radar times
with linearly interpolated bracketing raw IMU. Phi is second-order in dt and Qd
uses a PSD midpoint noise approximation for dt<=0.03 s. Update uses solves,
Joseph covariance form, right-multiplicative attitude injection and right SO(3)
reset Jacobian. Stop on nonfinite/invalid covariance or PSD loss below numerical
tolerance. NIS uses a fixed chi-square 3 DOF 99.9% gate (16.266236). No held
velocity is repeatedly fused. Measurement covariance is the full expanded
candidate from the prior study plus a stationary gyro-sample lever-arm term;
process/measurement cross-correlation is neglected as the bounded pilot
approximation discussed above, not claimed exact.

Fixed development noise densities are accel=0.01 m/s²/√Hz, gyro=0.0003 rad/s/√Hz,
gyro-bias RW=1e-5 rad/s/√s, accel-bias RW=0.001 m/s²/√s. White-noise values are
isotropic starting choices informed by short stationary variability; bias RW
values are engineering assumptions, not identified from data. Neither is a
guaranteed conservative bound or a fit against TLS. The pilot first-10-s
std*sqrt(median dt) proxies are acceleration [0.00379,0.01084,0.00540] and gyro
[0.000203,0.000349,0.0000652] in their corresponding density units. This proxy
assumes independent white samples and does not identify actual bandwidth,
vibration correlation or long-term bias evolution. No Allan/noise identification
was performed to establish these four process-noise values. Initial std is
position 0.0001 m, velocity 0.05 m/s, angle [0.5,0.5,5] degrees, gyro bias
0.002 rad/s and accel bias 0.1 m/s². Initial yaw remains a gauge; these priors do
not imply global yaw/position observability. Configured densities and priors
are retained per filter run. The covariance candidate used reference-assisted
first-half calibration: this whole-record pilot is NOT held-out validation.

Primary comparison (initial-pose final errors; ATE fits one no-scale SE3):

| Method | ATE RMSE (m) | Final 3D error (m) | Final horizontal error (m) | Final vertical error (m) |
| --- | --- | --- | --- | --- |
| IMU-only | 192.062 | 723.214 | 722.966 | -18.958 |
| Radar-only Doppler + planar ICP yaw | 2.199 | 5.547 | 5.514 | +0.597 |
| Radar–gyro baseline | 0.998 | 3.155 | 0.258 | +3.144 |
| ESKF, default config | 2.811 | 4.857 | 3.805 | +3.019 |

The default ESKF does NOT improve the physical baseline. Default accepts all
2,318 available fresh updates and retains PSD covariance, but final heading
error grows to -8.628 degrees vs +0.283 degrees for the gyro baseline. Median
NIS is 0.108, far from a calibrated chi-square expectation; lag-one innovation
correlations are [0.588,0.644,0.400]. Small innovations and valid covariance
matrices alone do not establish accurate/consistent navigation, especially
along weakly observed attitude/bias directions.

Controlled sensitivity (all outcomes preserved, no best-setting promotion):

| Change from default | ATE RMSE (m) | Final horizontal / vertical error (m) |
| --- | --- | --- |
| Physical covariance without empirical floors | 2.240 | 3.269 / +2.997 |
| All process-noise densities x0.1 | 107.975 | 422.704 / -1.657 |
| All process-noise densities x10 | 0.851 | 0.228 / +2.617 |
| Freeze gyro bias at stationary calibration | 2.176 | 0.456 / +3.284 |
| Update spacing >=0.5 s (244 updates) | 3.574 | 5.808 / +2.989 |
| Freeze gyro bias + update spacing >=0.5 s | 1.542 | 0.230 / +3.413 |
| ORACLE radar velocity, otherwise default | 2.114 | 5.612 / -0.366 |
| ORACLE velocity + frozen gyro bias | 1.630 | 0.371 / +0.120 |

Freezing gyro bias sets its covariance/cross-covariance and process RW to zero;
it is a declared constant-bias ablation, not a hidden prior. The default final
bg_z is 0.0060764 vs calibrated 0.0049926 rad/s; integrated bias departure is
about 2.67 degrees over the route. Freezing reduces final heading error to
+1.487 degrees but does not remove all trajectory/attitude error. Process-noise
x10 lowers innovation correlation substantially but gives greater uncertainty;
its 0.851 m ATE is exploratory development performance, not an independently
selected/tuned improvement. Blind decimation alone does not solve the problem.

Drift inference supported by these controls:

1. Persistent vertical error is largely radar-velocity driven: reference velocity
   reduces ESKF vertical drift to -0.366 m (+0.120 m with gyro bias frozen).
   This agrees with the earlier radar–gyro oracle study; covariance inflation
   cannot itself remove systematic radar velocity error.
2. The default ESKF adds a horizontal/heading problem through attitude/bias
   adaptation under strongly noise-sensitive, correlated/biased measurements
   and weak excitation/observability. Frozen-bias and noise changes support
   this diagnosis, but do not identify a unique physical IMU fault. Finite-
   difference propagation/measurement Jacobians and synthetic bias recovery
   pass; do not infer correctness of the real-data noise model from those tests.
3. Reference-assisted vertical-error regressions fit the first temporal half
   only and evaluate the second, without modifying estimator inputs. A constant
   offset changes second-half vertical RMSE from 0.04626 to 0.04241 m/s. A
   constant-plus-forward-speed model changes it to 0.03892 m/s, with slope
   0.00843 m/s per m/s (small-angle magnitude about 0.48 degrees). This is
   compatible with angular/mounting/elevation effects but does NOT uniquely
   estimate a mounting correction. Sensor processing, reference/calibration
   error, timing and changing return geometry remain alternatives. No full-
   sequence bias subtraction or extrinsic retuning was applied.

Thirty-five tests pass: measurement and process finite-difference checks,
PSD/rotation preservation, synthetic accelerometer-bias recovery, innovation
outlier gating, exact fresh-update counts across a dropout, frozen bias,
and known planar scan-transform recovery, plus earlier regressions. Plots and
numerical values were inspected; input data were not altered or downloaded.

Next priority is independently validating effective IMU process noise and
radar bias/covariance on the reserved SNAIL recordings, while keeping the
radar–gyro baseline as the reliable comparator. Investigate stationary gyro
bias stability and limited offline angular calibration with separate validation
before adding calibration states or promoting x10 noise as a final setting.
A new dataset family or more complex graph estimator is not yet justified.

### Independent-recording noise/calibration validation: 20240113/data1

The user supplied the reserved validation recording as `data1.zip`. The embedded
calibration confirms `20240113/data1`. Preserved original:
`data/raw/snail/archives/20240113-data1.zip`, SHA-256
`9cc34edc7c1adcdc3b2b3f54e22f2e77b9a36ae5adafb2d092e2cf14946c6052`.
All ZIP CRCs passed; 2,952,309,732 archive bytes / 7,553,034,478 extracted bytes
are retained under `data/raw/snail/20240113/data1/`. Combined raw storage is
about 18 GiB, plus roughly 1 GiB environments/cache/results; the 20 GiB pilot
budget is nearly consumed. Approximately 115 GiB remains on the filesystem.
Do not acquire another full multimodal archive without checking the budget;
prefer radar/IMU/calibration-only files or obtain approval for an expanded budget.

Validation protocol: retain pilot velocity scales/thresholds, covariance floors,
inflation and regression coefficients unchanged. New per-sequence extrinsics
are used as provided, not fitted. The `validate-recording` command snapshots
`frozen_model.json` before reading validation reference columns; model file
hashes are retained. No reference-dependent time shift, scale, calibration,
new covariance floor or reference cleaning is fitted on this recording. Model
sources are the pilot sensitivity-04 and fusion-05 JSON reports. Calibration
corrections use measured vx at application time, not reference vx.

Reproducible results:

- Input audit: `results/20261116-validation-20240113-audit-02/`. The first audit
  correctly rejected X36D duplicates but aborted unrelated sensor QA. The
  improved auditor reports independent invalid sensors explicitly and continues
  to inspect the primary stream, without deleting/reordering raw samples.
- Frozen framewise comparison: `results/20261116-validation-20240113-velocity-01/`.
- Frozen covariance/calibration transfer: latest checked
  `results/20261116-validation-20240113-transfer-03/`, including source snapshot,
  frozen models, reference-error/covariance NPZ, and inspected plot.

Input QA: MTi3DK has 18,467 finite, strictly increasing samples over 207.935 s,
max gap 0.02527 s. X36D has 52 duplicate timestamps (zero backward timestamps)
and is marked unusable without an explicit future adapter policy. ZED IMU has
a 0.1094 s maximum gap and is not substituted for the primary IMU. Radar indexes
are checked against scan files. The TLS reference has 2,069 samples over
206.801 s, median rate 10 Hz and max gap 0.10325 s. Its consistency indicators
include one position deviation >0.1 m and three rotation deviations >1 degree
(maximum 0.0661 rad). Primary comparisons retain the raw reference unchanged;
these indicators limit reference confidence and are not estimator-driven masks.

On 3,841 identical reference-supported frames, all fits report convergence:

| Frozen method | Vector RMSE (m/s) | Mean vector error (m/s) |
| --- | --- | --- |
| OLS / Doppler-only WLS | 0.61409 | 0.33288 |
| Cauchy | 0.07658 | 0.06687 |
| Welsch | 0.11752 | 0.06616 |
| RANSAC seed 0 | 0.08190 | 0.07050 |

Cauchy's pilot vector RMSE was 0.07571 m/s: its robustness transfers here.
RANSAC is one fixed-seed validation comparison, not an independent stochastic
ranking. Welsch's similar mean error hides a 5.63 m/s tail failure. At
`1705133443.645796612.pcd`, the converged Welsch fit has only ~3.92 effective
weighted detections and Welsch objective 467.1, whereas the Cauchy solution
achieves Welsch objective 62.7. This identifies an OLS-initialized redescending
local-minimum failure, not a guarantee of robustness from convergence alone.
Do not silently replace the frozen Welsch initialization on this validation run.

Independent covariance transfer (no validation refitting):

| Conditional model | Nominal 95% ellipsoid coverage | x/y/z component coverage |
| --- | --- | --- |
| Physical propagation only | 76.26% | 84.17% / 72.09% / 100% |
| Pilot floors + inflation, frozen | 96.59% | 95.29% / 97.19% / 100% |

Expanded median predicted std is [0.0252,0.0557,0.1732] m/s. This supports the
candidate's conservative marginal velocity coverage across two recordings;
it does NOT validate white innovations or the ESKF's process model. Lateral
reference errors remain biased (-0.04364 m/s) and correlated at 0.5 s (0.497).
Vertical coverage is overconservative. Angular-unit/weight-conditioning model
limitations from the pilot still apply.

Independent vertical-calibration transfer:

| Frozen correction | Vertical bias (m/s) | Vertical RMSE (m/s) |
| --- | --- | --- |
| None | +0.00616 | 0.04656 |
| Pilot constant | -0.01369 | 0.04814 |
| Pilot constant + forward speed | -0.01539 | 0.05055 |

Both corrections worsen validation error; reject deploying a universal pilot
velocity correction or inferred 0.48-degree mounting adjustment. The supplied
ARS548 extrinsic also changes between dates: relative radar rotation vector is
approximately [0.0416,-0.2787,-0.2810] degrees, while MTi3DK extrinsics are
unchanged. This reinforces that a speed-proportional error alone does not
uniquely identify a portable physical mounting correction. No validation
correction has been fitted to replace the failed pilot model.

The frozen initialization protocol fails independently: first-10-s acceleration
std norm is 0.21694 m/s² (>0.2 gate); radar speed P95 is 0.06646 m/s (>0.05 gate).
Gyro std norm is 0.00353 rad/s and passes. First 5 s acceleration passes at
0.19470 m/s² but radar speed P95 is 0.07933 m/s, so changing the window alone
does not pass all gates. No threshold relaxation or unverified zero-velocity
initialization is used to manufacture a validation trajectory. Consequently
there is no comparable frozen-protocol ESKF trajectory result on this sequence.
This is a portability failure of the initialization policy, not missing data.

Initial raw gyro mean is [-0.0194996,0.0181021,0.00577205] rad/s, different from
the pilot; per-run bias initialization is necessary. Evaluation-only reference
angular differences give first/last 10 s gyro-minus-reference means of about
[-0.019316,0.018574,0.005772] and [-0.017430,0.016783,0.005060] rad/s. These
suggest bias stability deserves attention; raw window means alone cannot
separate bias from slow rotation and reference error. Effective per-axis white-
noise density proxies are recorded, explicitly not identified Allan/noise models.

Thirty-seven tests passed at that stage, including frozen-calibration application, immutable
model transfer, and secondary-sensor duplicate reporting. Lint/format and
build checks pass. The validation result is independent of pilot fitting;
future parameter choices informed by it must be tested on the untouched
`20231213/data1` rain/night recording. The revised initialization and stop-update
study below follows that development decision; the failed frozen initialization
and calibration results remain valid historical evidence and are not replaced
by a claim of independent revised-protocol validation.

### Covariance-aware initialization and stop-update development

Implemented in `stationarity.py`, `eskf.py` and the existing `fusion` command;
opt in with `--stationarity-config configs/stationarity.toml`. Omitting the
option preserves the earlier fixed-initialization protocol. Revised outputs:
`results/20261116-stop-pilot-03/` and
`results/20261116-stop-validation-02/`. Earlier stop runs in those result families
are preliminary versions (before the correlated initialization prior and window
exclusion); use the named latest runs for current conclusions. All source/input
hashes, source snapshots, full configurations, per-frame stationarity evidence,
stop innovations/NIS, state priors, bias histories, trajectories, and metrics are
retained. No new raw data were acquired or changed.

Protocol fixed in the configuration before these matched trajectory runs:

- Initialize at raw IMU start +10 s, using only the preceding 5 s. Assess radar
  zero-motion evidence with the frozen expanded full covariance: framewise
  zero-velocity Mahalanobis P95 <=16.266236; median horizontal speed <=0.03 m/s;
  horizontal uncertainty bound <=0.15 m/s and vertical predicted std <=0.25 m/s.
  The bound is norm(median horizontal velocity) +1.96 times maximum horizontal
  principal std, without dividing covariance by frame count. It is a conservative
  screening heuristic, not a joint 95% confidence region or independent-frame test.
- Require acceleration mean norm 9–11 m/s²; std norm of 0.2 s acceleration block
  means <=0.10 m/s²; gyro std norm <=0.01 rad/s. Blocking tolerates engine
  vibration without assuming that 100 Hz samples are independent. Before bias
  initialization, mean angular-rate norm must be <=0.1 rad/s; afterwards mean
  gyro minus initial bias must be <=0.005 rad/s. Initial yaw is a gauge and
  constant slow rotation cannot be distinguished from gyro bias at initialization.
- Initialize tilt and gyro bias from raw means; acceleration correction identifies
  only the gravity-magnitude component. Full accelerometer bias and tilt are not
  separately observable at standstill. The ESKF prior retains this ambiguity:
  with k=R.T g, P_parallel=k k.T/|k|², P_perp=I-P_parallel, latent transverse
  bias b and acceleration mean noise n, use dtheta=[k]x(b+n)/|k|² and
  dba=P_perp b-P_parallel n. This enforces [k]x dtheta+dba=-n and retains
  tilt/bias cross-covariance. Latent bias std is 0.1 m/s², unobserved yaw prior
  std is 5 degrees, velocity prior std is 0.05 m/s. Acceleration/gyro mean
  covariances use effective sample count max(1,window/0.5 s), with per-axis
  floors 0.02 m/s² and 0.001 rad/s respectively; the 0.5 s bound is a heuristic,
  not an Allan-identified correlation time. Cross-sensor correlations are omitted.
- Online stop evidence uses only past samples in 2 s windows, at fresh radar
  arrivals. Require 1 s of sustained passing evidence, release when a window
  fails, and restart entry after a gap >0.2 s. Exclude windows overlapping the
  10 s initialization period. Entry/release latency and sub-resolution slow motion
  remain limitations; failure to reject zero motion is never the only guard.
- Compare zero velocity (ZUPT), zero angular rate (ZARU), both, and neither with
  identical initialization, input interval, full radar covariance and process
  noise. ZUPT: z=0, h=v_W, H_v=I, std=[0.03,0.03,0.05] m/s. ZARU:
  z=window-mean gyro, h=b_g, H_bg=I, covariance from the window plus its floor.
  Apply at most once per 2 s, using nonoverlapping windows. ZUPT replaces Doppler
  updates throughout confirmed stops; gyro-only mode retains Doppler. Use the
  existing NIS gate, Joseph update and SO(3) reset; do not reset position. Past
  gyro samples also drive propagation, so process/measurement correlation and
  detector conditioning remain approximations. Spacing/floors limit overconfidence
  but do not establish full filter consistency.

Both recordings pass revised initialization without reference inputs. Matched
radar–gyro ATE changes slightly from the historical pilot because the explicitly
revised raw-IMU window is used by all relevant methods. Standalone IMU propagation
uses the same initialization values, but its standstill certification now depends
on radar, which must be disclosed as an initialization-only input. This is not a
new strict raw-IMU-only information-policy comparison.

| Method (same revised initialization) | Pilot ATE (m) | January ATE (m) | Pilot endpoint 3D (m) | January endpoint 3D (m) |
| --- | --- | --- | --- | --- |
| Radar–gyro | 0.947 | 1.634 | 2.985 | 4.866 |
| ESKF, default densities | 2.747 | 4.127 | 5.884 | 11.924 |
| ESKF + ZUPT | 2.497 | 4.128 | 5.297 | 11.924 |
| ESKF + ZARU | 2.456 | 2.909 | 3.103 | 4.097 |
| ESKF + both | 2.317 | 2.907 | 3.062 | 4.070 |
| ESKF, densities x10 | 0.838 | 0.504 | 2.630 | 0.677 |
| ESKF + both, densities x10 | 0.841 | 0.647 | 2.662 | 1.271 |

ATE fits one no-scale SE(3) transform; endpoint, heading and RPE use initial-pose
alignment as before. The x10 factor multiplies all four noise densities, hence
their variances by 100. It is the existing sensitivity case, not a newly optimized
physical noise model. Combined stop updates improve default-filter heading and
endpoint error, with little extra benefit from ZUPT on January. However, both
default ESKF variants still have worse ATE than radar–gyro, and stop updates
worsen both ATE and endpoint for the stronger-noise case. Do not promote stop
updates as a general drift fix or select a winner using ATE alone. Pilot vertical
endpoint error stays near +3 m; standstill observations cannot remove systematic
velocity errors accumulated during driving. January combined-stop heading error
remains -13.07 degrees at default densities versus -4.10 for radar–gyro.

Evaluation-only reference checks find 538/261 stop-flagged radar frames in
pilot/January, with zero flagged frames during reference speed >0.2 m/s
(1,648/3,138 such motion frames). Flagged reference speed P95 is 0.0207/0.0311
m/s; maximum is 0.0622/0.0626 m/s, so these are not proven exact-zero labels.
Combined updates accept 28/28 and 18/18 pseudo-observations, respectively.
Covariances remain PSD; all 43 tests pass, including vibration tolerance, creep/
large-uncertainty/stale-data rejection, causality, update spacing, physical prior
consistency and original estimator regressions. Two complete ablation runs take
33.2/48.8 s with one BLAS thread each (run concurrently; not a standalone estimator
throughput benchmark). Figures and numerical results were inspected.

The next validation gate defined at that stage was `20231213/data1` rain/night
without tuning against its reference. Require successful non-oracle initialization,
reported detection errors/latency, PSD covariance and matched ATE/RPE/endpoint/
heading; include both default and previously specified x10 cases and retain
negative outcomes. This tests transfer of initialization and constraints; do not
require stop updates to win every metric. The necessary sensor recording is not
installed at that stage. The actual outcome is recorded below.

### Baseline-first bounded development protocol

Predeclared before examining new trajectory results: `configs/baseline_study.toml`
defines four matched radar–gyro cases (unchanged; stop-based gyro-bias refresh;
stop-only gravity tilt correction; both). Keep the existing stop detector and
initialization fixed. Bias refresh uses an isolated 3D bias random-walk filter,
the same initial bias covariance, RW density 1e-5 rad/s/√s, measured window mean
covariance and NIS gate; velocity/attitude discrepancies cannot change it.
Corrections apply at the first IMU sample at/after a fresh stop-window arrival,
at most every 2 s, with no retrospective correction. Gravity tilt uses only
confirmed stop-window acceleration minus the fixed initial radial bias, a shortest
SO(3) gravity-direction correction with gain 0.2 and cap 0.5 degrees per update.
This is a complementary-filter heuristic assuming stable transverse acceleration
bias, not a claim of separately observable tilt/bias or an absolute yaw update.
No gravity constraint is applied during driving, and no flat-road assumption is
introduced. Each new input factor is ablated separately.

Bounded ESKF study: default; acceleration density x10 only; gyro density x10
only; gyro-bias RW density x10 only; accel-bias RW density x10 only; all densities
x10; fixed gyro bias at default densities; all densities x10 plus fixed gyro
bias. All cases share the revised initial values/full prior and frozen full radar
covariance. This is a finite diagnostic study, not an unrestricted parameter
search; inspect NIS/correlation, bias evolution, local RPE, initial-pose error and
heading alongside no-scale SE(3) ATE. Retain the known initialization/stop results.

Dropout protocol: mask 0.5/2/5 s radar bursts beginning at the 1/3 and 2/3 time
quantiles of input-defined moving frames (radar speed >1 m/s), with room for 5 s
recovery. Compare unchanged radar–gyro, bias-refreshed radar–gyro, default ESKF
and all-density-x10 ESKF. Recompute stop detection from each masked radar stream;
no held-out measurement can certify a stop. Baseline holds radar-axis velocity
with a declared 6 s stress-only age limit; report all violations of the nominal
0.6 s limit, rather than claiming that extrapolation is normally supported.
ESKF propagates without radar updates. Report fixed-interval local displacement
error during the outage and next 5 s, whole-route metrics, and deviation from
the same estimator without injected loss. Do not use fitted local alignment or
endpoint cancellation as evidence of successful recovery.

Only after all non-oracle cases are saved are TLS poses loaded for evaluation.
Both existing recordings are development data. Untouched `20231213/data1`
evaluation was blocked at that stage on its absent sensor recording; no substitution,
retuning on test, additional acquisition or budget increase is implied.

### Baseline-first study: checked results and decision

Reproducible entry point: `dsp-project baseline-study`; outputs
`results/20261116-baseline-study-pilot-01/` and
`results/20261116-baseline-study-january-01/`. Each retains 12 complete-input
cases and 24 injected-outage cases, full input/config/source provenance, causal
bias histories, sparse stop decisions, compact innovation arrays, metrics and
plots. Estimator outputs are saved before reference poses are loaded. Unchanged
baseline, default ESKF and x10-density ESKF exactly reproduce their prior matched
metrics; a separate 5 s real-data smoke test reproduces baseline positions within
1e-12 m. The stop detector itself is unchanged; adding raw window mean acceleration
to its evidence supports the new tilt ablation without changing its gates.

| Method | Pilot ATE (m) | January ATE (m) | Pilot 1 s RPE (m) | January 1 s RPE (m) |
| --- | --- | --- | --- | --- |
| Radar–gyro | 0.9467 | 1.6337 | 0.06585 | 0.06527 |
| Radar–gyro + stop bias refresh | 0.9611 | 1.5861 | 0.06585 | 0.06522 |
| Radar–gyro + stop tilt | 0.9467 | 1.6337 | 0.06585 | 0.06527 |
| Radar–gyro + both | 0.9611 | 1.5861 | 0.06584 | 0.06522 |
| ESKF default | 2.7471 | 4.1272 | 0.58501 | 0.58856 |
| ESKF acceleration density x10 only | 1.0852 | 2.5499 | 0.09420 | 0.15977 |
| ESKF gyro density x10 only | 1.1062 | 1.2939 | 0.52249 | 0.33344 |
| ESKF gyro-bias RW density x10 only | 1.8874 | 5.6174 | 0.39713 | 0.54785 |
| ESKF accel-bias RW density x10 only | 1.1996 | 2.6497 | 0.40358 | 0.44476 |
| ESKF all densities x10 | 0.8381 | 0.5043 | 0.08656 | 0.15862 |
| ESKF fixed gyro bias, default densities | 1.2558 | 2.0127 | 0.42543 | 0.42454 |
| ESKF all densities x10 + fixed gyro bias | 0.8770 | 1.2164 | 0.07868 | 0.09146 |

Stop bias refresh accepts 14/14 pilot and 9/9 January observations. Final heading
changes from +0.234 to +0.137 degrees and -4.096 to -3.403 degrees, respectively;
endpoint 3D error changes 2.985→3.032 m and 4.866→4.699 m. These small, mixed
changes do not establish a general trajectory improvement. Detected stops are
concentrated near the beginning/end; neither sequence provides a strong test of
intermediate stop corrections during a long drive. Stop tilt changes ATE by
less than 4e-6 m, so it is not promoted; it also cannot identify transverse
accelerometer bias or repair past heading/position drift. No gain or threshold
was retuned after these outcomes.

The separate density changes show coupled model sensitivity, not a single bad
gyroscope: larger acceleration process noise greatly improves local RPE, while
larger gyro density helps global heading/ATE without restoring baseline local
accuracy. Increasing gyro-bias flexibility worsens January ATE to 5.617 m;
fixed gyro bias also remains worse than the baseline. All-density-x10 ESKF
provides the best tested ATE, but baseline local 1/10 s RPE stays better on both
recordings (x10 ESKF 10 s RPE 0.606/0.776 m vs baseline 0.541/0.610 m).
These contrasts support inadequate effective stochastic modeling/weak state
separation, not a uniquely identified physical IMU defect or optimal noise setting.

Outage-specific results establish a meaningful reason to retain ESKF:

| Sequence / 5 s outage | Radar–gyro displacement error (m) | ESKF x10 displacement error (m) |
| --- | --- | --- |
| Pilot, first moving location | 6.872 | 0.326 |
| Pilot, second moving location | 3.102 | 0.964 |
| January, first moving location | 3.435 | 0.307 |
| January, second moving location | 1.039 | 0.957 |

These are local displacement errors over the specified outage with no fitted
alignment; they are not whole-route ATE. The gain is motion-dependent and not
universal at 0.5 s. Stop-bias refresh leaves outage errors essentially unchanged.
Next-5-s recovery errors remain nonzero: x10 ESKF 0.789/0.207 m on pilot and
0.273/0.642 m on January; baseline 0.442/0.235 and 0.144/0.324 m. Reacquiring
radar does not automatically repair accumulated position or beat the baseline
on every recovery interval. Held-baseline stress runs explicitly report their
nominal 0.6 s age violations, and the operational baseline continues to reject
such stale radar. Do not claim the baseline supports these long holds normally.

Evaluation-only timing screen: `scripts/check_baseline_timing.py`, saved as
`results/20261116-baseline-study-january-01/timing_screen.json` with its source
copy/hash. Compare radar velocity at t against reference at t+lag on a common
valid-time mask for all 21 lags from -0.1 to +0.1 s; exclude unsupported reference
gaps. First-half vector-RMSE selection chooses zero lag for both recordings;
second-half vector RMSE is 0.06892/0.07709 m/s. This 10 ms-resolution screen
does not support changing timestamps; it cannot exclude smaller or variable
delays. Mounting/velocity calibration remains unresolved: the earlier pilot
speed-dependent vertical correction failed January transfer, and both mounting
and reference/model effects remain alternatives. No new timing/extrinsic/velocity
correction is deployed.

Implementation audit: checked the physical radar-origin velocity model against
[x-RIO source](https://github.com/christopherdoer/rio/blob/main/x_rio/src/x_rio_filter.cpp).
It uses a different attitude-error convention, clone states and additional sensor
capabilities, so Jacobian signs are not copied elementwise. Its
[noise definitions](https://github.com/christopherdoer/rio/blob/main/x_rio/include/x_rio/data_types.h)
use different bias scaling (sigma²/T, versus our explicitly continuous Brownian
RW sigma²T); copying its numerical parameters would change the process model.
No published implementation was installed or run as a matched benchmark.
New analytic tests verify variance proportional to elapsed time for every noise
group at two sampling rates, plus integrated acceleration-noise position variance.
Finite-difference/model tests and all 49 tests pass; covariance remains PSD;
lint/format/build and source-distribution content checks pass. CPU runs use one
BLAS thread per process: 70.6/105.9 s total and peak RSS 98/114 MiB, run concurrently;
these include all ablations/serialization/evaluation, not isolated estimator
throughput. Filesystem free space remains about 115 GiB; no acquisition occurred.

Decision: preserve unchanged radar–gyro as the primary nominal estimator; retain
stop-based bias refresh as an explicit candidate/negative-result ablation, keep
stop tilt off by default, and retain ESKF default/x10 as frozen comparators.
ESKF x10 has a credible development outage benefit requiring untouched confirmation.
Do not expand to tighter filters/smoothers or continue unrestricted noise tuning.
A simpler baseline with inertial coasting through outages is a justified future
comparison if needed, but is not implemented or claimed validated here. First
obtain and audit the reserved rain/night sequence, then test frozen methods with
the same complete-input and outage protocol. Cross-platform NTU transfer remains
conditional on that result and an acquisition budget decision.

### Supplied rain/night test and post-test initialization diagnostics

Identity is verified by the ZIP calibration comment (`20231213/data1`) and Unix
timestamps. Original ZIP: `data/raw/snail/archives/20231213-data1.zip`, SHA-256
`7a42484c20c1620e4253703c852d1c1bc6459a6be19bab88c1b384f28928a87d`.
All archive CRCs pass: 1,683,517,259 compressed bytes / 4,321,674,263 full expanded
bytes. Only ARS548, three raw IMU text files and calibration/frame IDs are extracted
(45,764,834 bytes, 2,179 files); lidar, images and unused radar remain compressed.
`scripts/import_snail_archive.py` preserves per-file hashes in the archive manifest;
the executed importer source is retained in the protocol result directory.

Protocol/source/config/model hashes were frozen before velocity/trajectory
evaluation in `results/20261116-heldout-20231213-protocol-01/`. Input audit:
`20261116-heldout-20231213-audit-01`; fixed velocity comparison:
`20261116-heldout-20231213-velocity-01`; immutable pilot-model transfer:
`20261116-heldout-20231213-transfer-01` (all under `results/`).
MTi3DK has 10,577 samples, median 100 Hz / average 88.81 Hz, maximum gap 24.60 ms;
ARS548 has 2,173 scans, median 18.96 Hz, maximum gap 300 ms. X36D has 69 duplicate
timestamps and is rejected, not repaired; ZED is separately reported. TLS has
1,182 poses, maximum gap 100.34 ms; forward/backward position disagreement max
0.0548 m. No reference cleaning or correction was performed. Cauchy vector RMSE
on 2,076 reference-supported scans is 0.06650 m/s; OLS/WLS 0.68383, Welsch
0.06653, fixed-seed RANSAC 0.07332. The frozen expanded covariance gives 97.93%
nominal-95% ellipsoid coverage, with conservative vertical uncertainty.

**Frozen initialization fails**, and no frozen-protocol trajectory is claimed.
Vehicle motion begins around 8 s; the specified 5–10 s window therefore includes
acceleration and nonzero speed. Its radar Mahalanobis P95 is 808.91 (>16.266236)
and acceleration-block std norm is 0.2963 m/s² (>0.10). Failure is preserved in
`frozen_failure.txt`; neither gate was relaxed and no reference pose initializes
an estimator. This demonstrates an invalid universal fixed-start assumption,
not an unusable recording or evidence that the detector should accept motion.

Separate, explicitly post-test adaptation: `initialize_first_stationary` checks
fresh radar arrivals starting after one complete 5 s window and accepts the first
window passing the existing criteria. On this recording, first arrival at
5.0439 s passes, using no reference information. It changes initialization time
and evaluation interval, not noise settings, detector thresholds or calibration.
`--first-stationary-init` cannot be combined with `--frozen-test`; the CLI raises
instead of mislabelling the revision. The revised policy needs a fresh untouched
test; results on this recording are diagnostic development evidence.

Post-test run: `results/20261116-posttest-20231213-first-stop-01/`, six frozen
method settings / 24 outage cases, 113.186 s and 275.779 m common evaluation:

| Method | ATE (m) | Final horizontal / vertical (m) | 1 s / 10 s translation RPE (m) |
| --- | --- | --- | --- |
| Radar–gyro | 0.6844 | 0.3377 / -2.4757 | 0.05430 / 0.42567 |
| Radar–gyro + stop bias refresh | 0.6511 | 0.2728 / -2.3584 | 0.05431 / 0.42629 |
| Radar–gyro + stop tilt | 0.6844 | 0.3378 / -2.4756 | 0.05430 / 0.42567 |
| Radar–gyro + both | 0.6511 | 0.2728 / -2.3584 | 0.05431 / 0.42629 |
| ESKF default | 1.9987 | 1.6315 / -1.4825 | 0.81364 / 2.88594 |
| ESKF all densities x10 | 0.3948 | 0.4028 / -1.3662 | 0.06579 / 0.43165 |

The nominal local/global tradeoff persists. Two 5 s outage displacement errors
are 1.089/0.921 m for radar–gyro and 0.477/0.199 m for x10 ESKF. Stop detection
flags 77 frames with no flags at reference speed >0.2 m/s; flagged P95/max speed
is 0.0184/0.0593 m/s. This remains evidence about detectable standstill, not exact
zero-motion labels. All covariances remain PSD; total runtime 41.3 s, peak RSS
93 MiB. Models/configurations are unchanged from their pre-test hashes.

### Vertical drift: geometry, attitude and height-aiding assessment

Latest reproducible diagnostic: `scripts/diagnose_vertical_drift.py`, optional
`--compare-zed-gyro`; checked outputs `results/20261116-vertical-drift-diagnosis-03/`
with source copy/hash, geometry arrays, oracle errors and plots. Earlier 01/02
diagnostics are preserved; 03 adds the raw secondary-gyro comparison. No fit or
correction is deployed. The matched integrator reproduces original controls
within 2.7e-8 m. All oracle cases are evaluation-only and use the same timing,
lever-arm correction, reference and initial-pose alignment.

| Recording | Baseline final z (m) | Reference orientation only (m) | Reference velocity only (m) | Both oracle (m) |
| --- | --- | --- | --- | --- |
| Pilot `20231208` | +2.975 | +2.788 | +0.145 | -0.028 |
| January `20240113` | -4.038 | +1.107 | -5.123 | -0.007 |
| Rain/night `20231213`, revised start | -2.476 | +1.887 | -4.353 | +0.004 |

The pilot supports radar-velocity-dominated endpoint height error. January and
rain/night instead show a larger relative-orientation contribution, partly
cancelled by radar velocity error of the opposite sign. These are conditional
oracle contrasts, not an additive unique identification of physical faults.
The previous pilot conclusion must not be generalized to all recordings.
Reference interpolation/velocity differentiation/extrinsic errors remain possible
confounders; small both-oracle z residuals support internal reference consistency
but do not establish independent physical truth.

Vertical/horizontal endpoint magnitude ratios are 11.9, 1.49 and 7.33 respectively;
initial-pose trajectory RMS ratios are only 2.73, 1.35 and 2.10. Vertical drift is
therefore not universally ten times horizontal error. Horizontal endpoint error
can cancel around a returning route; it should not replace whole-route metrics.

Geometry is consistently weak vertically: fixed-Cauchy-weighted LOS matrices
have median condition numbers about 12 and weakest-direction absolute cosine
with world vertical >0.9995. Weighted RMS LOS projection is about 0.077–0.079 in
vertical vs 0.918–0.926 forward directions. Static targets with diverse elevations
matter more than simply increasing the number of coplanar returns. Poor geometry
amplifies vertical Doppler/bearing errors; it does not itself prove a velocity
bias or rank failure. Predicted radar-axis std is roughly [0.025,0.056,0.174] m/s,
while actual Cauchy vertical velocity RMSE is 0.047–0.050 m/s, comparable to lateral
RMSE. Systematic/time-correlated error matters more for accumulated drift than
the per-frame std alone. Integrated world-vertical radar-error contributions under
reference orientation are +2.816/+1.114/+1.883 m across the three runs.

Relative gyro tilt error (after initial-pose alignment) reaches maxima of
1.15/3.15/2.17 degrees. A small pitch error projects forward speed into height:
|delta v_z|≈|v_forward delta_pitch|; at 5 m/s, 0.5 degrees gives 0.044 m/s,
or 4.4 m over 100 s if sustained. Our radar–gyro baseline does not integrate
accelerometer-minus-gravity during driving, so wrong gravity magnitude/subtraction
cannot directly explain its drift. Initial full-pose evaluation alignment also
removes constant initial tilt from this baseline's relative-gyro trajectory;
the measured relative tilt changes still matter. ESKF additionally depends on
gravity/specific-force/bias separation, so gravity-model errors can affect it.
Reference-derived gyro residuals change with motion, but cannot uniquely separate
gyro bias/scale, axis/extrinsic calibration, vibration/sampling and reference error.

Controlled raw ZED gyro replacement rotates its channels through the supplied
extrinsics into MTi axes, preserving radar velocities, primary IMU origin, sample
times, initial pose and static bias window; no vendor orientation is used.
It worsens endpoint z to +7.312 m (pilot) and +6.484 m (rain/night), rather than
solving drift. January cannot support the same full-interval comparison because
ZED bracketing gaps reach 109 ms (>30 ms limit), so it is explicitly skipped.
This reinforces sensitivity to the gyro/calibration/sampling stream; it does not
isolate intrinsic sensor quality. No alternative gyro is silently promoted.

Height aiding is a conditional extension, not currently a requirement. Doppler
velocity integration has no independent height observation; improved elevation
coverage/mounting or multiple suitably oriented radars can strengthen vertical
velocity, while calibrated gyro/tilt and finite vehicle-frame non-holonomic
constraints address different errors. A vehicle-frame vertical-velocity constraint
does not mean world height is constant on slopes and must allow suspension/slip.
Add a barometer if independent relative-height information is required and real
synchronized pressure measurements are available: it can constrain accumulated
height error without correcting every Doppler/tilt bias. Girod et al.'s BRIO paper
demonstrates barometric vertical-drift reduction on multicopters, not an automotive
guarantee. Temperature/weather offsets and wind/pressure disturbances require
appropriate placement and a finite-uncertainty robust measurement model; Bosch's
[BMP390 datasheet](https://www.bosch-sensortec.com/media/boschsensortec/downloads/datasheets/bst-bmp390-ds002.pdf)
explicitly documents wind and door/window pressure disturbances. The installed
SNAIL exports provide no barometer measurements, so no barometric result or
simulated-pressure improvement is claimed. Next priority is attitude/calibration
stability and fresh validation of causal initialization, followed by a justified
constraint/height-aiding experiment rather than blind vertical bias correction.

### Gyro-frame calibration, synchronization and tilt-stability study

Entry point: `scripts/calibrate_gyro.py`, fixed protocol in
`configs/gyro_calibration.toml`; latest checked output
`results/20261116-gyro-calibration-03/`. Earlier 01/02 runs are preserved stages
(03 adds future-stop bias interpolation). New numerical functions are in
`gyro_calibration.py`. No raw file, supplied extrinsic or active estimator default
is changed. Source/config/input hashes and source ZIPs, fitted model JSONs,
trajectory NPZs, angular residual/lag profiles, stop means and plots are retained.

Use relative SO(3) rotations over 1 s, nonoverlapping intervals rather than noisy
reference angular-rate differentiation. For C_LI mapping IMU to lidar axes,
`Log(R_L(t0)^T R_L(t1)) = C_LI Log(Q_I(t0-tau)^T Q_I(t1-tau))`.
Positive tau assigns gyro sample t to reference time t+tau. Raw turn-on bias is
fixed from each recording's previously certified stationary window. Fit only on
31 excited (>1 degree) pilot first-half intervals; pilot second half and the
other recordings are scored without calibration refitting. Lag grid is +/-150 ms
in 5 ms steps; SO(3) correction uses robust soft-L1 fitting (0.1 degree scale,
5 degree limit). All lags share the same reference/IMU-valid interval mask;
unsupported gaps are excluded, not bridged.

Planar motion supports only two well-excited rotational calibration modes.
Information eigenvalues are approximately [0.0030,0.9541,0.9555]; the smallest
mode is nearly rotation about lidar z. Freeze modes below 0.01 of maximum
information at zero rather than claiming a fully observed extrinsic. No gyro
affine matrix, scale or arbitrary sensor-axis permutation is fitted.

Compare nominal, timing-only, frame-only and combined models. Pilot MTi frame-
only correction is about 0.373 degrees; joint fit is 0.371 degrees and tau=-15 ms.
ZED frame-only correction is about 1.08 degrees; joint fit uses tau=-20 ms.
These are reference-assisted offline effective calibrations, not proof of
incorrect sensor axes or raw clock hardware faults. Extrinsic corrections update
the complete sensor-to-lidar rotation, inverse radar transform/lever arm and
output pose conversion consistently; a gyro-only rotation with contradictory
extrinsics is not used.

For this study every method is evaluated at the **common lidar origin/axes**
against the same unmodified TLS poses, with the existing initial-pose and no-scale
SE(3) metrics. This is an explicit output-point change from earlier IMU-origin
tables, not a new alignment fit. Nominal IMU-origin internal positions reproduce
the saved controls within 1e-9 m; a synthetic inclined-sensor constant-turn test
also verifies the full transform/lever-arm/output conversion chain.

MTi second-half 1 s rotation-vector discrepancy improves from 0.08765 to 0.06586
degrees under combined correction; January transfer changes 0.13703→0.13013
and rain/night 0.12684→0.12246 degrees. Frame-only correction actually worsens
both cross-recording angular scores. Timing-only correction gives lower angular
discrepancy than the combined model on those recordings. None removes long-term
tilt drift:

| Common-lidar metric | Pilot | January | Rain/night, revised initialization |
| --- | --- | --- | --- |
| Original ATE (m) | 0.9467 | 1.6339 | 0.6844 |
| Frozen frame + timing ATE (m) | 0.9565 | 1.5977 | 0.6675 |
| Original final z (m) | +2.975 | -4.039 | -2.476 |
| Frozen frame + timing final z (m) | +3.005 | -3.921 | -2.413 |
| Original tilt P95 (degrees) | 1.069 | 1.921 | 1.897 |
| Frozen frame + timing tilt P95 (degrees) | 1.003 | 1.984 | 2.165 |

Per-record diagnostic profiles put MTi effective reference alignment around
-15 to -20 ms. Direct raw MTi/ZED increment-magnitude alignment is closer to
zero on pilot and -5 ms on rain/night. This is compatible with a common reference
phase/smoothing component, not uniquely identifiable physical sensor delay.
The near-best 1% cost ranges are grid sensitivity summaries, not statistical
confidence intervals. SNAIL's published time corrections are already applied
to data and references; none is reapplied. A negative tau also queries later
recorded gyro samples and requires appropriate buffering/clock interpretation
before any real-time use. January ZED retains only 16/196 common supported
intervals due to gaps, so its transfer diagnosis has limited coverage and no
full-route ZED estimator is presented.

Tilt/bias stability: detected-stop raw gyro means change over the route. January's
final departure from initial bias is approximately
[+0.00207,-0.00171,-0.000658] rad/s (norm 0.00277 rad/s). These means use no
reference; vibration, undetected slow rotation and other effects still confound
interpreting them as the exact bias. As a controlled explanatory experiment,
linearly interpolate raw means from all detected stops, including **future stops**,
and reconstruct using that time-varying bias alone. No reference is used to fit
this curve. This explicitly noncausal control gives:

| Future-stop bias diagnostic | Pilot | January | Rain/night |
| --- | --- | --- | --- |
| ATE (m) | 1.1004 | 0.3952 | 0.5738 |
| Final z (m) | +3.473 | +0.115 | -2.068 |

January's large improvement supports the importance of bias stability; worsening
the pilot and limited rain/night gain rule out a universal linear-bias fix. It
does not identify the true bias during motion or establish online performance.
Existing causal stop refresh remains a separate, unchanged method; it cannot
retroactively repair the preceding drive.

Independent quiet-gravity diagnosis uses fixed 2 s windows, 1 s stride, radar
body-velocity slope plus |omega|*|v| <=0.15 m/s², corrected mean rate <=0.02 rad/s,
0.2 s acceleration-block std <=0.1 m/s² and acceleration magnitude within
0.15 m/s² of g. Gravity direction is evaluated relative to the original initial
static gravity gauge; no new accelerometer bias is fitted. Eligible windows:
33/21/8, of which 0/0/1 have speed >1 m/s. Most certify stops only; overlapping
windows are not independent samples. At those windows median acceleration-
gravity direction error is 0.021/0.035/0.033 degrees vs gyro direction error
1.02/1.67/0.39 degrees. The single moving rain/night window has acceleration
gravity error up to 1.69 degrees: passing these simple guards does not prove
that acceleration is gravity during driving. No continuous gravity correction
is deployed on that evidence.

Decision: retain original estimator defaults. Do not promote small frame/time
fits as a drift solution, assume a defective gyro from reference residuals, or
add poorly observed calibration states. Next justified baseline experiment is
motion-compensated gravity/tilt aiding with explicit uncertainty: account for
`a_I = d(v_I)/dt + omega_I cross v_I` before treating specific force as gravity,
or use finite vehicle-frame constraints where their assumptions are verified.
Continue reference/gyro calibration QA and fresh policy validation. All 57 tests,
lint/format and build checks pass; synthetic tests cover frame conjugation,
excited/degenerate calibration, time-shift sign, gaps, bias history and output
point conversion. Latest run took about 61 s with one BLAS thread; ~113 GiB free,
no acquisition or system environment changes.

### Acceleration-compensated tilt aiding

Implemented opt-in development candidate in `tilt_aiding.py`, configured by
`configs/tilt_aiding.toml`; entry point `scripts/evaluate_tilt_aiding.py`.
Checked results: `results/20261116-compensated-tilt-01/`. Fixed configuration was
chosen before examining these trajectory results; no parameter was fitted or
retuned on any of the three recordings. Original estimator defaults, raw inputs,
initialization, extrinsics and radar velocity are unchanged. Evaluation returns
to the original common IMU origin, unlike the preceding calibration study.

Use the physical identity `f-ba = dv_I/dt + omega cross v_I + g_up_I`.
Instead of noisy direct velocity differentiation, transport specific force and
endpoint IMU-origin velocities into the window-end axes with gyro increments:
`g_end = integral(D_end,s (f_s-ba) ds)/T - (v_end-D_end,start v_start)/T`.
This includes translational and centripetal acceleration without a flat-road
or zero-driving-acceleration assumption. Radar velocities are lever-arm corrected
before use. Two-second past windows use trapezoidal force integration and only
samples available at the first IMU arrival after fresh radar. Transport the
result to that arrival's axes before the existing shortest-rotation tilt update;
no yaw measurement or position reset is introduced. Exclude windows overlapping
initialization and space observations at least two seconds apart.

Conditional endpoint-velocity uncertainty is propagated through the velocity
difference, without dividing it by scan count; add a 0.1 m/s² isotropic force
floor. Reject raw IMU gaps >30 ms, radar gaps >0.2 s, compensated gravity magnitude
outside g +/-0.4 m/s², or predicted transverse angular std >1.5 degrees. Use
fixed tilt gain 0.2 and a 0.5 degree correction cap. This is a bounded complementary
correction, not a statistically calibrated Kalman update: IMU transport uncertainty,
unknown transverse acceleration bias and radar/gyro/time correlations remain
approximations. Reusing radar for translation and tilt creates correlation;
do not claim filter consistency from the conditional covariance or gates.

| Recording | Original ATE (m) | Compensated ATE (m) | Original final z (m) | Compensated final z (m) |
| --- | --- | --- | --- | --- |
| Pilot | 0.9467 | 0.8372 | +2.975 | +2.627 |
| January | 1.6337 | 0.9671 | -4.038 | -0.852 |
| Rain/night, revised initialization | 0.6844 | 0.3775 | -2.476 | -1.264 |

Applied compensated updates: 54/87/50. The matched uncompensated transported-
force control (same schedule, gates/gain, no endpoint acceleration subtraction)
produces z +6.359/+5.043/+1.721 m and ATE 1.988/1.796/0.476 m. Compensation
therefore matters; merely treating driving specific force as gravity is unsafe.
All original baseline positions reproduce within 1e-9 m. Horizontal endpoints
and heading change little; 1 s translation RPE is essentially unchanged, while
10 s RPE changes 0.54085→0.54046, 0.60968→0.61393 and 0.42567→0.43122 m.
Thus global/vertical improvements are not an improvement in every local metric.
Pilot radar-driven height error remains substantial, as expected from earlier
oracle controls; this does not correct systematic radar velocity error itself.

Synthetic straight acceleration, constant-rate turning, a nonzero radar lever
arm, causal-prefix invariance and dropout rejection pass; all 59 tests pass,
with lint/format/build checks. Plots and numerical results were inspected. No
new data or system packages were acquired; approximately 112 GiB remains free.
Keep this as an opt-in candidate: all recordings are now development evidence.
Those results are historical: the following frozen study supersedes its mixed
initialization intervals and partial-window rule. The remaining gate is fresh-data
validation; masked-radar/recomputed-window validation is now complete. No unconditional
gravity aiding or replacement of the original baseline is promoted.

The earlier recommendation to acquire NTU loop2/loop3 next is superseded by
the user-approved MSC Urban A0 priority. Existing SNAIL and any future NTU use
serve secondary transfer/regression roles; fresh independent validation should
first be sought within MSC after freezing the primary candidate. Per-sequence
sensor availability, synchronization, reference quality and download size still
require audit. No additional sequence download is authorized by this plan alone.

- [SNAIL overview](https://snail-radar.github.io/),
  [formats](https://snail-radar.github.io/docs/format.html),
  [calibration](https://snail-radar.github.io/docs/calibration.html),
  [references](https://snail-radar.github.io/docs/groundtruth.html),
  [known timing issues](https://snail-radar.github.io/docs/issues.html).
- [NTU4DRadLM paper](https://arxiv.org/abs/2309.00962) and
  [dataset repository](https://github.com/junzhang2016/NTU4DRadLM).
- [Girod et al. (2024), robust baro-radar-inertial m-estimator](https://arxiv.org/abs/2408.05764)
  and [author implementation](https://github.com/ethz-asl/rio). Multicopter and
  barometric findings are motivation, not automotive performance guarantees.
- [Gaussian RIO study](https://arxiv.org/abs/2412.13639): automotive comparison
  and reported NTU sensor gaps; scan matching is outside initial Doppler scope.
- [Impact of Temporal Delay on Radar-Inertial Odometry](https://arxiv.org/abs/2503.02509).

- [Solà (2017), Quaternion kinematics for the error-state Kalman filter](https://arxiv.org/abs/1711.02508).


### Frozen candidate, radar loss and ESKF density study

Current checked runs (2026-11-16):

- `results/20261116-candidate-v1-dropouts-01/`: 4 methods x (nominal + 6 outages)
  x 3 recordings = 84 cases. Protocol/source snapshot and hashes were saved before
  evaluation; non-oracle outputs precede reference scoring for each recording.
- `results/20261116-eskf-density-development-01/`: 16 predeclared ESKF variants
  x 3 recordings = 48 nominal cases; separate from candidate validation.
- `results/20261116-compensated-coasting-01/`: 21 development extension cases;
  its separate `configs/coasting_protocol.json` does not replace candidate-v1.
- `results/20261116-protocol-summary-02/summary.md`: complete nominal, outage,
  recovery and density tables, with trajectory/height/outage PNGs. Regenerate with
  `scripts/summarize_protocol.py`; see README for exact commands.

**Frozen inference protocol.** Keep raw MTi acceleration/gyro, original rigid
extrinsics, Cauchy radar velocities (scale 0.25 m/s), midpoint SO(3), radar-axis
velocity hold and rotational lever-arm correction. The original baseline default
is unchanged; all three historical position regressions have maximum error 0 m.
Revised matched evaluation begins at the first fresh radar timestamp certifying
an available 5-s stationary window, then the first IMU sample at/after it; ends at
the last common supported radar/IMU time. Duration is 135.394/202.038/113.186 s
(pilot/January/rain). This changes the earlier pilot interval and initialization;
do not compare its new ATE as an algorithm-only improvement over the old report.

The authoritative JSON embeds the stationarity, ESKF and tilt configuration.
Initialization also retains source-pinned evidence rules: >=20 IMU and >=10 radar
samples, radar span >=80% of the requested window, fresh endpoint <=0.2 s,
0.2-s acceleration blocks (>=5 samples each, >=3 blocks), initial gyro mean norm
<=0.1 rad/s and mean specific-force magnitude 9–11 m/s². Other covariance-aware
standstill gates and the coupled tilt/accelerometer-bias prior are unchanged.
The historical `initialization_end_s=10` in the embedded stationarity configuration
is metadata for the superseded fixed-time policy; the explicit first-certified
policy overrides it and records the actual end. No motion stop updates are used
in the frozen four methods.

Radar covariance is conditional Doppler/bearing propagation with fixed robust
weights, plus diagonal variance floor [0.0003619306934653442,
0.001816668465805305, 0] (m/s)² and inflation 1.0533136275185828, frozen from
pilot calibration. No covariance refit occurs per recording or outage. Nominal
ESKF densities are accel 0.01, gyro 0.0003, gyro-bias RW 1e-5, accel-bias RW
0.001 (the existing SI continuous-time conventions); x10 multiplies all twelve
axis densities, hence process variances by 100. NIS gate 16.266236, exact-time
radar updates, Joseph/SO(3) covariance handling and stationary prior are unchanged.
These densities remain engineering assumptions, not calibrated noise identities.

Tilt now requires a **complete** past 2-s interval: the start is the radar sample
at/before end-2 s, with no initialization overlap and no internal radar gap >0.2 s
or IMU gap >0.03 s. Previously the helper accepted 80%-length windows; that rule
is superseded, and all candidates were rerun. Compensated specific force uses
the transported endpoint velocity difference and lever arm. Endpoint covariance
propagates through 1/T², plus force floor 0.1 m/s²; reject norm outside
9.80665 +/-0.4 m/s² or transverse angular std >1.5 deg. Schedule decisions >=2 s
apart, gain 0.2, per-update cap 0.5 deg; apply at first IMU arrival after radar.
No yaw observation, future sample, velocity pseudo-observation or position reset.
This covariance omits some transport/bias/cross-correlation terms and is a guard,
not proof of statistical consistency.

| Recording | Method | ATE m | RPE 1/10 s m | Endpoint m | Final z m | Heading RMSE deg |
|---|---|---:|---:|---:|---:|---:|
| Pilot | Original baseline | 1.085 | 0.065/0.526 | 3.283 | +3.272 | 0.300 |
| Pilot | Compensated | 0.860 | 0.065/0.525 | 2.605 | +2.589 | 0.286 |
| Pilot | ESKF x10 | 0.876 | 0.085/0.595 | 2.644 | +2.625 | 0.231 |
| January | Original baseline | 1.634 | 0.064/0.601 | 4.715 | -3.964 | 1.442 |
| January | Compensated | 0.907 | 0.064/0.605 | 2.572 | -0.492 | 1.433 |
| January | ESKF x10 | 0.495 | 0.165/0.776 | 0.497 | -0.434 | 0.475 |
| Rain/night | Original baseline | 0.684 | 0.054/0.426 | 2.499 | -2.476 | 0.198 |
| Rain/night | Compensated | 0.362 | 0.054/0.432 | 1.239 | -1.197 | 0.178 |
| Rain/night | ESKF x10 | 0.395 | 0.066/0.432 | 1.424 | -1.366 | 0.218 |

ATE is a single SE(3) no-scale positional fit. Height/heading/endpoint use initial
pose only; local RPE uses exact 1/10-s pose increments starting every second.
Full reports include final drift percent (compensated 0.948/0.476/0.449%) and
horizontal/rotational errors. Nominal default ESKF ATE is 2.406/4.146/1.999 m,
with heading RMSE 6.372/11.823/4.065 deg: its global/local failure is reproduced.
Compensated updates accepted: 58/87/50. Height improves, not every local metric.

**Radar-loss validation.** At two fixed quantiles of input radar speed >1 m/s,
remove every radar measurement in each 0.5/2/5-s interval. Rebuild tilt/stop
observations using masked velocities AND covariances. Check every accepted tilt
window has full duration, no internal gap and no intersection with the removed
interval. All checks passed; first accepted tilt after return is 2.048–3.455 s,
never stale/incomplete. Synthetic causal-prefix/gap/init-exclusion checks pass.

Ordinary radar/gyro methods support radar age <=0.6 s. The 2/5-s outage runs
explicitly extend holding to 6 s **for stress comparison only**; reported
age-supported fractions (96.0–99.3% over the whole sequence) are not successful
uninterrupted availability: the operational baseline would stop on first age
violation. All 0.5-s masks remain supported. ESKF propagates through all injected
outages, without claiming arbitrary-duration accuracy or guaranteed recovery.
Recovery is relative displacement over the next 5 s; final deviation from the
unmasked path is also reported, without local refitting or resetting position.

Separate coasting extension: after age >0.6 s, initialize world velocity from the
current held radar velocity and propagate midpoint raw acceleration minus fixed
initial bias plus gravity; gyro/available tilt continues. Fresh radar resets
velocity only. The stress maximum is still 6 s. Nominal outputs are bit-identical
to compensated candidate. Against extended holding it improves displacement
error in 11/12 two-/five-second cases; January second 5-s case worsens
1.037→1.710 m. Five-second mean errors (pilot/January/rain) are holding
4.987/2.315/1.005 m, coasting 2.252/1.279/0.516 m, ESKF x10
0.644/0.678/0.338 m. ESKF x10 beats coasting in all twelve 2/5-s outage intervals;
post-return recovery remains mixed. No universal coasting replacement is promoted.

**Bounded ESKF development.** Study all-density multipliers 1/3/10/30, separate
accel/gyro white factors 3/10/30, x10 white with bias factors 1/30, radar spacing
0.2/0.5 s, gyro-only certified stop update, and anisotropic initial stationary
std*sqrt(median dt) x10 proxy. The anisotropic proxy is estimated once from the
pilot initialization then fixed across recordings; no ground-truth fit.
All-density ATE triples are x1: 2.406/4.146/1.999; x3: 1.061/1.103/0.495;
x10: 0.876/0.495/0.395; x30: 0.904/0.994/0.375 m. Increasing density indefinitely
is not justified. Other factors/stop/proxy cases trade off metrics; no common
winner. Spacing x10 radar updates to 0.2 s gives ATE 0.865/0.493/0.400 m and
RPE1 0.074/0.148/0.063 m, a modest local improvement but mixed ATE/heading.
0.5-s spacing improves January local RPE but worsens ATE/endpoint substantially.
Retain these as diagnostic candidates, without changing candidate-v1.

All nominal radar NIS gates accept all observations. NIS medians are only
0.02–0.21 and p95 0.15–0.90 across these variants, far below a calibrated 3D
innovation model. Lag-one innovations are correlated (including negative
correlation at high density); spacing reduces some correlations but does not
calibrate covariance. Low NIS and numerical PSD are not accuracy/consistency
certificates. Future ESKF work should address model trust and temporal/covariance
mismatch only if fresh results justify it, not add calibration states by default.

**Fresh-data audit and next gate.** No new archive was present, and only the three
consumed sensor recordings are installed. Reserved `20231201/data3` TLS spans
926.902 s with supported blocks 246.9 and 110.4 s separated by 569.601 s;
`20231213/data2` spans 937.602 s with 249.9 and 123.7 s blocks separated by
564.001 s. Those are reference-only coverage audits; sensor synchronization,
calibration quality, driving slopes/turns/stops cannot be validated without the
recordings. Supply a fresh local recording or agree acquisition size/budget.
Before inference, audit storage, raw channels, timestamps/gaps, extrinsics and
initial standstill; preserve all radar scans through reference gaps. The existing
`compare-velocity` command filters by reference support and must NOT provide
long-route odometry inputs without a reference-independent scan export. The fresh
manifest interface in `evaluate_protocol.py` accepts such audited exports, but
automatically rejects previously consumed recordings and unsupported full-interval
reference coverage. It is not yet a validated long-route processing pipeline.

For long SNAIL data, predeclare common start/end reference-block metrics and
continuous inference without bridging TLS gaps, or assess a continuous independent
reference with its source/quality disclosed. Do not call block metrics full-route
ATE or silently align blocks independently. Then run frozen methods on turns,
slopes and intermediate stops; choose whether fresh evidence supports coasting,
radar-elevation/bias diagnosis or independent height aiding. No pressure channel
is available in current exports, so barometric improvement is untested. No further
ESKF complexity is justified yet. All 63 tests pass, including new full-window
rejection and coasting acceleration/yaw/reacquisition/default-regression tests;
lint/format checks and result plots were inspected. About 111 GiB remains free;
no download, destructive cleanup, original-data change or dependency change.


### MSC-RAD4R inspection (2026-11-16; documentation/source review only)

Inspected the official [home](https://mscrad4r.github.io/home/),
[platform/schema](https://mscrad4r.github.io/platform/), sequence lists,
[calibration](https://mscrad4r.github.io/urban/calibration/), download notice,
public issues and published downstream parsing code. No recording or calibration
archive was downloaded, no adapter was implemented, and no MSC result is validated.
Original dataset paper: Choi et al., RA-L 2023,
[DOI 10.1109/LRA.2023.3307005](https://doi.org/10.1109/LRA.2023.3307005).
The full original paper was not accessible in this inspection; do not infer
hardware clock accuracy or complete ground-truth coverage from the ROS packaging.

**Potential contribution.** Automotive Hyundai IONIQ platform, approximately
51.6 km/100 minutes total, urban/rural/loop/smoke categories and clear/night/snow
conditions. Oculii Eagle radar is a useful change from the current Continental
ARS548 pilot. Official rates: radar 15 Hz, Xsens MTi-630 IMU 200 Hz, RTK and GPS
10 Hz, two wheel sensors 100 Hz, lidar 10 Hz, stereo 15 Hz. Radar specification:
79 GHz, range up to 400 m, nominal field of view 113 x 45 degrees and roughly
5,000–20,000 points/scan. Wide nominal elevation coverage does not establish
vertical velocity observability: measure actual elevation distribution, weighted
singular values, vertical information and systematic errors on each sequence.
No barometric stream is listed. Only one 4D radar is listed, so this does not
supply a multi-radar experiment.

**Published channels.** ROS bags expose `/oculii_radar/point_cloud`
(sensor_msgs/PointCloud2), `/imu/data` (sensor_msgs/Imu), RTK `/fix` and `/vel`,
separate `/ublox_gps/fix` and `/ublox_gps/fix_velocity`, plus `/wheel_left` and
`/wheel_right`. The documented radar fields are x/y/z/range (m), alpha/beta
(degrees), power (SNR dB), doppler (radial m/s), recoveredSpeed, denoiseFlag.
Use verified relative Doppler for classical ego-velocity; recoveredSpeed and
vendor denoising must remain separate controls until their processing provenance
is known. Use raw angular_velocity and linear_acceleration, never the AHRS
orientation as estimator input/reference; inspect whether acceleration contains
gravity and whether channels are filtered. Unknown IMU covariance is not zero
physical noise.

**Concrete format/calibration hazards.** The official schema says published xyz
have been changed to lidar coordinates. Determine whether that is an axes-only
rotation or a full origin translation: transforming cloud positions is not the
same as transforming Doppler line-of-sight directions or radar-origin velocity.
If translation was applied, do not normalize lidar-origin xyz as radar rays;
undo the transform or use verified native angles/range. Compose radar–IMU
extrinsics through a verified common camera/lidar frame, keeping lever arms and
sensor origins explicit; avoid applying the same rotation twice. Calibration
pages advertise IMU-camera via Kalibr/imu_tools, lidar-camera and reflector-based
radar-camera calibration, but numerical matrices, transform direction, camera
identity, recording-date applicability, time offsets and uncertainties were not
verified. An [open calibration issue](https://github.com/mscrad4r/mscrad4r.github.io/issues/5)
reports missing procedure links; that does not prove numerical calibration absent.

The authors' Gaussian-RIO [MSC loader](https://github.com/robotics-upo/gaussian-rio/blob/master/gaussian_utils/mscrad4r.py)
reads header timestamps and contains a comment that power/doppler fields are
swapped: it reads named fields then reverses their values, and also remaps xyz.
It comments that input IMU covariances are zero and substitutes 0.01 I. These are
external implementation observations, not verified facts about every release;
do not copy its field swap, rotation or assumed covariance without examining
actual bag field definitions, distributions and stationary/known-motion cases.
[Issue #4](https://github.com/mscrad4r/mscrad4r.github.io/issues/4) separately asks
about Doppler availability; documentation alone cannot settle file contents.
Audit header versus bag-record timestamps, rates, gaps, duplicates, latency,
clock offsets and stationary support before committing to transfer evaluation.

**Reference limitations relevant to our drift question.** Official RTK nominal
accuracy is +/-3 cm, not a verified per-sample 3D bound. The available documented
reference is position/velocity; independent full attitude ground truth was not
established. [Ground-Optimized RIO, section IV-A](https://arxiv.org/html/2502.08093v1#S4.SS1)
explicitly treats MSC ground truth as translation-only, and the inspected loader
constructs position from `/fix`. Thus our full pose RPE/heading and initial-pose
alignment protocol cannot transfer unchanged. Position ATE, endpoint/loop drift
and position increments are feasible after RTK validation; yaw from GNSS course
is only a moving-vehicle proxy with speed/slip/lever-arm qualifications. Do not
create ground-truth pitch/roll from the same IMU being evaluated.

[Issue #3](https://github.com/mscrad4r/mscrad4r.github.io/issues/3) reports large
AHRS yaw drift and jumps in rural A/B recordings against lidar odometry; this
is an unresolved user report, not proof of bad raw gyro or an independently
verified orientation reference. More directly relevant, the
[HeRCULES paper, section II-A](https://arxiv.org/html/2502.01946v1#S2.SS1)
reports substantial MSC RTK height closure errors and erroneous AHRS heading.
Treat this as external evidence requiring our own sequence audit. MSC is useful
for transfer/outage/scene robustness, but is not yet a trustworthy independent
arbiter of our vertical drift. Check RTK status/covariance, discontinuities,
start/end same-place height consistency, antenna–IMU lever arm and altitude datum;
separate horizontal and vertical metrics and exclude unsupported intervals by
predeclared sensor/reference rules, never estimator agreement. Tunnel data may
be a radar stress test but cannot be assumed to have valid GNSS reference inside.

**Conditional minimal sequence selection (not acquired or assigned as an
untouched test yet).** [Urban A0](https://mscrad4r.github.io/urban/urbanA0/),
clear/day 0.8 km campus loop, is a reasonable adapter/format/calibration pilot.
After fixing an Oculii-specific physical noise model and position-only evaluation
protocol, reserve [Loop A0](https://mscrad4r.github.io/loop/loopA0/), clear/day
2.6 km road loop, for longer transfer. Avoid trajectory-based tuning on Loop A0.
Later consider Rural A0/A2 (2.4 km clear/snow repeated route) for weather/geometry
contrast; the above reports make rural reference QA particularly necessary.
Published route descriptions do not establish actual slopes, intermediate stops
or an initial stationary interval; inspect those before promising these tests.
Algorithmic baselines remain original radar–gyro, compensated aiding and ESKF x10;
SNAIL-fitted covariance floors and sensor noise settings cannot be assumed
physically calibrated for Oculii. Any platform-specific parameter changes need
a separate declared protocol, fitted only on the designated development data;
keep SNAIL candidate-v1 and its results unchanged. Wheel observations, if used,
form a separately labelled additional-sensor experiment, with scale/slip checks.

**Storage/access.** The [official notice](https://mscrad4r.github.io/notice/)
links a [Google Drive mirror](https://drive.google.com/drive/folders/1wCoiC4WzlgyLCSZMaYEdFcTqjOc0IkGQ);
NAS links use password `mscrad4r`. This inspection could not enumerate mirror
file sizes or read calibration downloads through NAS at the initial inspection;
the successful Drive follow-up below supersedes that access limitation. License
terms and full bag contents remain unverified. Do not infer
that topic-filtering after download reduces the initial whole-bag download.
The sampled PCD schema uses 44 bytes/point before field-major LZF compression.
Prefer the separately exported PCD/navigation/calibration data over whole bags;
the completed acquisition receipt will establish the measured subset size. Stream/chunk scans on CPU,
retain native timestamps and raw channels, and benchmark a one-minute excerpt
before estimating complete runtime. Start with one recording plus calibration
and references; avoid camera/lidar payloads if genuinely separate downloads
exist. About 111 GiB filesystem space remains. The user subsequently increased
the project budget to 40 GiB and authorized Urban A0 selective acquisition within
1 GiB; this does not authorize full bags or change the requirement for adequate
independent reference quality before trajectory claims.


MSC Drive follow-up: public folder listings and direct downloads were successfully
accessed on 2026-11-16. Verified metadata/probe receipt:
`results/20261116-mscrad4r-drive-inspection-01/inventory.json`; downloaded probe
files are retained beside it (approximately 3.2 MB, hashes and sizes recorded).
This supersedes the earlier inability to enumerate the Drive mirror. Complete
bags are 10,279,462,104 bytes (Urban A0) and 39,229,029,069 bytes (Loop A0).
Separate per-sequence exports exist: `3_RADAR/PCD`, `timestamp_radar.txt`,
`4_NAVIGATION` and `5_CALIBRATION_URBAN`/`5_CALIBRATION_LOOP`. Thus whole bags,
images/lidar and raw calibration recordings are unnecessary for a first Doppler
pilot. Loop additionally has `PCD_denoise`; retain raw `PCD` as primary input.

Urban A0 probe checks: 1,513 radar timestamp rows over 100.793 s, 20,173 IMU
rows and 1,008 RTK rows. The first raw PCD is 211,760 bytes, 7,523 points,
`binary_compressed`, with float x/y/z/alpha/beta/range/doppler/power/recoveredSpeed
and four uint16 flags. Headers confirm field availability but not numerical
semantics: decompression/known-motion validation is still required before deciding
whether the external parser's field swap applies. IMU text has index/sec/nsec
plus 10 numeric channels consistent with acceleration/gyro/quaternion, whose
ordering/conventions remain to be verified. RTK text contains only index/sec/nsec,
latitude/longitude/height: no per-sample RTK status/covariance fields in this export;
the bag may be needed for reference-quality metadata.

The first 5 s of RTK positions move approximately 21.1 m, so initial standstill
cannot be assumed. No later certified stationary window has been established;
this must be resolved before claiming compatibility with candidate-v1. RTK first/
last horizontal separation is approximately 3.74 m with height change -2.283 m;
without verifying identical physical endpoint poses this is NOT a measured closure
error or evidence of height-reference bias. Calibration text supplies numerical
camera–IMU/lidar/radar matrices and camera–IMU time-shift estimates, but these do
not establish radar–IMU synchronization. No calibration is applied yet.

First 50 Urban PCDs total 11,456,231 bytes; extrapolating that sample to the 1,513
timestamp entries gives approximately 0.347 GB, an estimate only. Full Drive PCD
pagination/inventory and exact sum remain unverified; download permission/quota
and per-file format checks must be maintained during transfer. Recommended next
acquisition is Urban A0 raw radar plus timestamps/navigation/calibration parameters
only, with a 1 GiB hard transfer cap and storage reserve. The user authorized
this acquisition and increased the total project budget to 40 GiB on 2026-11-16.
Loop acquisition can wait; a 40 GiB budget is not authorization to fetch full bags.


### MSC Urban A0 acquisition and admission audit completed

User authorized the selective acquisition and increased the total project budget
to **40 GiB** on 2026-11-16. All **1,524 files / 288,752,175 bytes (275.38 MiB)**
are installed under `data/raw/mscrad4r/URBAN_A0`: 1,513 raw compressed PCDs,
radar timestamps, five navigation exports and five calibration text files.
No multimodal bag, image/lidar collection or raw calibration recording was fetched.
The acquisition respected its 1 GiB cap, used six network workers and completed
in 1,458 s. Every stored file size/SHA-256 was rechecked against the acquisition
receipt; these are local integrity hashes, not provider-published checksums.
`download_manifest.json` has `complete: true`; `source_inventory.json` records IDs.
No original SNAIL data was changed. About 111 GiB filesystem space remains.

Added a resumable bounded acquisition entry point `scripts/download_msc_urban.py`,
raw-only MSC text reader and `scripts/audit_msc.py`. Moved the existing shared PCD
reader from the SNAIL adapter to `pcd.py` and added bounded field-major LZF support,
with no new dependency or second active reader. Existing binary PCD behavior is
covered by regression tests. New tests cover literal/overlapping/extended LZF,
truncation/invalid streams, mixed scalar field widths, sec/nsec timestamps,
ignored AHRS data and projected-bearing geometry. All **73 tests**, lint/format
checks and package builds pass.

Verified full-recording audit: `results/20261116-msc-urban-a0-audit-03/` (200 maximum
Cauchy iterations); the 50-iteration control is `...audit-01/`. All raw scans
were decompressed, hashed and inspected; inference velocity fits use native
XYZ with named `doppler`, Cauchy scale 0.25 m/s and no reference/IMU orientation.
All 1,513 fits converge with the 200 cap; actual maximum 121 iterations. With
50 iterations, 268 reach the cap; resulting velocity differences have p95
0.0000461 m/s and maximum 0.00828 m/s. This is mostly strict convergence tolerance,
not evidence of large velocity failures or calibrated uncertainty. Do not change
SNAIL defaults from this development audit. Run `...audit-02/` is explicitly marked
invalid as an iteration ablation because the option was initially recorded but
not forwarded; the defect is fixed and `...audit-03/` verifies >50 iterations.
The first smoke run's spherical-beta interpretation is superseded by corrected
smoke-02 and full audits; historical outputs/source snapshots are preserved.

Actual metadata rates/gaps: radar 15.001 Hz average, max gap 99.7 ms; IMU
200.013 Hz average, median-period rate 239.51 Hz due uneven timestamp intervals,
max gap 7.58 ms; RTK 10.001 Hz average, max gap 108.7 ms. Each is monotonic with
no gap above three median periods. Shared epoch/support does not establish
hardware synchronization or zero radar–IMU latency. The calibration report's
camera-to-IMU shift is -14.549 ms; do not apply it as a radar time offset.

Native PCD XYZ has z as the large forward coordinate, and recorded range equals
its norm in the read float32 data. Reported alpha/beta behave as atan2(x,z) and
atan(y/z), rather than azimuth/spherical elevation. Rounding near simultaneous
+/-90-degree projected angles loses bearing information: the maximum reconstructed
ray difference is 0.624 for a point with z about 2.2e-8 m. Native XYZ is used for
fitting; inverse projected angles are diagnostic only. Named Doppler is negative
for forward apparent static-scene motion and power is nonnegative SNR-like in
the inspected exports; no external parser's field swap or ROS/bag rotation is
applied. Native cloud origin, common camera identity, extrinsic direction and
Doppler sign still require physical cross-checks before full transfer claims.

**Current admission blocker:** no 5-s window passes the descriptive radar-speed
P95 <=0.05 m/s screen; its minimum P95 is 5.385 m/s. RTK first-5-s horizontal
motion is 21.1 m. A covariance-aware stationary initializer has not been certified;
do not reinterpret a moving window as stationary, borrow a known reference
attitude/velocity, or silently change candidate-v1. This is a ~101-s moving
adapter-development recording, not yet the desired longer/sloped/stop-rich test.
Next: inspect standstill availability in another recording before acquiring its
radar, or explicitly derive and separately freeze a reference-free moving-start
protocol. A moving-start protocol would be a scientific change, not a baseline
regression check. Keep MSC Urban A0 as development data.

RTK text contains position only (no fix status/covariance); independent attitude
reference and antenna–IMU offset remain unverified. Endpoints differ horizontally
by about 3.74 m and vertically by -2.283 m, but identical physical endpoint poses
were not established: these are not proven reference closure errors. No ATE/RPE/
heading/trajectory comparison is reported. Exported wheel samples and GPS are
retained for future separate controls; no wheel or GNSS measurement enters fitting.

The supplied Kalibr report lists accel noise density 0.00898871744211 and random
walk 9.50801594079e-5, gyro density 0.00217909117443 and random walk
3.56421180759e-5 (Kalibr SI conventions). These are recorded configuration values,
not independently verified noise estimates; assess their provenance and transfer
before using them. Sensor-specific covariance must not reuse SNAIL's fitted
floors by default. Further ESKF complexity remains conditional on a fair,
physically valid comparison. Full audit runtime is about 25.5 s with one BLAS
thread, with per-scan median/p95 about 16/25 ms; plot and values inspected.


### MSC model evaluation: moving-start development protocol

User requested evaluation of all models on Urban A0. Implemented and ran a
separate, reference-free moving-start protocol rather than falsely certifying
standstill. The original SNAIL candidate-v1/configurations/defaults are unchanged;
all three historical SNAIL position controls reproduce exactly (maximum difference
0 m). New optional initial world velocity is tested in the shared inertial and
ESKF integrators; separate cloud-file indices/timestamps are supported by the
existing radar-only scan-matching baseline.

**Reproducible protocol and outputs:** `configs/msc_evaluation.json`,
`scripts/evaluate_msc.py`; full run `results/20261116-msc-models-01/` contains
28 nominal variants plus 24 masked-radar cases. `summary.md` lists every nominal
model; `report.json`, raw trajectory NPZs, frame velocity/status CSV, conditional
covariances, protocol/source snapshot/hashes and inference checkpoints are retained.
All inference outputs precede RTK reference loading/scoring. Reviewed diagnostics,
readable comparison/divergence figures and outage table are in
`results/20261116-msc-models-review-03/`, reproduced by
`scripts/review_msc_models.py`. No parameter was fitted to RTK trajectory errors.

**Initialization and conventions.** Compose `T_I_R=inv(T_C0_I) T_C0_R` from supplied
calibration. Cam0's intrinsics match the independently named LEFT camera; rotations
pass orthogonality/handedness checks. Lever arm in IMU axes is approximately
[1.407,-0.0185,-0.9355] m. No camera time shift is applied to radar. Native PCD
XYZ/named Doppler is used; no external parser's field swap or additional bag-frame
rotation. Unverified absolute calibration/latency remains a limitation.

Use the first complete five-second radar/raw-IMU window for transported integrated
specific force minus endpoint IMU-origin velocity change, as in compensated aiding.
No quaternion, wheel, GPS, reference pose or future samples enter initialization.
Actual prefix ends 5.1068 s after the first IMU sample. Initial world-from-IMU
rotation vector is approximately [0.01960,0.04755,0] rad (yaw gauge), initial
velocity [6.5363,0.0668,-0.5944] m/s. Initial gyro/acceleration biases are **assumed
zero**, with std 0.01 rad/s and 0.2 m/s², not estimated from moving data. Initial
roll/pitch/yaw prior std is 5 deg; velocity/rotation/gyro-bias covariance coupling
is propagated through the initialization transform. Gyro sample covariance uses
the supplied Kalibr density and observed prefix median interval, an approximation
in the presence of timestamp jitter. Bootstrap gravity magnitude is 9.893 m/s²
and passes the predeclared guards. Synthetic tilted constant acceleration validates
this bootstrap under its bias/extrinsic assumptions; it is not an independent
calibration or proof that its real-data initial tilt/bias is accurate.

All methods share that prefix and initial state. Thus the inertial control is
**IMU propagation after common radar/raw-IMU initialization**, not pure IMU-only
navigation with an observable initial speed. Radar+ICP uses the common initial
IMU gravity alignment, then no ongoing IMU. Frame velocities are OLS, heuristic
SNR-WLS, Cauchy/Welsch IRLS (0.25 m/s scale, 200 iterations), and RANSAC (100 trials,
0.25 m/s gate, seeds 0/1/2). Nonconverged Welsch frames (32/1513) are explicitly
rejected; the trajectory is supported because remaining gaps stay within 0.6 s.
Cauchy converges on all frames. No interpolation fabricates rejected radar scans.

**Uncertainty and model inventory.** Conditional covariance uses fixed Cauchy
influences, assumed Doppler std 0.1 m/s and bearing std 1 deg in canonical FLU
spherical axes, then transports back to native axes. Add native std floors
[0.05,0.10,0.05] m/s; no SNAIL-fitted covariance floors or RTK refit are reused.
These are explicit engineering assumptions, not measured Oculii noise or a
consistency guarantee. SNR-WLS assumes sigma proportional to 10^((10-power)/20),
clipped to [0.5,5] times 0.1 m/s; no calibrated SNR-variance relation is claimed.
Compensated windows/gain/rejections remain as configured in the SNAIL candidate.

Compared seven radar/gyro streams, inertial propagation, compensated and coasting
variants, planar radar+ICP and 17 ESKF variants: SNAIL base densities with all
factors 1/3/10/30, accel-only and gyro-only white factors 3/10/30, white x10 with
bias-RW factors 1/30, radar spacing 0.2/0.5 s, and supplied Kalibr densities x1/3/10.
Stationary-update variants are inapplicable without certified stops; a moving
std*sqrt(dt) proxy cannot identify stationary noise. Tight coupling, factor graphs,
barometric and multi-radar estimators are not implemented/data-supported and are
not claimed evaluated. Historical oracle/SNAIL calibration diagnostics are not
transfer estimators. `status=ok` means finite execution, not acceptable accuracy.

**Evaluation.** Common scored interval is 95.182 s / approximately 813.95 m after
bootstrap, with a half-second reference boundary guard for centered 1-s course.
WGS84 geodetic positions are converted to local ENU; altitude datum is unverified.
Primary ATE fits one yaw plus 3D translation, without scale, preserving gravity.
Report standard SE3 no-scale ATE too. Endpoint/height and 1/10-s world-position
increments use one yaw fitted to the first 2 s, not local independent alignment.
Course compares estimated radar-forward direction to 1-s RTK travel direction
above 3 m/s; this is a **travel-course proxy**, not independent attitude truth.
Unknown RTK antenna–IMU lever arm, missing RTK status/covariance and possible
reference height error apply to all metrics. Full pose RPE/attitude errors are
unavailable. These metrics/protocol differ from SNAIL, so compare models within
this table, not raw ATE numbers across the two datasets.

| Model | Yaw-only ATE m | SE3 ATE m | Position increment 1/10 s m | Endpoint m | Final z m |
|---|---:|---:|---:|---:|---:|
| Cauchy radar–gyro | 6.962 | 2.438 | 0.601/5.178 | 7.028 | -2.185 |
| Compensated | 5.109 | 4.836 | 0.475/3.658 | 22.230 | -21.321 |
| Radar+ICP | 11.499 | 9.598 | 1.045/8.892 | 40.289 | -34.936 |
| IMU propagation, shared bootstrap | 465.962 | 458.545 | 24.852/246.270 | 1971.682 | -46.034 |
| ESKF SNAIL x1 | 662.089 | 661.763 | 40.459/388.600 | 2713.324 | -235.047 |
| ESKF SNAIL all x10 | 24.122 | 21.981 | 3.439/21.877 | 71.081 | +21.084 |
| ESKF accel white x30 only | 4.868 | 4.726 | 2.020/11.529 | 16.353 | -8.304 |

OLS/SNR-WLS yaw-only ATE is 85.09/51.48 m, Welsch 9.00 m; RANSAC seeds give
8.82–9.06 m. On 1,395 common converged frames, lever-corrected speed-magnitude
RMSE against centered 1-s RTK displacement is approximately Cauchy 0.144,
RANSAC 0.158–0.159, Welsch 0.414, OLS 0.928 and SNR-WLS 1.088 m/s. This is a
speed proxy with reference/antenna-offset limitations, not vector velocity truth.

**Failure diagnosis and decision.** Compensated aiding improves local increments
and yaw-only ATE, but worsens endpoint/height; original Cauchy height partly
cancels earlier drift. SE3 alignment reverses the ATE ranking because it can tilt
the path; no single-metric winner is justified. The best-ATE ESKF accel-x30 case
has ~4x compensated 1-s increment error and sample-to-sample jumps up to 11.4 m;
do not promote it merely for ATE. SNAIL x1 and Kalibr x1 accept only 28.2%/18.5%
of radar updates, with no acceptance after about 29.7 s: gating locks them into
inertial drift. SNAIL all-x10 accepts 99.5% but still makes 12.0 m position steps
and has course-proxy RMSE 11.5 deg vs Cauchy/compensated about 1.65/1.62 deg.
Gyro-only x30 has a 1,579 m reacceptance jump despite a much smaller endpoint;
that endpoint cannot certify a valid trajectory. Covariances remain numerically
PSD, which does not establish model accuracy/consistency. Evidence implicates
model/uncertainty/bias/initialization mismatch and gate lockout; it does not isolate
hardware defects or a unique calibration cause.

For masked-radar tests, all tilt observations are rebuilt from remaining scans;
no accepted window crosses the outage. Nominal coasting equals compensated exactly.
Mean 5-s outage displacement proxies (two locations) are Cauchy extended hold
5.705 m, compensated hold 6.763, coasting 5.505, ESKF all-x10 8.574; corresponding
5-s recovery displacement proxies 2.945/1.827/1.858/11.362 m. Holding beyond the
0.6-s operational radar age is diagnostic only; do not call its output uninterrupted
availability. Unlike the SNAIL pilot, ESKF x10 has no outage advantage here.

Retain Cauchy radar–gyro and compensated aiding as complementary controls.
Before more ESKF complexity or calibration-state tuning, independently audit
initial bias/tilt, common sensor frames/latency, systematic vertical Doppler error
and reference origin/height quality. A separate standstill calibration or a
stationary-start recording remains valuable to isolate the moving-bootstrap
assumptions. This is a bounded negative transfer result, not a claim that ESKF
is intrinsically inferior or that the RTK vertical reference is exact. All 79 tests,
lint/format/build checks pass; all 52 outputs are finite, metrics recompute exactly,
plots inspected and original SNAIL controls unchanged. Full run took about 182 s
with one BLAS thread; no new download or dependency, approximately 111 GiB free.


### Evaluated sequence speed and reflection contamination

`scripts/scene_statistics.py` recomputes point-weighted static-Doppler residual
fractions using saved converged Cauchy velocities and raw clouds over the matched
scored intervals. Checked report/source snapshot: `results/20261116-scene-statistics-01/`.
Mean reference speed is path length / duration, including stops but excluding the
initialization prefix: pilot 2.029 m/s (7.30 km/h), January 2.676 (9.63), rain/night
2.437 (8.77), MSC Urban A0 8.552 (30.79). This is scalar speed, not signed vector
velocity or a statistic for the entire published dataset collection.

At |doppler + unit_ray dot Cauchy_velocity| >0.5 m/s, fractions of valid reflections
are respectively 2.658%, 3.403%, 2.899%, 32.322%. Threshold sensitivity >0.25/>1.0
m/s is pilot 4.389/1.122%, January 5.376/1.508%, rain 5.002/1.027%, MSC
38.151/26.539%. These are **Doppler-inconsistent reflection proxies**, not verified
moving-object fractions: multipath, bearing/calibration error, noise and estimator
bias contribute; tangentially moving objects may remain indistinguishable from
static. Each detection/frame is counted, not each unique object. No semantic
motion labels or unverified denoiseFlag interpretation are used. Faster motion
also magnifies bearing-error contributions, so the between-sensor difference
cannot be attributed solely to more traffic. No estimator/protocol change.

### MSC Doppler-wrap transfer check (2026-11-28)

Compared the cascade control, saved spatial reseed, and causal continuity
selection among already admitted local-fit modes on matched Urban A0 and Loop
A0 intervals. The continuity pass exactly reproduces the reseed metrics on
Loop (221 changed candidate choices in 646 target scans) and the control on
Urban (no target scans); it adds no measurable gain. The Oculii Eagle G7
manual specifies maximum radial speed ±86.8 m/s. A full streamed PCD audit
found 0/8,081,705 Urban detections outside that range and 171/27,984,249 Loop
detections outside it, including physically implausible outliers up to
2,196 m/s. Do not automatically wrap or repair these outliers. The existing
cascade vehicle speeds peak at 11.63/18.81 m/s, so no evidence currently
justifies transferring RaDICaL's ±30.725 m/s wrap search to MSC; a doubled
173.6 m/s period is conditional on the range being a modulo span and is not
confirmed by the range spec alone. The new-wrap transfer is therefore a
documented negative result, not a tested corrected trajectory. Details, plots,
metrics, audit, caveats, and reproduction command:
`results/20261128-msc-continuity-transfer-02/findings.md`.
