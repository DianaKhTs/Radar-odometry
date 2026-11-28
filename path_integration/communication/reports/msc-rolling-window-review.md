# How the MSC-RAD4R rolling-window estimator works

*Implementation and evidence review, 18 November 2026*

The selected policy, `seed8-lag3-final1`, is a **delayed, two-stage velocity
estimator**. First it uses neighboring radar scans to initialize an alternative
Cauchy fit when a scan looks unreliable. Then it smooths the selected velocities
with a quadratic objective and integrates each committed velocity into position.
The two stages have different jobs. The first can change **which motion the
scan supports**. The second governs **how quickly reconstructed velocity can
change**. Experiments on Loop A0 show that shrinking the first window can be
far more damaging than shrinking the second.

This is the rolling version of the **lean endpoint-priority pipeline**. Its
matched comparison is the lean batch model from 18 November. The 9.679 m RMS
Loop A0 trajectory from the earlier fixed-smoothing study uses a different
tilt and smoothing recipe. The rolling model improves the latest batch
endpoint on Loop A0 while the earlier recipe still has lower route RMS.
[Batch component audit](../../results/20261118-msc-endpoint-model-01/findings.md)
and [rolling findings](../../results/20261118-msc-fixed-lag-selected-01/findings.md).

## 1. From a radar point to a world velocity

A stationary reflector with unit bearing `u` measures radial velocity
`d ≈ −uᵀ v_R`, where `v_R` is the radar origin's velocity expressed in radar
axes. A single point constrains one projection. A scan with sufficiently varied
bearings can constrain three velocity components. Poor directional spread can
make a component weak even when the fit converges. Moving objects and multipath
can also supply coherent sets of returns that favor a different velocity.

Per-scan input comes from the existing recovery cascade. It retains the initial
converged Cauchy fit, then tries guarded extension, Cauchy initialized by a
least-absolute-deviation fit, and guarded direct use of that fit when needed.
Scans without an accepted fit are absent from the rolling velocity knots. The
rolling runner takes these archived outputs and reruns raw cloud fits only for
its targeted alternative mode search. The inherited gap guards reject data with
accepted radar knots more than 0.8 s apart or raw IMU samples more than 0.03 s
apart. They operate during scene loading in this replay.

At each accepted radar knot, the selected native velocity is converted to the
IMU origin and then to the world frame:

```text
y = R_WI [R_IR v_R − (ω_I − b_I) × r_IR]
```

`R_IR` maps radar vectors into IMU axes. `r_IR` is the displacement from IMU
origin to radar origin in IMU axes. The cross product removes the velocity of
the radar due solely to rotation around the IMU origin. `R_WI` maps IMU
vectors into world axes. Velocities are in m/s, the arm in m and gyro rates
in rad/s. The initial attitude comes from the earlier radar/accelerometer
gravity bootstrap. Raw gyro is integrated on SO(3) with midpoint rates and
interpolated to radar times. Loop A0 applies a full gyro offset after its first
confirmed stop, with no attitude tilt reset. Urban and Loop B0 use the full Loop
A0 offset from their estimator startup. The stop estimate presumes zero angular
rate, and transfer presumes compatible mounting axes and bias across sessions.
Loop B0 retains its 33.68 s delayed startup.

There are **two projection streams** in the code. For the seed smoother, the
original cascade velocities use the zero-bias gyro projection and matching raw
gyro lever-arm term. The smoother's candidate is transformed back to native
radar axes using those same terms. For the final observations, the winning
native Doppler mode is projected again using the corrected attitude and gyro.
This distinction preserves the batch pipeline's seed convention while giving
the final trajectory the calibrated projection.
[Scene loading and projection](../../scripts/evaluate_msc_fixed_lag.py#L38)
and [gyro update](../../src/dsp_project/stop_validation.py#L134).

## 2. Why the first window changes the answer

**Reliability.** The input feature measures residual support and directional
conditioning for the original cascade estimate. Its inlier band allows for
Doppler and bearing error. A scan is flagged if support is below 0.5, condition
number exceeds 20, or it required numerical recovery. A flagged knot falls to
confidence 0.05, which tapers linearly back to one at 0.5 s on either side.
Overlapping tapers take the minimum. The first 10 s of estimator time are
protected at confidence one. This is a radar-based engineering weight.
The archived selected policy uses no accelerometer innovation in confidence.

**Seed estimation.** If a newly eligible knot lies within 0.5 s of a
confidence-below-one knot, the runner builds a seed with a robust Huber velocity
smoother over the currently available radar buffer. Each measurement is weighted
by confidence times its nominal sample-time weight. The time weight is computed
on the original radar clock before filtering rejected scans, so a survivor
next to a gap does not acquire the full gap as extra measurement weight.
The Huber step is component-wise in world velocity, with residual scale 0.3 m/s
and breakpoint 1.5 in normalized units. Its edge smoothing time scale ranges
from 0.3 s at full confidence to 0.965 s when both adjacent confidences are
0.05. This lets neighboring reliable velocities shape the seed in weak regions.
A seed solve that hits its iteration cap falls back to a quadratic solve for
that tick. The selected replay recorded no such fallbacks.

**Candidate selection.** The world seed only initializes an alternative
full-cloud Cauchy fit in radar axes. The Cauchy objective remains a function of
the individual Doppler residuals, with scale 0.25 m/s. Its IRLS weights are
`1 / (1 + (residual / scale)^2)`. That objective can have competing minima, so
different initial values can converge to different velocities on the same scan.
The alternative must converge within 1,000 iterations, differ by at least
0.5 m/s from the existing result, and pass full-rank, condition ≤100, inlier
fraction ≥0.10 and speed ≤40 m/s gates. It must also have strictly greater
**spatially balanced support**. For each 10° azimuth by 10 m range tile
containing at least ten points, compute the fraction within 0.5 m/s residual
and average those fractions over tiles. Equal tile weights limit the influence
of a dense patch. They do not identify which objects are stationary. The
original mode is kept if the alternative fails, ties, or is insufficiently
different. Confidence remains the weight derived from the original scan.
The active policy evaluates one alternative per targeted scan and keeps the
decision once made.
[Confidence and taper](../../src/dsp_project/velocity_bridge.py)
and [candidate fit and score](../../src/dsp_project/doppler_hypotheses.py#L28).

## 3. What rolls, what waits and what gets committed

The runner ticks every **0.25 s**. Each radar knot has a measurement timestamp
and an availability timestamp. The latter waits for both the right-hand gyro
sample used in interpolation and the next nominal radar timestamp used in the
sample-time weight. Input is simulated as arriving in timestamp order. The
selected policy uses the following sequence on a normal tick:

```text
At tick time T

admit radar records with availability ≤ T
retain raw history back to 8 s before the previous reseed frontier
    │
select modes for unprocessed knots with measurement time ≤ T − 3 s
    │                         append projected velocity and weight
solve quadratic smoothing over the selected knots in the final queue
    │
commit uncommitted knots with measurement time ≤ T − 4 s
    │
integrate their velocities once, then condense older final observations
```

At the 100 s tick, the reseed stage can process eligible knots through 97 s
and the final stage can commit through 96 s, subject to actual availability and
sampling. Thus the second stage gets about 1 s of selected velocity look-ahead
for a knot near the commit cutoff. The two delays add, and waiting for the next
tick adds up to another 0.25 s under the tested conditions. **The 8 s history
is retained context, not additional output delay.** Measured raw buffer span
reached 11.46 s because it includes history, the undecided right side of the
window and discrete knot/tick boundaries.

The final queue keeps approximately 0.25 s of explicit past relative to its
latest committed knot and all pending selected observations. A commit freezes
an emitted time, velocity and position. Later local solves may change the
latent fitted velocities for old knots still represented in the objective.
The position accumulator uses the already emitted previous velocity, so those
changes never rewrite the emitted trajectory. A tick can emit multiple radar
knots. This explains why 4 Hz scheduling and the radar-rate knot stream are
different quantities.
[Clock, queues and commits](../../scripts/evaluate_msc_fixed_lag.py#L206).

## 4. Why the old velocity data fit into four numbers

For projected observations `y_i`, nominal time weights times confidence
`w_i`, and successive accepted knot spacings `Δt_i`, the final solver
minimizes the following objective up to a common positive scale:

```text
J(v) = Σ_i w_i ||v_i − y_i||²
     + Σ_i (τ² / Δt_i) ||v_(i+1) − v_i||²,     τ = 0.3 s
```

The second term is a time-weighted penalty on the first derivative of
velocity. It prefers smaller accelerations, but admits larger ones when
measurements support them. A small confidence allows the fitted velocity
to move farther from the observation. Fixed `τ` sets the derivative
penalty. Because confidence still affects the data term, the effective
amount of smoothing varies with reliability. The quadratic problem has
one sparse tridiagonal system for each of the three velocity components.
The earlier seed stage uses a different, robust objective.

When the oldest explicit knot `x` is evicted, all its earlier information is
already represented by `a ||x||² − 2 b·x`. Include its current observation
`y` of weight `w` and its coupling `k = τ² / Δt` to the next knot `z`.
Then the optimal value of the eliminated velocity and the propagated
coefficients are:

```text
A = w + a              B = w y + b
x* = (B + k z) / (A + k)

a_next = k A / (A + k)
b_next = k B / (A + k)
```

Substitution leaves `a_next ||z||² − 2 b_next·z` plus an irrelevant constant.
The solver combines that term with the first retained observation using total
weight `w_z + a_next` and effective observation
`(w_z y_z + b_next) / (w_z + a_next)`. The summary is one scalar weight and
one 3-vector. This is exact Schur elimination for the **quadratic left
boundary with the same selected observations, weights, and right boundary**.
The short look-ahead and immutable releases can still produce a different
trajectory from the full batch. Exact elimination also does not extend to the
Huber seed, where weights change during optimization. [Boundary implementation](../../src/dsp_project/fixed_lag.py)
and [equivalence test](../../tests/test_fixed_lag.py).

Integration uses the trapezoidal increment between consecutive committed
world velocities. Linear velocity interpolation defines the exact
within-interval integral used by the offline query grid. Its output samples
are indexed by measurement time. A live display must wait until the right
velocity knot is committed before treating an interpolated interior position as
final. The replay publishes knot commits and builds the dense trajectory
afterward. It starts the dense path at the first query time.
[Smoother and integration](../../src/dsp_project/offline_velocity.py#L33).

## 5. What the experiments actually establish

Horizontal RMS is the RMS XY position error over the scored timestamps.
Endpoint is the XY error at the last scored sample. Within each recording
the batch and rolling paths share the time support, fixed yaw and initial
translation against RTK at unit scale. RTK enters after saving estimates.
These are development replays, with an engineering acceptance rule of at most
5% degradation in **each** of the two metrics **on each** recording.

| Recording | Batch → rolling endpoint | Batch → rolling XY RMS | Targeted refits / replacements |
|---|---:|---:|---:|
| Urban A0 | 4.255 → 4.257 m | 2.595 → 2.637 m | 0 / 0 |
| Loop A0 | 7.605 → 5.545 m | 13.027 → 12.387 m | 645 / 221 |
| Loop B0 | 14.986 → 15.568 m | 10.092 → 9.961 m | 317 / 27 |

**The main failure mechanism is visible in a controlled replay.** The shortest
Loop A0 setting replaces only 50 modes and ends 130.10 m from RTK. The
condensed compact setting with rolling mode choices ends 81.40 m away.
Supplying the batch-selected modes to that same compact policy yields a
5.33 m endpoint and 12.45 m RMS with about 2.00 s scheduled delay. This
test uses future-derived batch choices as a diagnostic. It shows how well
the short downstream smoother can work with good inputs. The selected
configuration finds usable modes with its own rolling context and was the
lowest-delay tested shared pass. An alternate tested pass retained up to
9.60 s of radar history at the cost of 5.25 s scheduled delay. Adjacent tests
failed on Loop A0 even with a longer nominal delay, which shows that elapsed
delay alone does not substitute for the right historical context.
[Short-window runs](../../results/20261118-msc-lag-loop-02/report.json),
[mode isolation](../../results/20261118-msc-lag-isolation-01/report.json)
and [memory tradeoff](../../results/20261118-msc-lag-bound-5-01/report.json).

**The end of a file changes the schedule.** The final tick explicitly flushes
uncommitted knots, including any last-scan weight that requires an
end-of-stream declaration. Those knots have less future context.
The comparison also passes on the last normal committed prefix, where
rolling versus batch endpoint is 4.741 versus 4.739 m on Urban, 6.941 versus
8.836 m on Loop A0 and 15.079 versus 14.456 m on Loop B0. These are endpoints
at earlier, common stopping times. Separately, removing input after an
approximately 80% cutoff reproduces the first 1,088, 4,004 and 2,487 commits
respectively, including release timestamps and velocities. This validates
prefix behavior for the tested rolling inputs and cutoffs.
[Prefix and pre-flush receipt](../../results/20261118-msc-fixed-lag-selected-01/verification.json).

## 6. Limits of the implementation and the evidence

| Question | What is supported |
|---|---|
| Is it a joint fixed-lag navigation estimator? | Only the local velocities are optimized. Gyro attitude and bias enter as supplied states, and position is accumulated after commitment. There is no attitude or bias correction from trajectory residuals. A joint radar/IMU optimizer such as [BRIO](https://arxiv.org/abs/2408.05764) uses a different state and objective. |
| Does the window improve observability? | Neighboring velocities help choose among Doppler modes. They add no independent absolute position or heading measurement, and the regularizer cannot restore a poorly constrained vertical component. Persistent velocity or yaw error still accumulates into position. |
| Is the input baseline safe? | A geometry or recovery flag may miss a convincing but wrong original mode. Mode differences must pass gates and have better tiled support. The original remains if no admissible alternative wins. A wrong choice persists once released. |
| Does bounded buffering mean the actual runner has bounded total memory? | The core retains two bounded working queues under the tested input rates. The executable preloads full time, velocity, gyro and feature arrays and saves a full emitted archive. The reported 170 raw records, 68 final entries and 12.4 MB of compressed pending PCD input are measured queue indicators, not process RSS or worst-case storage caps. |
| Does the timing establish real-time operation? | Recorded peak tick compute was 0.141 s with one BLAS thread against a 0.25 s period. The experiment includes targeted refits from PCD and smoothing on supplied inputs. Live scan recovery, sensor ingestion and synchronization, and startup are outside that measurement. The 4.25 s figure is scheduled lag, excluding compute and transport. |
| What survives missing or reordered data? | Loading enforces fixed radar/IMU gap guards on the recorded streams. Scheduling assumes the availability timestamps are ordered, as required by its binary search. Sensor reordering, stalls, missing files and recovery/restart policy need separate runtime evidence. |
| What generalizes? | The shared guard passed on three recordings used in policy selection. Cross-session gyro bias stability, absolute vertical accuracy, fresh-drive performance, and delay/throughput on target hardware remain open. The RTK reference has an unverified antenna offset. |

An end-to-end implementation would need an ingest contract that emits accepted
knots and availability markers in order, implements the startup and gyro
updates causally, and makes sensor outages and flush explicit. To establish that
contract, test live input timing and repeated prefix cuts including stop
activation and long gaps. Report mode changes and end-to-end latency alongside
matched horizontal metrics. These checks target the differences between the
bounded core and the replay harness.

## Verification performed for this review

I ran the selected policy again on all three recordings in a fresh temporary
output directory with one BLAS thread and prefix checking. All five arrays
(`time`, `position`, `radar_time`, `velocity`, `release_time`) matched the archived
arrays bit for bit on every recording. Scores, refit/replacement counts,
flush counts, and prefix-check counts also matched. The source and input
SHA-256 entries in the selected report matched current files. The existing
quadratic-boundary equivalence test passed. The maximum Loop A0 tick compute
in this rerun was about 0.140 s. The replay timing is machine and load dependent.

- [Selected policy configuration](../../configs/msc_fixed_lag_boundary.json)
- [Replay command and source inputs](../../README.md#bounded-memory-replay-of-the-endpoint-model)
- [Selected metrics and queue/timing evidence](../../results/20261118-msc-fixed-lag-selected-01/report.json)
- [MSC-RAD4R dataset and sensor documentation](https://mscrad4r.github.io/home/)
