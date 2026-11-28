# Reconstructed radar point clouds: problems, evidence and development handoff

**For:** team discussion and a subsequent GPT Codex research task  
**Evidence reviewed:** 17 November 2026  
**Dataset:** RaDICaL, July `2020-07-24-16-13-46`, restored Bartlett/Capon exports

## The main message

We recovered usable files, but we have not established that their detections are
reliable odometry measurements. File integrity and physical measurement validity
are different questions.

The most visible problem is strong zero-Doppler content combined with large
differences in estimated reflection angles. With all eligible detections, the two
exports imply radically different vehicle velocities. Removing zero-Doppler
detections makes their velocity estimates and short integrated paths more
consistent, but loses about half the sampled frames and leaves outliers. It is
a useful diagnostic, not a completed repair.

Our next useful step is a small, controlled audit of the reconstruction pipeline
and raw range-Doppler measurements. More trajectory smoothing cannot establish
that the underlying detections describe vehicle motion correctly.

## 1. What data we actually have

- Both exports come from the **same July recording**: all 10,030 exported frame
  timestamps match the source bag's radar recording timestamps exactly. Each
  export contains 618,871 detections. Bartlett and Capon are alternative angle
  estimates, not independent recordings or independent validation data.
- ZIP checksums/CRC and essential NPZ fields were checked. Planar coordinates
  are finite and satisfy `hypot(x, y) = range`. This verifies storage and internal
  consistency, not physical correctness of angles, Doppler or calibration.
- Cloud metadata assumes **x forward, y left and zero elevation**. There is no
  measured vertical coordinate. These clouds require a planar observation model;
  adding a zero z column does not create observable 3D velocity.
- July includes raw gyro, accelerometer, RGB and depth. The June bag is a different
  recording and has no IMU topic. Do not mix the two.
- Radar acquisition latency, physical Doppler sign, array/channel calibration,
  metric radar-IMU extrinsics and July-specific camera calibration remain
  unverified. Exact bag-record timestamp matching does not prove synchronization.
- No platform trajectory ground truth was found in the supplied bags or clouds.
  This does not prove that a separate reference is absent from the wider release.

## 2. What is wrong, and how strongly do we know it?

### A. Zero-Doppler detections dominate the exports

Across all frames, **451,949 / 618,871 detections (73.028%)** occupy the zero
Doppler bin. Seventeen frames contain only zero-bin detections. These counts
match in both exports. This is a quantized Doppler statistic, not the fraction of
stationary objects or the percentage of frames where the vehicle is stopped.

For a stationary-world reflector, the nominal planar model is

```text
d_i = -[cos(theta_i), sin(theta_i)] v + error_i
```

Here `d_i` is signed radial velocity in m/s, `theta_i` is bearing in radians and
`v` is radar translational velocity in its local plane. This model assumes static
reflectors and correct sign/geometry. A zero return constrains one projection of
velocity; it does not directly mean that the vehicle's speed is zero.

Zero bins can include legitimate low radial motion, quantization effects,
moving-object returns or rig-fixed/electronic clutter. **The present evidence
does not identify the cause of every zero-bin detection.** Road images include
both driving and genuine stops. Blanket deletion can remove valid observations
and change the selected population.

### B. The same range-Doppler detections receive very different angles

For all 451,949 paired zero-bin detections, identities, timestamps, range,
radial velocity, power and noise match exactly between exports. However:

| Paired zero-bin statistic | Observed value |
|---|---:|
| Different angle estimates | 92.93% |
| Median absolute angle difference | 3.5 degrees |
| 95th percentile absolute angle difference | 67.5 degrees |
| Median planar point separation | 1.17 m |
| 95th percentile planar point separation | 22.10 m |

Thus these are the same source detections, but not identical spatial points.
Because bearing determines how Doppler constrains vehicle velocity, angle
differences can substantially change the inferred motion. This does **not** prove
that one angle method is correct, or that each detected RD cell is one resolved
physical object. Array geometry, channel ordering, TX compensation, calibration
and angular estimator assumptions need checking.

### C. Robust velocity fitting does not resolve the disagreement

The existing pilot uses every fifth frame: 2,006 matched frames over 330.84 s,
approximately 6 Hz. Cauchy fitting results are:

| Detection selection | Bartlett admission | Capon admission | Bartlett median speed | Capon median speed | Paired velocity RMS difference |
|---|---:|---:|---:|---:|---:|
| All eligible | 93.7% | 98.9% | 5.240 m/s | 0.019 m/s | 8.047 m/s |
| Range >=8 m | 93.3% | 98.9% | 6.038 m/s | 0.018 m/s | 9.470 m/s |
| Zero Doppler removed | 51.4% | 49.7% | 9.588 m/s | 9.485 m/s | 0.920 m/s |

"Eligible" means range >=1 m and not at the angle-search edge. Medians use each
method's admitted population. Paired discrepancies use the intersection of
admitted frames: 1,857 / 1,853 / 961 respectively. Neither is an accuracy metric.

With all eligible points, Bartlett frequently produces dominant nominal lateral
motion: median absolute lateral velocity 4.867 m/s versus forward 0.827 m/s.
Capon often implies near-zero motion. This is consistent with zero-bin geometry
driving misleading motion solutions, under the nominal mounting interpretation.
Robust-loss convergence and algebraic admission do not establish ego-motion.

### D. Removing zero Doppler improves agreement but does not recover a route

The saved integrations use Cauchy velocity, nominal yaw rate `-gyro_y`, zero
assumed gyro bias and planar motion. Invalid fits or radar gaps >0.25 s split
paths and reset position to a new local origin. They reconstruct the radar
origin, without an assumed radar-IMU lever arm.

- Bartlett admits 1,031 frames and produces 94 local segments; its longest is
  46.37 s at recording time 62.37-108.74 s.
- Capon admits 997 frames and produces 93 local segments; its longest is
  32.51 s at 2.31-34.82 s.
- On the **same** longest common interval, 2.31-34.82 s, their paths differ by
  **1.046 m RMS**, with **1.260 m endpoint separation**.

That agreement is encouraging but not independent validation: both paths share
the RD observations and gyro. The individual longest segments cover different
intervals. No complete route, ATE or ground-truth accuracy is available.

![Matched nonzero-Doppler paths and internal separation](../figures/restored-nonzero-trajectories/matched_nonzero_trajectories.png)

![Longest individual paths and supported segments](../figures/restored-nonzero-trajectories/nonzero_segment_coverage.png)

### E. Other unresolved measurement problems remain

- **Doppler wrapping:** spacing is about 0.480 m/s, with a nominal unambiguous
  interval of approximately +/-15.36 m/s. About 10.3% of eligible nonzero returns
  lie at |Doppler| >=14.4 m/s. This motivates an alias audit; it is not a measured
  alias-error fraction. No validated unwrapping has been applied.
- **Outliers:** nonzero-only Cauchy fits still include velocities over 40 m/s
  (one Bartlett, five Capon) and large all-point residuals. They were not clipped
  from the saved trajectories to make figures look better.
- **Coherence filtering:** thresholds 0.6 and 0.8 were tested while retaining
  coherent zero returns. Coverage and spikes remain problematic; neither
  threshold was promoted. Coherence is not calibrated inverse variance.
- **Calibration and reference:** an image projection matrix is not a metric
  radar-IMU rigid transform. Existing inspected projection calibration does not
  establish the required lever arm. RGB-D cannot yet provide a defensible metric
  reference without July-specific calibration and depth-quality checks.

## 3. Proposed next investigation

This is a proposed research-agent task, not work performed in this document.
RaDICaL is currently paused in the specification; resume it only when assigned.

1. **Reproduce the evidence first.** Verify counts, paired identities and saved
   fit/path summaries before changing reconstruction. Preserve the existing
   all-point and nonzero-only controls.
2. **Choose a bounded, documented pilot.** Inspect a few short driving, turning
   and stopped windows using radar/IMU/image evidence, without choosing windows
   solely for favorable trajectory agreement. Record frame IDs and exact times.
3. **Audit raw-ADC to RD conventions.** Verify I/Q ordering, TX/RX/chirp layout,
   FFT axes, shift/sign, bin-to-unit conversion, windowing and normalization
   against export metadata. Compare source cells and reconstructed RD maps.
4. **Test suspected causes separately.** Compare unchanged processing against
   explicitly defined DC/clutter suppression. Audit array ordering, TX motion
   compensation and angular support. Keep detection identities where possible,
   so changed detections can be separated from changed angles.
5. **Evaluate tradeoffs before reintegrating.** Report zero/near-zero behavior
   during both driving and stops, admission and geometry, residuals, velocity
   discontinuities, implausible speeds, paired disagreement and runtime. Use the
   same windows/frames for comparisons and disclose changed support.
6. **Integrate only supported estimates.** Reuse the planar segment integrator;
   retain gaps and failed fits. A longer path alone is not success. Expand beyond
   the pilot only after the measurement-level evidence is interpretable.

An audit may conclude that a proposed change does not help. That is preferable
to manufacturing continuity, fitting unverified calibration or selecting a
method merely because two related exports agree.

## 4. Codex starting point

All paths below are relative to the **research repository root**, the parent of
`communication/`. Do not resolve these paths relative to this report's folder.

| Purpose | Existing location |
|---|---|
| Instructions and current scope | `AGENTS.md`, `project_specifications.md`, `diary.md` |
| Raw July bag | `data/raw/radical/bags/2020-07-24-16-13-46.bag` |
| Compressed original exports | `data/processed/radical/2020-07-24-16-13-46/team_exports/` |
| Import/schema/source mapping | `results/20261117-radical-local-audit-01/findings.md` |
| Paired zero-bin evidence | `results/20261117-radical-zero-doppler-ratios-01/summary.json`, `cross_export_identity.json` |
| Primary experiment and limitations | `results/20261117-radical-planar-02/findings.md`, `report.json` |
| Matched paths | `results/20261117-radical-planar-02/diagnostics/` |
| Coherence ablation | `results/20261117-radical-coherence-01/` |
| Calibration audit | `results/20261117-radical-calibration-inspection-01/findings.md` |
| Protocols | `configs/radical_planar_feasibility.json`, `radical_planar_coherence.json` |
| Reusable fits and integration | `src/dsp_project/planar_velocity.py` |
| Existing entry points | `scripts/audit_radical_local.py`, `evaluate_radical_planar.py`, `diagnose_radical_planar.py` |
| Focused tests | `tests/test_planar_velocity.py`, `test_radical_planar.py`, `test_radical_local_audit.py` |
| Communication figures and replay checks | `communication/figures/restored-nonzero-trajectories/` |

The older `20261117-radical-planar-01` IMU diagnostic was superseded by `-02`
for clock/split handling; use `-02` as the primary evidence. Its velocity fits
were unchanged. The existing environment is `.venv`; no new framework is needed.

Suggested prompt for a research Codex session, **after explicit resumption**:

> Read root AGENTS.md, project_specifications.md, diary.md and this handoff.
> Start with a bounded RaDICaL measurement-reconstruction audit, not a new fusion
> estimator. Inspect the original exports/metadata and available reconstruction
> source; identify missing provenance rather than guessing it. Reproduce the
> saved zero-bin, paired-angle and planar-fit evidence. Propose and execute only
> small, controlled tests within the authorized scope. Keep original data and
> completed results immutable; use a fresh experiment identifier. Reuse existing
> planar adapters and tests. Do not silently alter signs, extrinsics, reference,
> admission or gap rules. Preserve legitimate stopped cases and failed fits.
> Report a cause only where evidence supports it, and separate diagnostic
> agreement from accuracy. Do not add ESKF, 3D states, gap filling, large downloads
> or full-bag extraction. Record configurations, source hashes/revision, exact
> frames, units, runtime, negative results and validation receipts.

### Acceptance criteria for that task

- The baseline evidence reproduces; changed outputs can be traced to a defined
  processing change on identical source windows.
- Synthetic checks cover known radial motion/sign, zero motion, transverse
  motion, rank loss and near-wrap behavior where the changed code applies.
- Genuine stops and driving are both evaluated. Missing estimates remain missing;
  segment starts are distinguishable from a stopped vehicle.
- Report support and failures alongside velocity/path summaries. Do not claim
  ATE, calibrated uncertainty or generalization without the necessary evidence.
- Follow project checks and update the research diary/specification when the
  research actually changes. Leave MSC controls and original exports intact.

## Evidence status of this handoff

This document summarizes local research records and the verified trajectory
figure replay; it adds no new reconstruction experiment or estimator. Source
claims are attributable to the inventory above. The supplied exports are not
declared corrupted, all zero bins are not declared artifacts, and neither
Bartlett nor Capon is declared the accurate method. The unresolved question is
which detections and reconstructed angles can be trusted as vehicle-motion
measurements, under which physical and operating conditions.
