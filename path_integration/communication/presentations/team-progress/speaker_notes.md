# Presenter notes

Approximately 20 minutes for slides 1–22, plus technical backup.

## 1. Title

Suggested timing: 20 minutes for the main slides, followed by discussion and technical backup. This deck includes the latest acceleration-compensated tilt study. All trajectory results remain development evidence.

## 2. Progress and current conclusion

Software validation, frozen velocity transfer and post-test trajectory diagnostics are different evidence levels. Negative results guide the next experiment rather than being discarded.

## 3. Research objective and scope

Lidar-derived references enter evaluation only. The radar-only comparison additionally uses scan geometry for yaw. That information difference must be disclosed.

## 4. Data and protocol status

Durations describe the common trajectory evaluation intervals, not nominal recording metadata. January became development data after protocol revision. Asterisks identify Dec 13 in subsequent charts. Its velocity transfer is frozen but its trajectory results use the post-test start revision.

## 5. Static-scene Doppler measurement model

The schematic is planar for readability, while the implementation solves a three-dimensional system. The Doppler sign is supported by comparison with the actual reference. Robust fits cannot eliminate all common calibration errors.

## 6. Robust velocity estimation

The displayed objective describes the M-estimator cases. RANSAC instead optimizes consensus. A redescending loss can converge to a poor local minimum even when the stopping condition is satisfied.

## 7. Robust Doppler fitting transfers across recordings

Pilot RANSAC across ten seeds is 0.083809 plus or minus 0.000298 m/s sample standard deviation, not a confidence interval. The tiny Cauchy/Welsch pilot difference does not establish universal superiority. The January Welsch outlier reaches about 5.63 m/s despite convergence.

## 8. Radar--gyro trajectory baseline

There is no accelerometer translational integration during driving in this baseline. Therefore gravity subtraction is not its direct driving drift mechanism. Relative tilt changes still rotate forward velocity into world height.

## 9. Evaluation separates global fit from accumulated drift

Controlled comparisons share inputs, initialization and evaluation intervals within each recording. The gyro-calibration study separately uses the common lidar origin. Do not merge its metrics with the IMU-origin tables without conversion.

## 10. Loose ESKF: implemented and numerically tested

The covariance is conditional on fixed robust weights and bearings, with empirical floors/inflation fitted on the pilot first half. Common errors and temporal correlations remain approximate. Held radar velocities are never repeatedly fused as fresh observations.

## 11. Fusion trades local accuracy for a better global fit

ATE baseline/default/x10: pilot 0.947/2.747/0.838 m, January 1.634/4.127/0.504 m, Dec 13 0.684/1.999/0.395 m. Higher-noise settings remain diagnostic comparators, not an identified physical stochastic model.

## 12. Long radar outages reveal a useful inertial benefit

All four shown long-outage cases favor x10 ESKF. Gains are motion-dependent and not universal at short durations. Next-five-second recovery can favor the baseline. Reacquiring radar does not automatically repair accumulated position error. A simple inertial-coasting comparator remains missing.

## 13. Stop updates produce mixed gains

No flags coincide with reference speed above 0.2 m/s in these runs, but low-speed motion remains ambiguous. Spaced finite-covariance pseudo-observations do not prove exact-zero labels or full filter consistency.

## 14. The frozen test exposed an initialization failure

This reveals a portability failure of the fixed-start assumption, not unusable sensor data. Although the revision uses no reference input, development after this failure consumes the recording as trajectory test data.

## 15. Vertical drift has sequence-dependent contributors

Reference velocity almost removes pilot height drift but increases its magnitude on the other recordings. Thus radar and relative-attitude errors partly cancel there. These conditional controls do not uniquely identify physical faults and cannot serve as viable estimators.

## 16. Relative tilt projects forward motion into height

The sensitivity example assumes constant pitch error and does not predict a particular measured trajectory. Initial-pose alignment removes fixed initial tilt, while relative tilt changes remain. Noncausal future-stop bias interpolation helps January but worsens pilot, so it stays diagnostic.

## 17. New candidate: acceleration-compensated tilt aiding

No direct yaw observation or position reset. Guards include radar gaps above 0.2 s, IMU gaps above 30 ms, gravity magnitude outside g plus or minus 0.4 m/s squared and conditional transverse angular standard deviation above 1.5 degrees. The force floor is 0.1 m/s squared. Correlation and bias approximations remain.

## 18. Compensation improves development ATE and height drift

Raw data, initialization, extrinsics and radar velocities are unchanged. Parameters were fixed before inspecting these outcomes. Applied compensated updates: 54/87/50. The matched uncompensated control omits endpoint acceleration subtraction and worsens pilot and January drift.

## 19. January trajectory: height improves, horizontal shape changes little

The left panel shows the trajectory relative to its initial reference position. The right panel exposes height error after initial-pose alignment rather than a global ATE fit. This candidate changes little horizontally, consistent with the lack of a direct yaw observation.

## 20. Limits of the tilt result

Masked-radar tests must regenerate tilt decisions from the remaining observations. Keeping tilt observations derived from removed radar data would leak information into the stress test. No universal drift fix or improved local accuracy is claimed.

## 21. Validation and remaining evidence gaps

TLS reference consistency indicators do not provide an absolute uncertainty guarantee. Three short repeated routes cannot establish broad automotive or adverse-weather robustness. Historical ML claims remain outside the validated scope.

## 22. Next experiments and team decisions

This work order does not imply authorization for large acquisitions. Longer SNAIL routes may have reference coverage only at endpoints. NTU changes the radar/IMU platform and requires an independent protocol.

## 23. Backup: covariance and observability

Coverage values are descriptive, not confidence intervals under independent-frame sampling. Bearing standard-deviation export provenance, process noise and shared process/measurement correlations remain unresolved.

## 24. Backup: protocol and reference distinctions

These distinctions explain differences between older result directories and current comparisons. The historical HTML concerns different sensors/platforms and unavailable notebooks. Its scale/ML claims are not validated automotive results.

## 25. References and evidence provenance

References and evidence provenance.
