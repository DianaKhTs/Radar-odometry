# MSC-RAD4R speaker notes

24 slides. Approximately 20–25 minutes plus discussion.
Snapshot: 17 November 2026.

## 1. MSC-RAD4R overview

This deck is a dataset and evidence review, refreshed after the MSC research round closed. It supersedes the earlier SNAIL-focused progress narrative for current scope. Photographs and maps are official dataset illustrations, while scientific plots use the acquired files or saved results. No synthetic scene imagery appears.

## 2. A dataset designed around automotive odometry

MSC-RAD4R was introduced by Choi and colleagues in RA-L 2023. The title is ROS-Based Automotive Dataset With 4D Radar. The official pages supply collection statistics. We have not downloaded the full multimodal collection.

## 3. The acquisition rig makes sensor origins matter

Preserve the author graphic as a source illustration. Our adapter composes transforms from the calibration reports, rather than using the drawing's approximate dimensions. Unverified RTK antenna offset remains a separate reference issue.

## 4. Published sensors and their role in our study

Nominal rates do not establish timestamp regularity or synchronization. RTK's advertised accuracy is a hardware specification, not a per-sample guarantee. Do not use wheel speed without a separate declared additional-sensor comparison.

## 5. Multimodal context: an official example

The figure shows stereo, lidar, radar and navigation streams in a viewer. It provides context for the broader collection, not evidence about our two sensor-only acquisitions.

## 6. Two acquired routes in Daejeon

These are route-family overview maps. Blue/red endpoints are author annotations. A closed-loop route description does not prove the acquired export begins and ends at exactly the same vehicle pose.

## 7. Local acquisition: sensor exports rather than whole bags

Separate export acquisition avoids the approximately 10.28 and 39.23 GB monolithic Urban and Loop bags. Calibration-source audit files are a separate small acquisition. No further dataset downloads are scheduled.

## 8. The RTK traces show what the exports actually cover

Each trace uses its own local origin. Color indicates elapsed time. Urban endpoints are about 3.74 m apart horizontally, whereas Loop endpoints are about 105.8 m apart. These are endpoint separations, not proven RTK closure errors. Altitude datum and antenna lever remain uncertain.

## 9. Driving phases and moving starts

Urban has no five-second window passing the original strict low-speed screen. Its RTK trace moves about 21 m in the first five seconds. Loop also starts moving and later includes low-speed periods. The speed curves are radar fits, not independent ground-truth speed.

## 10. Urban A0 is a harder Doppler scene than our SNAIL controls

The proxy counts reflections, not unique objects. Moving traffic, multipath, noise, bearing error, calibration and a biased ego-motion fit can all increase residuals. Tangentially moving objects can remain Doppler-indistinguishable from static targets. Cross-sequence comparison is descriptive, not a controlled causal traffic experiment.

## 11. A real radar scan in its native coordinates

This is measured radar data, not generated imagery. The 3D perspective uses z as the long display axis, x as lateral and minus y vertically. Colors encode radial velocity, not object class or absolute velocity. The full-range scan remains available in the raw source.

## 12. Doppler constrains radar translation through static returns

The sign convention and coordinate composition are the project's inference model. A consensus fit can be numerically converged yet select the wrong ego-motion when a coherent moving group dominates. The residual charts should be interpreted with this limitation.

## 13. Spatially structured residuals challenge robust fitting

The spatial structure matters because returns are not independent isolated outliers. This plot does not prove which detections are moving cars. Color saturation and histogram range are explicit so the viewer does not infer a hard rejection limit. The frozen estimator uses all valid detections.

## 14. Raw fields and coordinate conventions need release-specific QA

External parsers have reported field swaps, but our acquired exports use the named Doppler and do not adopt an unverified swap. Projected angle QA can have large errors close to the singularity even when native XYZ is well-defined. Flags do not establish independent instantaneous returns or validated semantic classes.

## 15. Return count does not guarantee strong 3D information

Condition numbers describe the weighted fit geometry, not a physically calibrated covariance. Separate Urban diagnostics find the weak direction close to native y, with sector-deletion sensitivity. A sensor's nominal vertical field of view does not ensure useful vertical detections in each scan.

## 16. Average rate hides radically different timestamp structure

Loop median IMU timestamp increment is about 19.8 microseconds, while the maximum gap is 24.46 ms and the average rate is 200.02 Hz. Urban's maximum is 7.58 ms. This is timestamp structure, not evidence of a physical 50 kHz IMU. It prevents assuming uniform 5 ms sampling and does not certify sensor synchronization.

## 17. Measured stream coverage and maximum gaps

Average frequency equals count minus one over span. These values summarize the exports; they do not identify clock offset, acquisition latency, physical simultaneity or internal vendor filtering.

## 18. Calibration composition and its physical limits

Numerical matrix validity does not prove physical calibration accuracy or unchanged mounting. Urban radar and IMU calibration reports come from a different date than the driving sequence. Bounded timing/spatial diagnostics were block-dependent and hit bounds. A lower reprojection reflector refit worsened navigation, so supplied calibration stays unchanged.

## 19. Reference products support position evaluation, with qualifications

Do not create reference attitude from the same IMU being evaluated. Initial yaw from a stationary position interval is unobservable. Full SE3 alignment can absorb a fixed initial tilt, whereas gravity-preserving yaw alignment exposes different errors.

## 20. Loop A0 fails full frozen scan admission

The full trajectory attempt fails before integration. Three post-test extended fits converge with tiny velocity changes, suggesting strict fixed-point termination sensitivity in those examples. The frozen limit remains unchanged, and no full-recording successful trajectory is claimed.

## 21. Conditional prefix transfer preserves the negative result

The longer startup improves this prefix's horizontal RMS but worsens height RMS and 3D endpoint error. The originally planned common 40-second start occurred in a stop, making its initial-yaw gauge unobservable. The plotted moving-start comparison is disclosed secondary/post-test analysis, not reselection or a full-Loop success.

## 22. What the automotive dataset changed in our conclusions

The earlier presentation and short brief described the SNAIL development stage. Their compensated-tilt claims must not be carried into the current MSC narrative as a universal best method. No new ESKF sweeps, calibration correction or acquisition is proposed as completed here.

## 23. Backup: interpreting the reported metrics

Loop common-20-second horizontal RMS is 20.239/17.083 m for five/twenty-second startup. Local horizontal one-second increments are 1.525/1.519 m. Improved global or initial-gauge fit should not be interpreted as improved local dynamics.

## 24. Sources and reproducibility

Original image files are unmodified and source links are retained in the companion README. This deck should not imply new redistribution permissions for external publication. Local scientific plots were generated from raw files or retained result arrays, without changing research implementations or datasets.
