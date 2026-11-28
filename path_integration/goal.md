## Final Goal

Develop and evaluate a robust radar-inertial odometry system for automotive navigation that reconstructs the vehicle's trajectory using FMCW radar measurements and IMU data, without relying on GNSS, LiDAR, or cameras during inference.

Investigate and compare different state estimation approaches, ranging from direct numerical integration to Kalman filtering and factor graph optimization. Identify their accuracy, robustness, computational efficiency, and limitations under realistic driving conditions.

## Intermediate Goals

### 1. Dataset Preparation and Analysis

- Investigate available automotive radar-inertial datasets, prioritizing SNAIL-Radar, NTU4DRadLM, and MSC-RAD4R.
- Establish a unified data representation for radar measurements, IMU measurements, sensor calibration, and ground-truth trajectories.
- Verify timestamp synchronization, coordinate conventions, sensor extrinsics, and data quality.
- Select representative sequences covering different driving conditions, velocities, and environments.

### 2. Radar Ego-Velocity Estimation

- Establish reliable classical baselines using OLS, WLS, RANSAC, and robust M-estimation.
- Investigate measurement noise, systematic biases, outliers, and geometric observability.
- Estimate the uncertainty of radar-derived velocities.
- Explore physically motivated improvements to velocity estimation.

### 3. Baseline Trajectory Reconstruction

- Implement inertial dead reckoning using IMU measurements alone.
- Reconstruct trajectories by integrating radar-derived velocities and gyroscope measurements.
- Account for sensor extrinsics and lever-arm effects.
- Investigate the sources and accumulation of trajectory errors.

### 4. Radar-Inertial Sensor Fusion

Implement and compare several state estimation approaches:

- Loosely coupled Error-State Kalman Filter (ESKF).
- Tightly coupled radar-inertial filtering.
- Robust factor graph optimization with IMU preintegration and individual Doppler measurement factors.

Investigate different measurement models, uncertainty representations, and robust loss functions.

### 5. Automotive-Specific Extensions

Explore additional approaches that may improve trajectory estimation:

- Non-holonomic vehicle motion constraints.
- Zero-velocity updates.
- Online estimation of radar calibration parameters and IMU biases.
- Multi-radar fusion and radar-based angular velocity estimation.
- Data-driven measurement weighting, where scientifically justified.

Introduce these extensions incrementally and retain them only when experiments demonstrate meaningful improvements.

### 6. Experimental Evaluation

- Compare all relevant methods using consistent evaluation protocols.
- Evaluate absolute trajectory error (ATE), relative pose error (RPE), velocity error, orientation error, accumulated drift, and computational performance.
- Assess robustness across different datasets, driving conditions, and sensor configurations.
- Conduct ablation and sensitivity studies to identify the contribution of individual components.

### 7. Final Deliverables

Produce a clean, reproducible software framework for radar-inertial odometry, accompanied by documented experiments, trajectory visualizations, quantitative comparisons, and scientifically justified conclusions.

The project should establish which approaches work best, under which conditions, and why, rather than merely maximize performance on a particular dataset.