# Radar odometry

Estimate velocity from Doppler detections and reconstruct a trajectory from a
recording of radar and IMU samples. Install with Python 3.12 and `uv sync --locked`.

```python
from radar_odometry import DopplerVelocityEstimator, ImuSample, RadarPointCloud, reconstruct_offline

times = [0, 100_000_000]
imu = [ImuSample(t, [0, 0, 0], [0, 0, 9.81]) for t in times]
scans = [RadarPointCloud(t, [[2, 0], [0, 3]], [-2, 0]) for t in times]

fit = DopplerVelocityEstimator().estimate(scans[0])
print(fit.velocity)  # [2, 0] m/s in radar axes

states = reconstruct_offline(imu, scans)
print(states[-1].position)  # [0.2, 0, 0] m in world axes
```

## Recording contract

- Supply ordered samples with integer nanosecond timestamps, angular velocity
  in rad/s and specific force in m/s². Add `Calibration.time_offset_ns` to radar
  timestamps to obtain IMU time. Supply at least two IMU samples.
- Use radar XY or XYZ in metres and radial speed in m/s, positive for receding
  targets. Planar fits assume zero vertical radar velocity. Spatial reselection
  assumes forward/lateral axes X/Y for planar scans and Z/X for MSC XYZ scans.
- Calibration rotates radar axes into IMU axes. Translation gives the radar
  origin in IMU metres. Defaults assume synchronized, co-located, aligned sensors.
- Reconstruction uses future samples. It skips rejected scans and scans outside
  IMU coverage, starts at the first accepted scan and stops before the first
  accepted-scan gap exceeding `maximum_bracket_s` (default 0.8 s). An unsupported
  recording returns an empty list. Each state includes the radar fit in
  `state.estimate`, world position and velocity, and an IMU-to-world XYZW quaternion.

Initial attitude defaults to identity. Supply `initialization=` for a known
attitude and gyro bias. Use `stationary_initialization(samples)` on a certified
stop or `moving_initialization(samples, endpoint_velocity, calibration)` with
synchronized radar velocities at both IMU endpoints and negligible accelerometer
bias. Check that the returned `orientation_xyzw` is available. Acceleration is
used for initialization only. Optional `bias_activation_ns` delays gyro correction
until a known stop while preserving attitude continuity.

## Files

```sh
uv run radar-odometry imu.npz points_capon/frame_*.npz --config configs/example.json -o trajectory.npz
```

Pass RangeAngle NPZ files in timestamp order. IMU NPZ fields are `timestamp_ns`,
`angular_velocity` and `specific_force`. Replace the identity calibration in
[the example](configs/example.json) with measured values. Optional JSON
`initialization` takes `timestamp_ns` and `orientation_xyzw` and uses the bias
from `calibration`. For binary PCD use `load_pcd(path, timestamp_ns)` in Python.

The output NPZ contains `timestamp_ns`, `position_m`, `orientation_xyzw`,
`velocity_m_s`, `status`, `fit_reason` and `fit_support`.

## Periodic Doppler

For a single wrapped scan use `DopplerVelocityEstimator(doppler_period=period)`
and pass a resolving radar velocity in `estimate(scan, prior=velocity)`.
For planar sequences use `DopplerContinuity().estimate(scan, radar_to_world_rotation)`
with `load_range_angle(path, min_range=1.0, reject_edges=True)`. Predicted fits
have zero measured support. Offline reconstruction expects unwrapped observations.

## Verification

```sh
uv run pytest --strict-markers -m "not regression"
OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 RADAR_TEST_ROOT=../../DSP_project uv run pytest --strict-markers
```

See [goals.md](goals.md) for recording scores and evaluation limits. Calibration
values and their source paths are recorded in tests/upstream_manifest.json.
