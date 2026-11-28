# RaDICaL Hann-restored point clouds

| Figure | Raster | Vector |
|---|---|---|
| Moving pilot, trajectories and horizontal speed | [PNG](moving_trajectory_and_speed.png) | [SVG](moving_trajectory_and_speed.svg) |
| Stopped/slow pilot, trajectories and horizontal speed | [PNG](stopped_trajectory_and_speed.png) | [SVG](stopped_trajectory_and_speed.svg) |
| Signed local horizontal velocity components | [PNG](signed_velocity_components.png) | [SVG](signed_velocity_components.svg) |

Both pilots come from the same July 24 RaDICaL recording. The moving pilot covers
frames 0–299, and the stopped/slow pilot covers frames 4500–4799. Each spans
about 9.87 s. Bartlett and Capon are angle restorations of the same underlying
radar data, and the plots compare the methods on identical radar timestamps.
Both use all eligible returns, including zero-Doppler bins.

| Pilot and metric | Export | Planar RANSAC [m] | Transferred MSC endpoint model [m] |
|---|---|---:|---:|
| Moving, horizontal path length | Bartlett | 48.020 | 47.873 |
| Moving, horizontal path length | Capon | 47.835 | 47.730 |
| Stopped/slow, horizontal endpoint displacement | Bartlett | 0.539 | 1.983 |
| Stopped/slow, horizontal endpoint displacement | Capon | 0.018 | 1.068 |

The moving path lengths differ by at most 0.15 m between models. The stopped
RANSAC trajectories finish closer to the start on both exports, even with an
admitted 16.3 m/s Bartlett spike at about 9.27 s. No independent metric pose
reference is available, so these are agreement and low-motion diagnostics.

## Reading the comparison

The maps use equal physical scales within each pilot, with each radar-origin path
starting at its local origin and nominal initial heading. Speed is the horizontal
velocity norm. The signed components are along the local integration axes.

RANSAC uses planar fitting with 48 trials and a 0.60 m/s residual threshold, and
integrates with nominal gyro yaw, zero lag, and zero gyro bias. It fills two
missing samples in each moving reconstruction, two in stopped Bartlett, and none
in stopped Capon. Each fill interpolates between valid observations at most
0.10 s apart and requires gyro coverage.

The transferred MSC endpoint model uses the batch recipe with rank-2 Cauchy
Doppler fitting, bounded recovery, temporal reseeding with spatial support, and a
0.3 s quadratic velocity smoother. It projects planar velocity through a nominal
SO(3) attitude. Gyro offset and initial leveling come from the first 5 s of the
stopped pilot and are reused retrospectively on the moving pilot, which starts
148.51 s before the calibration interval. The smoother interpolates one missing
knot in stopped Bartlett. The plots retain both replay configurations, including
their attitude differences. Metric extrinsics and sensor latency remain unverified.

## Reproduce from the saved runs

From `communication/`, using the existing project environment:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ../.venv/bin/python -B \
  figures/radical-hann-comparison/make_figures.py
```

The script reads the two `report.json` files and corresponding pilot arrays. It
checks the matched clocks and interpolation support and recomputes all eight
integrations and map metrics. [RANSAC run](../../../results/20261119-radical-hann-pilots-02/findings.md) · [Endpoint model run](../../../results/20261119-radical-endpoint-02/findings.md)

[Numerical summary](summary.json) · [Input hashes](evidence_manifest.json) · [Figure source](make_figures.py)
