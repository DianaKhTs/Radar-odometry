# Capon point export

`process_range_angle.py` estimates azimuth for detected range–Doppler cells
and exports planar points. Run from the project root:

```bash
python -m RangeAngle.process_range_angle PipelineRuns/manual/range_doppler \
  --array-config dataset_metadata/iwr1443_nominal.json \
  --max-frames 300 --output PipelineRuns/manual/points_capon
```

Input: complete shifted RangeDoppler export and array-model JSON.
The output directory must be new.

Options: `--angle-min`, `--angle-max`, `--angle-step`, `--alias-order`,
`--capon-block-length`, `--diagonal-loading` and `--max-condition`.
`--method capon` is the only supported method and the default.

The script reconstructs slow time, forms Doppler-demodulated block snapshots,
applies channel/TX corrections and computes a loaded Capon spectrum.
Unsupported detections are omitted from point arrays and CSV; their bins and
reasons are retained without substituting another estimator.

Output:

- `frame_*.npz`: valid point coordinates, range, azimuth, radial velocity,
  spectrum, channel samples and covariance diagnostics. Failed detections use
  `failed_range_bin`, `failed_doppler_bin` and `capon_failure_reason`.
- `points.csv`: valid point rows.
- `angle_axis.npz`: angle grid and virtual antenna positions.
- `metadata.json`: array model, processing settings, frame/point/failure counts.

Coordinates are x forward, y left and zero elevation. `coherence` measures
channel agreement at the estimated angle. `beamforming.py` supplies array and
coordinate helpers; `mvdr.py` implements snapshots/Capon; `subspace.py` contains
MUSIC and ESPRIT helpers. Plot frames using [plots](../plots/README.md).
