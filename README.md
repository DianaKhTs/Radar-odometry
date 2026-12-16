# Radar odometry scripts

Run commands from the project root. Dependencies are listed in
[requirements.txt](requirements.txt).

```bash
python run_pipeline.py
```

`run_pipeline.py` reads [pipeline.yaml](pipeline.yaml), validates the selected
inputs and runs ADC decoding, range FFT, Doppler FFT/CFAR, Capon estimation and
plots in order. Pass another YAML path as the positional argument if needed.

Input paths, frame selection and parameters are configured in the YAML file.
The output directory must be new. The default is `PipelineRuns/in_car_yaml`,
containing stage exports, plots, logs, a configuration copy and a run manifest.
Each stage's `metadata.json` is required by subsequent stages.

| Folder | Scripts |
| --- | --- |
| [ProcessRawData](ProcessRawData/README.md) | Validate and decode radar messages |
| [RangeFFT](RangeFFT/README.md) | Compute range FFT |
| [RangeDoppler](RangeDoppler/README.md) | Compute Doppler FFT and CFAR detections |
| [RangeAngle](RangeAngle/README.md) | Estimate Capon azimuth and export points |
| [plots](plots/README.md) | Render pipeline and audit outputs |
| [dataset_metadata](dataset_metadata/README.md) | Input metadata and configuration files |
| [path_integration](path_integration/README.md) | Reconstruct radar/IMU trajectories |

Use `python -m <module> --help` for individual script options.
