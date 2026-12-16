# Plotting scripts

Run from the project root with `python -m plots.<script>`.

| Script | Input | Output |
| --- | --- | --- |
| `plot_pipeline_stage` | Stage name and export directory | One stage figure |
| `plot_pipeline_run` | Complete pipeline run directory | Stage figures, Doppler maps and all-frame point clouds |
| `plot_range_doppler` | RangeDoppler export | Frame or mean power map |
| `plot_signed_range_fft` | ADC export | Signed range-spectrum comparison |
| `plot_beamformer_velocity` | `frame_results.csv` | Camera-speed error comparison |
| `plot_ego_velocity_full` | Ego-velocity export with CSV and metadata | Velocity and error figures, per-frame error CSV |

```bash
python -m plots.plot_pipeline_stage points_capon \
  PipelineRuns/in_car_yaml/points_capon --frame 215 --output /tmp/points_capon.png

python -m plots.plot_pipeline_run PipelineRuns/in_car_yaml \
  --frame 215 --output PipelineRuns/in_car_yaml/plots_extra
```

`plot_pipeline_stage` accepts `adc`, `range_fft`, `range_doppler` and
`points_capon`. Use a saved frame ID present in the input. Supply a new output
path; use `--help` for each script's options.
