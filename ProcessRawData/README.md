# ADC decoding

`inspect_adc.py` reads radar messages from a ROS 1 bag, validates their payloads
and decodes complex ADC arrays. Run from the project root:

```bash
python -m ProcessRawData.inspect_adc 2020-07-24-16-13-46.bag \
  --config dataset_metadata/outdoor_human_rcs_30m.cfg \
  --start-frame 0 --max-frames 300 --output PipelineRuns/manual/adc
```

Input: bag containing `/radar_data` messages with an `int16[] data` payload,
plus the radar `.cfg`. `--start-frame` selects the first message and
`--max-frames` limits the selection.

Output: a new directory containing `frame_*.npz` with complex64 `adc`
`[loop, TX, RX, sample]` and scalar int64 `timestamp_ns`, plus `metadata.json`
with acquisition settings and frame count. Frame IDs preserve bag ordering;
timestamps use bag recording time in nanoseconds. Omit `--output` to decode
without saving.

Supporting modules: `radar_config.py` parses capture settings, `adc_decoder.py`
validates payloads and reshapes samples, and `bag_reader.py` streams ADC frames.
