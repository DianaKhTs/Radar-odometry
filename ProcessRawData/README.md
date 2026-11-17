# Raw ADC preparation

Run commands from the RadarOdometry project root. This folder stops before
Range FFT. It applies no DC/clutter subtraction, window, channel calibration,
TX phase compensation, or antenna reordering beyond separating the TDM cycle.
The same code handles static and in-car recordings using the 30 m profile.

## Environment

An isolated `.venv` has been created here. To recreate it:

```bash
python3 -m venv ProcessRawData/.venv
ProcessRawData/.venv/bin/python -m pip install -r ProcessRawData/requirements.txt
```

## Inspect frames without saving ADC arrays

```bash
ProcessRawData/.venv/bin/python -m ProcessRawData.inspect_adc \
  2020-06-07-12-03-27.bag \
  --config radarcfg.tar \
  --config-member radarcfg/outdoor_human_rcs_30m.cfg \
  --start-frame 100 --max-frames 300
```

For the in-car recording substitute `2020-07-24-16-13-46.bag`.
For an extracted `.cfg`, pass its path via `--config` and omit `--config-member`.

To save a small selection, append `--output ProcessRawData/outputs/static_300`.
The output directory must not already exist. Each NPZ contains `adc` as
complex64 and `timestamp_ns` as int64. `metadata.json` records the configuration,
physical channel IDs, axis names, TX offsets, and inspection statistics. Interrupted
exports can leave a partial directory; successful exports include metadata.json.
Decoded complex64 data require about 0.75 MiB per frame before compression.

## Data contract

The ROS 1 `/radar_data` connection must declare `mmWave/data_frame` containing
only `int16[] data`. A message has a 4-byte little-endian array length followed
by 196608 little-endian signed int16 values for this profile. Groups of eight
are `[Re RX0..3, Im RX0..3]`, as specified in the authors' exporter
`exporter/dataloader/radar/ros_bridge.py`.

Decoded axes are `(loop, TX, RX, ADC sample)` with shape `(64, 2, 4, 192)`.
TX axis 0 is physical TX1 (zero-based ID 0), TX axis 1 is physical TX3 (ID 2).
RX IDs are zero-based 0..3 in capture order; these IDs do not establish antenna
positions or calibration. Reshaping to `(64, 8, 192)` matches the exporter.
No physical angle convention is asserted at this stage.

Timestamps are integer nanoseconds from the bag recording clock: the radar
message has no sensor Header. The configuration's nominal frame period is not
used to replace measured timestamps. Mean per-channel power and int16 saturation
counts are diagnostics, not calibration or proof of channel consistency.

The reader selects radar connections via the ROS index and processes bounded
frames. The library reads whole chunks containing selected messages, which may
include image bytes, but images are not decoded or exported. Unsupported capture
modes and malformed frames fail explicitly. The truncated Ford Edge bag is not
supported as a normal indexed recording. No full-file checksum is performed.

## Verify

```bash
ProcessRawData/.venv/bin/python -m unittest ProcessRawData.test_raw_data -v
```

Tests label every axis synthetically, check malformed inputs and unsupported
configurations, and compare against the original exporter read from exporter.tar.
They do not validate the physical antenna geometry or Doppler sign.
