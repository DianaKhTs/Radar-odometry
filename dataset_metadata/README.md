# Script input files

| File | Used for |
| --- | --- |
| `outdoor_human_rcs_30m.cfg` | Capture configuration for `ProcessRawData.inspect_adc` and `pipeline.yaml` |
| `iwr1443_nominal.json` | Array geometry and channel corrections for `RangeAngle.process_range_angle` |
| `camera_sdk_provisional.json` | Camera calibration for `Audits.camera_reference` |
| `radarcfg.tar` | Original configuration archive readable through `radar_config.load_config(path, member)` |
| `exporter.tar` | Original exporter source reference |
| `meta_info.txt` | Original recording list |
| `md5sums` | Original checksum list |

The pipeline references these files relative to the project root. Per-run
`metadata.json` files stay with their stage exports.
