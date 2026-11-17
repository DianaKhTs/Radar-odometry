# Range FFT

Run from the project root using the root `.venv`. Uses the NumPy dependency
already installed for ProcessRawData. No ROS, mmWave, or TI SDK installation is
needed for this stage.

```bash
.venv/bin/python -m RangeFFT.process_range_fft \
  ProcessRawData/outputs/static_300 \
  --output RangeFFT/outputs/static_300 \
  --max-frames 300
```

For in-car data, replace both `static_300` names with `in_car_300` after decoding
that recording. The output directory must be new. Input metadata.json and all
declared ADC frames must exist; frames are read and written one at a time.
`--max-frames` limits how many frames are processed (default 300).

Optional flags:

- `--window hann` or `--window hamming`: symmetric fast-time window.
- `--n-fft 256`: zero-pad 192 samples to 256. Never truncates samples.
- `--remove-sample-mean`: subtract the complex mean across ADC samples for each
  chirp/RX before windowing. Disabled by default; can suppress near-range signal.
  This is not slow-time clutter removal.

## Output and conventions

Each `frame_*.npz` contains complex64 `range_fft` and scalar int64 `timestamp_ns`.
Default shape is `(64 loops, 2 TX, 4 RX, 192 range bins)`. FFT is along the last
axis, uses the forward negative-exponent convention, is unshifted, and has no
amplitude normalization. Original TX/RX order and inter-channel phase are
preserved. No calibration, Doppler processing, TX motion compensation, detection,
or beamforming is performed.

`range_axis.npz` contains `range_m`, unsigned `beat_frequency_hz`, diagnostic
`signed_fft_frequency_hz`, actual window coefficients, and `mean_range_power`
(power averaged noncoherently across loops/TX/RX and selected frames). That
diagnostic power is not calibrated dB, SNR, or a replacement for the complex cube.
`metadata.json` records input metadata, parameters, timing, axes, and scales.
Successful runs write metadata last; an interrupted/failed run may leave partial
output without this completion record.

For complex 1x ADC with positive chirp slope, the dataset/OpenRadar mapping is:

```
f_unsigned[k] = k * fs / N_fft
range[k] = c * f_unsigned[k] / (2 * slope)
range_bin_spacing = c * fs / (2 * slope * N_fft)
nominal_unwindowed_resolution = c * fs / (2 * slope * N_adc)
```

All bins are retained, including bins above the signed FFT Nyquist frequency.
Do not halve this complex-1x spectrum as if it were real ADC data. Negative
synthetic frequencies wrap into high unsigned bins; signed frequencies are
stored for diagnosing the convention. Physical range interpretation still
depends on the receiver IF convention, passband and Doppler range bias.

The outdoor 30 m profile gives approximately 0.19516 m spacing with N_fft=192
and a sampled range period of 37.4711 m. The last bin is below that period.
The configuration's 30 m comment is an operating-range statement, not the FFT
period. No guarantee of usable signal to 37.47 m is implied. Zero padding
interpolates the bins; it does not improve physical resolution. Windows reduce
sidelobes but broaden peaks and change gain; metadata records coherent gain and
no gain correction is applied.

## SDK references

- [RaDICaL RadarFrame](https://github.com/moodoki/radical_sdk/blob/master/radicalsdk/radar/v1.py)
  calls `mmwave.dsp.range_processing` without specifying a window, then swaps
  axes for its own internal layout.
- [OpenRadar range_processing](https://github.com/PreSenseRadar/OpenRadar/blob/master/mmwave/dsp/range_processing.py)
  applies optional windowing then `np.fft.fft(..., axis=-1)` by default.

Our default follows that numerical FFT convention, while retaining explicit
TX/RX axes and casting output to complex64. Flattening TX/RX gives the exporter's
channel order; an SDK comparison must also account for its range-axis transpose.
The windowed variants differ from the SDK default. These are inspected source
conventions, not a claim that a particular historical OpenRadar dependency
version was installed by the dataset authors. The `.cfg` header's SDK 03.03
refers to TI firmware, not the Python RaDICaL SDK version.

## Tests

```bash
.venv/bin/python -m unittest RangeFFT.test_range_fft ProcessRawData.test_raw_data -v
```

Tests cover known range tones and channel phases, negative-frequency wrapping,
zero padding, direct DFT agreement for all windows, DC removal, invalid inputs,
and file/timestamp round trips. No external SDK runtime is needed.
