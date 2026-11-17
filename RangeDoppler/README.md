# Range–Doppler and CFAR

## Plot saved maps

Install plotting support in the project root environment if needed:
`.venv/bin/python -m pip install -r RangeDoppler/requirements-plot.txt`.

```bash
.venv/bin/python -m RangeDoppler.plot_range_doppler \
  RangeDoppler/outputs/static_300 \
  --frame 0 --detections \
  --output RangeDoppler/outputs/static_300/frame_000000_map.png
```

For the mean power map use `--mean` instead of `--frame 0 --detections`.
Optional `--range-limits 0 30`, `--velocity-limits -5 5`, and
`--dynamic-range-db 50` control the displayed region and colour scale.
The frame argument is the saved frame ID, not its position in a directory.
Power uses `10log10(power / maximum in plotted region)`; it is not SNR or dBm.
The mean is averaged in linear power before conversion to dB. CFAR overlays
are available only for individual frames and do not recompute detections.
The plotting script uses a headless backend and saves PNG/PDF/SVG without
opening a GUI. Existing figures are never overwritten.

Processing uses the existing root `.venv` and NumPy; plotting additionally uses
Matplotlib as described above. Run from the
project root. Input is a complete saved RangeFFT directory.

```bash
.venv/bin/python -m RangeDoppler.process_range_doppler \
  RangeFFT/outputs/static_300 \
  --output RangeDoppler/outputs/static_300 \
  --max-frames 300
```

Use an unused output directory. For in-car data substitute its RangeFFT output.
Defaults retain zero Doppler, use a rectangular slow-time window, and apply
CA-CFAR. Optional `--window hann`/`hamming` reduces Doppler sidelobes but broadens
peaks. `--n-fft 128` interpolates 64 slow-time samples without improving true
resolution. `--remove-clutter` subtracts the slow-time mean separately per
TX/RX/range; leave it OFF for static-scene validation.

## FFT, timing and velocity

Input axes: `[loop,TX,RX,range]`. FFT axis is loop, independently per TX/RX,
with no re-interleaving. Output: `[range,shifted Doppler,TX,RX]`, normally
`(192,64,2,4)`. Complex64 phases and integer nanosecond timestamps are retained.
No FFT normalization or window gain correction is applied.

Same-TX slow-time interval comes from config metadata (62.76 microseconds for
this profile), not the approximately 33 ms frame period. Zero Doppler is index
`N_doppler//2`. `fD=fftshift(fftfreq(N_doppler, same_TX_interval))`.
Velocity is `velocity_sign * wavelength*fD/2`. Default sign is +1: positive
FFT phase rotation gives positive reported velocity. The physical approaching/
receding interpretation still needs a tracked-range test; `--velocity-sign -1`
changes that convention explicitly. Static zero Doppler alone cannot prove it.

Wavelength uses the sampled-ramp midpoint frequency:
`fc=start_frequency+slope*(adc_start+adc_samples/(2*sample_rate))`.
OpenRadar uses `start_frequency+sampled_bandwidth/2`, omitting ADC-start delay;
the small velocity-scale difference is intentional and recorded in metadata.
No per-frame velocity unwrapping, Doppler-alias resolution or TX motion-phase
compensation is applied. All detections have potentially aliased velocities.
Complex channel data are retained so compensation/angle estimation can follow.

## 2-D CA-CFAR

Detection power is `sum_TX,RX |complex Doppler FFT|^2`, in linear ADC-derived
units. It is not a sum of log magnitudes and is not calibrated received power.

- `--training 8 4`: training thickness per side in range/Doppler.
- `--guard 2 1`: guard radius per side; exclude the whole guard rectangle,
  including CUT. Default outer rectangle is 21x11, guard rectangle 5x3,
  leaving 216 training cells.
- Range edges: skip the full outer-radius margin, with NaN noise/threshold.
  Near-range and far-range edge targets will therefore not be detected.
- Doppler edges: circular wrap. Reject stencils wider than the map to avoid
  counting duplicated training cells.
- `--pfa 1e-4`: nominal per-cell false-alarm probability before grouping.
- `--looks 8` is the default for 2TX x 4RX. Threshold uses the ratio of a
  Gamma(L) CUT to its training mean: F(2L,2NL). For L=1 it reduces to the
  standard exponential CA factor `N*(Pfa^(-1/N)-1)`.
- Real channel correlation, unequal channel noise, FFT windowing, zero padding,
  clutter and targets in the training ring violate that independent-noise model.
  Thus Pfa is nominal, not a measured guarantee. `--looks 1` offers a more
  conservative exponential reference threshold. Tune against measured noise and
  inspect detections before interpreting them as objects.
- Default grouping retains 3x3 local maxima; ties remain. Disable with
  `--no-peak-grouping`. There is no arbitrary maximum number of detections.

## Saved data

Each `frame_*.npz` contains:

- `range_doppler`: complex cube for subsequent angle processing.
- `power`, `noise`, `threshold`, `valid_cfar`, `detection_mask`: 2-D maps.
- `timestamp_ns`: original scalar int64 bag time.
- `range_bin`, `doppler_bin`: arrays of detected cell indices.
- `detection_range_m`, `detection_doppler_hz`, `detection_velocity_m_s`.
- `detection_power`, `detection_noise`, `detection_power_to_noise_db`.

The last quantity is `10log10(total power / estimated noise)`, not a
noise-subtracted target SNR. Zero estimated noise produces +infinity for a
positive CUT (possible for ideal noiseless synthetic data). Units are consistent
between CUT and training cells.
`axes.npz` contains range/Doppler/velocity axes and mean Range–Doppler power.
`metadata.json` is written last and records config ancestry and processing.
Failed/interrupted runs may leave a partial output directory without metadata.
Full complex cubes occupy about 0.75 MiB per default frame before compression,
plus detection maps. Frames are processed individually in bounded memory.

## References and comparison boundaries

- [OpenRadar Doppler processing](https://github.com/PreSenseRadar/OpenRadar/blob/master/mmwave/dsp/doppler_processing.py):
  TX separation and slow-time FFT. Its detection output sums log magnitudes;
  ours sums linear power. We explicitly fftshift and preserve TX/RX axes.
- [OpenRadar CFAR](https://github.com/PreSenseRadar/OpenRadar/blob/master/mmwave/dsp/cfar.py):
  its 1-D CA routines use additive thresholds. Our rectangular 2-D detector and
  probability-based multiplicative threshold are a separate baseline, not a
  claim of SDK-equivalent CFAR results.
- [MathWorks CFAR documentation](https://www.mathworks.com/help/phased/ug/constant-false-alarm-rate-cfar-detection.html):
  CA noise estimation and limits of automatic false-alarm thresholds.

No external SDK runtime was installed. Source comparisons establish conventions,
not numerical equality of the final detection maps.

## Tests

```bash
.venv/bin/python -m unittest RangeDoppler.test_range_doppler \
  RangeFFT.test_range_fft ProcessRawData.test_raw_data -v
```

Tests cover independent TX tones and phases, positive/negative Doppler, zero
Doppler, alias wrapping, padding/velocity scale, clutter removal, brute-force
training-ring sums, circular and skipped edges, single-look threshold identity,
Monte Carlo multi-look Pfa and file/timestamp round trips.
