# Bartlett / MVDR-Capon azimuth and planar point export

Run from the project root with the existing NumPy environment:

```bash
.venv/bin/python -m RangeAngle.process_range_angle \
  RangeDoppler/outputs/static_300 \
  --output RangeAngle/outputs/static_300 \
  --max-frames 300
```

The output directory must be new. The same command handles in-car RD outputs.
Default angle search is -60 to +60 degrees in 0.5-degree steps. Change with
`--angle-min`, `--angle-max`, `--angle-step`; span must be divisible by step.
Grid spacing is not angular resolution or uncertainty. The eight-channel
aperture has a much broader beam than a 0.5-degree grid interval.

## Optional MVDR / Capon

Bartlett remains the default. Enable Capon (`mvdr` is an alias):

```bash
.venv/bin/python -m RangeAngle.process_range_angle \
  RangeDoppler/outputs/in_car_300 \
  --output RangeAngle/outputs/in_car_capon_300 \
  --method capon --capon-block-length 4 \
  --diagonal-loading 0.01 --max-condition 1e8 --max-frames 300
```

No additional packages are required. Existing outputs are not overwritten.
`mvdr.py` implements the Capon spatial power spectrum, used here as an angle
estimator, rather than exporting a beamformed time series.

For each frame it inverts the shifted Doppler FFT to recover the original
slow-time sequence at each range. Zero padding is trimmed to the capture loop
count. Applied Doppler windows and any slow-time mean removal remain in the
reconstructed samples. It does not invert the mean removal or divide by tiny
window coefficients. The full complex Doppler cube, not its power map, is needed.

For each CFAR cell it demodulates the same-range sequence by the cell's signed
Doppler frequency and averages non-overlapping blocks of four loops. Default
64 loops therefore produce 16 snapshots of eight virtual channels. Channel
corrections and the cell-specific TX timing compensation are applied to those
snapshots. Each block is normalized by its window sum; a variance-based effective
snapshot count is computed for unequal window weights. Zero-weight blocks are
discarded. Block length must divide loop count. This construction uses no
adjacent range bins, neighboring frames, spatial smoothing or forward/backward
averaging. Zero padding does not create extra training snapshots.

Covariance and spectrum are:

```
R = (1/K) sum_s x_s x_s^H          # no temporal mean subtraction
R_loaded = R + loading * trace(R)/M * I
P_capon(theta) = 1 / (a(theta)^H R_loaded^-1 a(theta))
```

Loading is relative to the mean diagonal (default 0.01), not an absolute ADC-unit
constant. Cholesky and linear solves avoid explicit matrix inversion. The code
requires at least M=8 actual and effective snapshots, positive training energy,
and loaded condition number <= `--max-condition`. Covariance rank, raw/loaded
condition numbers, snapshot counts and a failure reason are saved. A rank-deficient
raw covariance can be stabilized by loading and is reported as such; loading
does not prove that training snapshots are independent.

If training is insufficient or the covariance fails a conditioning/solve check,
that point explicitly falls back to Bartlett. `angle_method` identifies the
method actually used, with `capon_fallback_reason` and an aggregate fallback count
in metadata. For example, 16-loop blocks yield only four snapshots here, so
Capon falls back rather than treating one antenna vector as a valid covariance.

**Interpretation limits:** four-loop block averages have a broader Doppler
response than the full 64-loop detector. Other velocities and reflectors in the
same range bin can enter the covariance and affect the selected Capon peak.
The common array response is only approximate when those reflectors have
different TDM timing phases. Snapshots can also be correlated in real clutter.
Capon is an optional experimental comparison, not a guaranteed angle improvement
or a replacement for phase calibration. Multiple coherent sources may remain
unresolved. `--capon-block-length` trades snapshot count against Doppler selectivity.
The existing alias-order and nominal-geometry limitations still apply.

Additional NPZ fields:

- `bartlett_power`, `bartlett_azimuth_deg`: baseline, always calculated.
- `capon_power`: Capon spectra; NaN where not calculated or invalid.
- `angle_power`: spectra actually used (Capon or Bartlett fallback).
- `angle_method`, `capon_fallback_reason`: per-point strings (no pickle needed).
- `capon_raw_condition`, `capon_loaded_condition`, `capon_covariance_rank`.
- `capon_snapshot_count`, `capon_effective_snapshot_count`.

CSV appends actual method, fallback reason, Bartlett angle and loaded condition.
`coherence` remains the conventional spatial-fit diagnostic evaluated at the
chosen angle; it is not Capon power or uncertainty. Capon and Bartlett spectra
have different training/normalization conventions, so compare peak angles and
individually normalized shapes rather than raw amplitudes.

References: [MVDR definition and diagonal loading](https://www.mathworks.com/help/phased/ref/phased.mvdrbeamformer-system-object.html),
[OpenRadar angle estimators](https://github.com/PreSenseRadar/OpenRadar/blob/master/mmwave/dsp/angle_estimation.py).
The snapshot construction and fallback policy above are specific to this project.

## Array evidence and remaining assumptions

`iwr1443_nominal.json` is an explicit NOMINAL array configuration. The
[TI IWR1443BOOST guide, section 2.6 / Figure 10](https://www.ti.com/lit/ug/swru518d/swru518d.pdf)
identifies RX1..4, TX1..3, half-wavelength RX spacing, and mask 0b101 for
TX1/TX3. The RaDICaL exporter establishes TX1's four RX channels followed by
TX3's four RX channels in the virtual-channel representation.
The [RaDICaL SDK](https://github.com/moodoki/radical_sdk/blob/master/radicalsdk/radar/v1.py)
uses a uniform-array steering generator with eight channels for this profile.
These support an eight-element ULA baseline; they do not establish recording
calibration, board mounting orientation or a measured phase-centre survey.

The nominal model uses lateral positions `[0,.5,1,1.5,2,2.5,3,3.5]` in
design wavelengths at 77 GHz (physical TX1/TX3 separation 2 design wavelengths).
Physical positions are converted to metres once, then the RD carrier wavelength
is used in steering. Design frequency 77 GHz is an explicit modelling choice,
not a measured manufacturing dimension. Global position offset is irrelevant
to Bartlett power. Near-field curvature and elevation are not modelled.

JSON TX/RX IDs are zero based and must match the recorded order. A replacement
`--array-config path.json` may supply verified positions and complex channel
correction multipliers. `correction_real + j*correction_imag` multiplies capture
samples; to cancel a measured channel response h, supply 1/h. Default corrections
are unity and the three verification flags are false. Do not mark them verified
without independent evidence. No automatic channel calibration is performed.

The model frame declares x forward and y left, positive angle atan2(y,x).
Steering is `exp(spatial_phase_sign*j*2*pi*y_virtual*sin(theta)/wavelength)`;
default sign is -1, consistent with the OpenRadar steering convention.
Physical left/right sign and capture-channel spatial ordering still need a
controlled reflector or camera-based check. All coordinates remain provisional
radar-model coordinates; no vehicle transform is applied.

## Processing

1. Select the complex TX/RX vector at every saved CFAR peak.
2. Multiply channel correction coefficients.
3. Remove TDM motion phase: multiply each TX by `exp(-j*2*pi*fD*offset_TX)`.
   `fD` is signed FFT frequency, independent of the RD velocity-sign option.
   TX offsets come from capture metadata (0 and 31.38 microseconds here).
4. Bartlett scan: `P(theta)=|a(theta)^H*x|^2/Nchannels^2`; optionally use the
   loaded Capon estimate described above.
5. Take one strongest grid peak per RD cell, preserving the full spectrum for
   inspection. No multi-target angle peak splitting is implemented.
6. Export `x=r*cos(theta), y=r*sin(theta)`, assuming zero elevation. For elevated
   reflectors r is slant range, so these are planar approximations.

[OpenRadar angle processing](https://github.com/PreSenseRadar/OpenRadar/blob/master/mmwave/dsp/angle_estimation.py)
likewise compensates TX timing before angle estimation, but uses angle FFTs in
its detection chain. This implementation uses explicit-position Bartlett instead.

Aliasing matters: measured Doppler is known modulo 1/same_TX_interval. A wrong
alias order changes inter-TX phase and can corrupt angle. `--alias-order K` adds
K/same_TX_interval to every selected frequency for a diagnostic hypothesis and
updates reported velocities consistently. It is not an alias solver; different
targets may need different orders. Default K=0 is an unverified assumption.
The command-line pipeline always applies TX timing compensation. The internal
processing API retains its compensation switch for controlled tests and
diagnostic comparisons.

## Outputs

- `points.csv`: timestamp, cell indices, range, azimuth, radial velocity, x/y,
  total-power/noise ratio in dB, spatial coherence and search-boundary flag.
- `frame_*.npz`: the same point fields plus detection power/noise, complex
  corrected channel vectors and per-detection Bartlett spectra.
- `angle_axis.npz`: search angles and physical nominal virtual positions.
- `metadata.json`: configuration ancestry, geometry, verification flags,
  compensation settings and alias assumptions. Written only on success.

Coherence is `|a^H*x|^2/(N*sum|x|^2)`, near one for an ideal single plane wave.
It is a fit diagnostic, not angle covariance, SNR or a probability. A search-edge
peak is flagged but not rejected. No filtering by coherence/range is silently
applied. Empty-detection frames are retained. Targets sharing an RD cell,
multipath, gain/phase mismatch and poor angular aperture can produce biased or
ambiguous points even when CFAR succeeds. Saved CFAR noise and power remain
those of the original RD detector, before angle channel corrections.

## Verification

```bash
.venv/bin/python -m unittest RangeAngle.test_mvdr RangeAngle.test_range_angle \
  RangeDoppler.test_range_doppler RangeFFT.test_range_fft \
  ProcessRawData.test_raw_data -v
```

Synthetic checks generate slow-time/TX-offset plane waves independently of the
beamforming steering generator: signed angles, signed velocities, zero Doppler,
wrong compensation sign, alias-order failure, channel reversal, Cartesian axes,
empty arrays and CSV/NPZ timestamp preservation. They validate the implementation
under its model, not the actual sensor's channel calibration or absolute angle.
MVDR tests additionally cover analytic white covariance, scale invariance,
rank-deficient loading, two independent sources, windowed/zero-padded snapshot
reconstruction, signed TDM motion phase, inadequate training, and explicit
pipeline fallback including empty-detection frames.
