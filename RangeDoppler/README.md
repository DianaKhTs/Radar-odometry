# Doppler FFT and CFAR

`process_range_doppler.py` computes a slow-time FFT and detects range–Doppler
cells using 2-D CA-CFAR. Run from the project root:

```bash
python -m RangeDoppler.process_range_doppler PipelineRuns/manual/range_fft \
  --max-frames 300 --window none --output PipelineRuns/manual/range_doppler
```

Input: complete RangeFFT export. The output directory must be new.

Options:

- `--window none|hann|hamming`, `--n-fft`: window and padded FFT length.
- `--remove-clutter`: subtract the slow-time mean before windowing.
- `--training 8 4`, `--guard 2 1`: CFAR widths per side in range/Doppler.
- `--pfa 1e-4`, `--looks`: threshold settings; looks defaults to TX count × RX count.
- `--no-peak-grouping`: disable 3×3 local-maximum grouping.
- `--velocity-sign 1|-1`: select the reported velocity sign.

Output:

- `frame_*.npz`: complex `range_doppler` `[range, shifted Doppler, TX, RX]`,
  power/noise/threshold maps, detection mask and arrays, and timestamp.
- `axes.npz`: range, Doppler and velocity axes, plus mean power.
- `metadata.json`: capture ancestry, FFT and CFAR settings.

Velocity is `velocity_sign * wavelength * Doppler frequency / 2`.
CFAR skips range edges and wraps Doppler edges. `doppler.py` provides FFT/axis
functions; `cfar.py` provides noise estimation and thresholding.
Plot saved maps with [plots.plot_range_doppler](../plots/README.md).
