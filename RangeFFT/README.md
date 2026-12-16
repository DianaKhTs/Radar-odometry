# Range FFT

`process_range_fft.py` reads decoded ADC frames, optionally removes each
chirp/channel sample mean, applies a window and computes the fast-time FFT.
Run from the project root:

```bash
python -m RangeFFT.process_range_fft PipelineRuns/manual/adc \
  --max-frames 300 --window hann --remove-sample-mean \
  --output PipelineRuns/manual/range_fft
```

Input: complete ADC export containing `metadata.json` and `frame_*.npz`.
The output directory must be new. Pass a positive `--max-frames` limit.

Options: `--window none|hann|hamming` (CLI default: `hann`), `--n-fft` for
zero padding, and `--remove-sample-mean` for fast-time mean subtraction.

Output:

- `frame_*.npz`: complex64 `range_fft` `[loop, TX, RX, range_bin]` and timestamp.
- `range_axis.npz`: range and frequency axes, window coefficients and mean power.
- `metadata.json`: input settings, dimensions, processing options and scales.

The FFT is unshifted and unnormalized, retaining TX/RX ordering and all complex
frequency bins. `range_fft.py` provides the FFT, window and axis functions.
