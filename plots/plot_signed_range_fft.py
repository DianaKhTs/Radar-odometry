"""Compare signed beat-frequency spectra before and after sample-mean removal."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
from RangeFFT.range_fft import compute_range_fft


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='Raw ADC export directory')
    parser.add_argument('--frame', type=int, default=215)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix('.json').exists():
        raise FileExistsError('Choose a new output filename')
    meta = json.loads((args.input / 'metadata.json').read_text())
    with np.load(args.input / f'frame_{args.frame:06d}.npz') as data:
        adc = data['adc']
    fs = float(meta['sample_rate_hz'])
    n = adc.shape[-1]
    frequency = np.fft.fftshift(np.fft.fftfreq(n, d=1/fs))
    powers = []
    for remove in (False, True):
        cube = compute_range_fft(adc, window='hann', remove_sample_mean=remove)
        power = np.mean(np.abs(cube.astype(np.complex128))**2, axis=(1, 2))
        powers.append(np.fft.fftshift(power, axes=-1))
    profiles = [power.mean(axis=0) for power in powers]
    reference = float(profiles[0].max())

    def db(power):
        with np.errstate(divide='ignore'):
            return np.maximum(10*np.log10(power/reference), -70)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', str(args.output.parent / '.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(15, 9), layout='constrained')
    for ax in axes[0]:
        for profile, label, color in zip(profiles, ('Before mean removal', 'After mean removal'), ('#245aa5', '#d55e00')):
            ax.plot(frequency/1e6, db(profile), label=label, color=color, linewidth=1.7)
        ax.axvline(0, color='gray', linestyle='--', linewidth=.8)
        ax.set(xlabel='Signed beat frequency (MHz)', ylabel='Power (dB, shared reference)')
        ax.grid(alpha=.25)
        ax.legend(fontsize=9)
    axes[0, 0].set(title='Full signed spectrum; mean over loops and channels', ylim=(-70, 5))
    axes[0, 1].set(title='DC neighborhood; unshifted FFT edges meet here', xlim=(-1, 1), ylim=(-70, 5))
    for ax, power, label in zip(axes[1], powers, ('Before mean removal', 'After mean removal')):
        image = ax.pcolormesh(frequency/1e6, np.arange(adc.shape[0]), db(power),
                              shading='nearest', cmap='magma', vmin=-70, vmax=0)
        ax.axvline(0, color='cyan', linestyle='--', linewidth=.7)
        ax.set(xlabel='Signed beat frequency (MHz)', ylabel='Loop', title=label)
        fig.colorbar(image, ax=ax, label='Power (dB, same reference)')
    fig.suptitle(f'Signed Range FFT comparison: frame {args.frame}, Hann, {n} samples', fontsize=16)
    fig.supxlabel('All panels reference the maximum BEFORE-removal mean spectrum. Negative beat frequency is not a negative physical distance.', fontsize=10)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)

    print(args.output)


if __name__ == '__main__':
    main()
