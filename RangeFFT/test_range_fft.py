import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from .range_fft import compute_range_fft, range_axes, window_coefficients
from .process_range_fft import process_directory


class TestRangeFFT(unittest.TestCase):
    def test_known_range_and_channel_phase(self):
        n, k = 192, 23
        phase = np.arange(16).reshape(2, 2, 4) * 0.2
        amplitudes = (1 + np.arange(16).reshape(2, 2, 4)) * np.exp(1j * phase)
        adc = amplitudes[..., None] * np.exp(2j * np.pi * k * np.arange(n) / n)
        cube = compute_range_fft(adc)
        np.testing.assert_array_equal(np.argmax(np.abs(cube), axis=-1), k)
        np.testing.assert_allclose(cube[..., k], n * amplitudes, rtol=1e-6)
        axis = range_axes(n, n, 12_499_000., 50e12)
        expected_range = 299792458. * (k * 12_499_000. / n) / (2 * 50e12)
        self.assertAlmostEqual(axis["range_m"][k], expected_range)

    def test_negative_frequency_not_folded(self):
        adc = np.exp(-2j * np.pi * 7 * np.arange(192) / 192)[None, None, None, :]
        cube = compute_range_fft(adc)
        self.assertEqual(cube.shape[-1], 192)
        self.assertEqual(np.argmax(np.abs(cube)), 185)
        self.assertLess(range_axes(192, 192, 12_499_000., 50e12)["signed_fft_frequency_hz"][185], 0)

    def test_zero_padding_preserves_range_not_resolution(self):
        adc = np.exp(2j * np.pi * 23 * np.arange(192) / 192)[None, None, None, :]
        padded = compute_range_fft(adc, n_fft=384)
        self.assertEqual(np.argmax(np.abs(padded)), 46)
        a = range_axes(192, 192, 12_499_000., 50e12)
        b = range_axes(192, 384, 12_499_000., 50e12)
        self.assertAlmostEqual(a["range_m"][23], b["range_m"][46])
        self.assertEqual(a["nominal_unwindowed_resolution_m"], b["nominal_unwindowed_resolution_m"])

    def test_windows_against_direct_dft(self):
        n = 16
        adc = np.random.default_rng(7).normal(size=(2, 2, 4, n)).astype(complex) + 2j
        matrix = np.exp(-2j * np.pi * np.outer(np.arange(n), np.arange(n)) / n)
        for window in ("none", "hann", "hamming"):
            weighted = adc * window_coefficients(n, window)
            expected = np.einsum("...n,kn->...k", weighted, matrix)
            np.testing.assert_allclose(compute_range_fft(adc, window=window), expected,
                                       rtol=1e-5, atol=2e-6)

    def test_dc_removal_and_invalid_inputs(self):
        adc = np.full((2, 2, 4, 192), 3 + 4j)
        self.assertAlmostEqual(abs(compute_range_fft(adc)[0, 0, 0, 0]), 960)
        np.testing.assert_array_equal(compute_range_fft(adc, remove_sample_mean=True), 0)
        for bad in (np.zeros((2, 2, 4, 192)), np.ones((2, 4, 192), complex), adc * np.nan):
            with self.assertRaises(ValueError):
                compute_range_fft(bad)
        with self.assertRaises(ValueError):
            compute_range_fft(adc, n_fft=128)

    def test_directory_and_timestamp_roundtrip(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "adc"
            source.mkdir()
            meta = {"axes": ["loop", "tx", "rx", "sample"], "shape": [2, 2, 4, 16],
                    "adc_samples": 16, "sample_rate_hz": 1e6, "slope_hz_per_s": 1e12,
                    "frames": 1, "timestamp_source": "ROS bag recording time"}
            (source / "metadata.json").write_text(json.dumps(meta))
            timestamp = np.int64(1591549407472772011)
            np.savez(source / "frame_000000.npz", adc=np.ones((2, 2, 4, 16), np.complex64),
                     timestamp_ns=timestamp)
            dest = root / "range"
            report = process_directory(source, dest)
            self.assertEqual(report["frames"], 1)
            with np.load(dest / "frame_000000.npz") as saved:
                self.assertEqual(saved["timestamp_ns"], timestamp)
                self.assertEqual(saved["range_fft"].dtype, np.complex64)
                np.testing.assert_array_equal(saved["range_fft"][..., 0], 16)
            with self.assertRaises(FileExistsError):
                process_directory(source, dest)


if __name__ == "__main__":
    unittest.main()
