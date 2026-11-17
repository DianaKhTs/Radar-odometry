import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from ProcessRawData.radar_config import load_config
from .doppler import compute_doppler, doppler_axes
from .cfar import ca_cfar_2d, threshold_factor
from .process_range_doppler import process_directory

ROOT = Path(__file__).resolve().parents[1]


class TestRangeDoppler(unittest.TestCase):
    def test_tx_phase_sign_alias_and_zero(self):
        # Different Doppler tones per TX must remain distinct. Known TX phase
        # offsets must survive for later motion compensation/beamforming.
        n = np.arange(64)
        data = np.zeros((64, 2, 4, 192), dtype=np.complex64)
        data[:, 0, :, 20] = np.exp(2j * np.pi * 5 * n[:, None] / 64)
        data[:, 1, :, 20] = 2 * np.exp(-2j * np.pi * 7 * n[:, None] / 64 + .7j)
        cube, power = compute_doppler(data)
        self.assertEqual(cube.shape, (192, 64, 2, 4))
        self.assertEqual(np.argmax(np.abs(cube[20, :, 0, 0])), 37)
        self.assertEqual(np.argmax(np.abs(cube[20, :, 1, 0])), 25)
        np.testing.assert_allclose(cube[20, 25, 1, 0], 128 * np.exp(.7j), rtol=1e-6)
        np.testing.assert_allclose(power[20, 25], 4 * 128**2, rtol=1e-6)
        alias = np.exp(2j * np.pi * 35 * n / 64)[:, None, None, None]
        aliased, _ = compute_doppler(alias)
        self.assertEqual(np.argmax(np.abs(aliased)), 3)  # +35 wraps to -29.
        zero, _ = compute_doppler(np.ones((64, 2, 4, 32), complex))
        self.assertEqual(np.argmax(np.abs(zero[0, :, 0, 0])), 32)
        removed, _ = compute_doppler(np.ones((64, 2, 4, 32), complex), remove_clutter=True)
        np.testing.assert_array_equal(removed, 0)

    def test_velocity_and_padding(self):
        cfg = load_config(ROOT / "radarcfg.tar", "radarcfg/outdoor_human_rcs_30m.cfg").metadata()
        a, b = doppler_axes(cfg, 64), doppler_axes(cfg, 128)
        self.assertAlmostEqual(a["same_tx_interval_s"], 62.76e-6)
        self.assertAlmostEqual(a["velocity_bin_spacing_m_s"] / b["velocity_bin_spacing_m_s"], 2)
        self.assertEqual(a["max_unambiguous_speed_m_s"], b["max_unambiguous_speed_m_s"])
        self.assertEqual(a["fft_velocity_m_s"][32], 0)
        self.assertAlmostEqual(a["fft_velocity_m_s"][37], 5 * a["velocity_bin_spacing_m_s"])

    def test_cfar_brute_force_and_edges(self):
        power = np.random.default_rng(2).exponential(size=(40, 32))
        power[20, 0] = 1000
        mask, noise, threshold, valid, alpha = ca_cfar_2d(power, training=(3, 2), guard=(1, 1), looks=1)
        cells = [power[20 + dr, dd % 32] for dr in range(-4, 5) for dd in range(-3, 4)
                 if not (abs(dr) <= 1 and abs(dd) <= 1)]
        self.assertAlmostEqual(noise[20, 0], np.mean(cells))
        self.assertAlmostEqual(threshold[20, 0], alpha * np.mean(cells))
        self.assertTrue(mask[20, 0])
        self.assertFalse(valid[:4].any())
        self.assertFalse(valid[-4:].any())
        self.assertTrue(np.isnan(noise[:4]).all())
        for pfa in (1e-2, 1e-4):
            expected = len(cells) * np.expm1(-np.log(pfa) / len(cells))
            self.assertAlmostEqual(threshold_factor(len(cells), 1, pfa), expected, places=9)

    def test_nominal_multichannel_false_alarm_rate(self):
        # Independent sum-of-eight exponential powers, with no peak grouping.
        power = np.random.default_rng(23).gamma(8, 1, size=(1024, 128))
        mask, _, _, valid, _ = ca_cfar_2d(power, pfa=.01, looks=8, group_peaks=False)
        empirical = mask.sum() / valid.sum()
        self.assertLess(abs(empirical - .01), .002)

    def test_invalid_inputs(self):
        for bad in (np.ones((64, 2, 4, 32)), np.full((64, 2, 4, 32), complex(np.nan))):
            with self.assertRaises(ValueError):
                compute_doppler(bad)
        with self.assertRaises(ValueError):
            ca_cfar_2d(np.ones((10, 8)))
        with self.assertRaises(ValueError):
            ca_cfar_2d(-np.ones((64, 64)))
        with self.assertRaises(ValueError):
            threshold_factor(100, 8, 0)

    def test_file_contract(self):
        cfg = load_config(ROOT / "radarcfg.tar", "radarcfg/outdoor_human_rcs_30m.cfg").metadata()
        with tempfile.TemporaryDirectory() as tmp:
            source, dest = Path(tmp) / "input", Path(tmp) / "output"
            source.mkdir()
            metadata = {"axes": ["loop", "tx", "rx", "range_bin"],
                        "fftshift": False, "shape": [64, 2, 4, 192],
                        "input_metadata": cfg, "frames": 1}
            (source / "metadata.json").write_text(json.dumps(metadata))
            np.savez(source / "range_axis.npz", range_m=np.arange(192) * .195)
            stamp = np.int64(1591549407472772011)
            data = np.zeros((64, 2, 4, 192), np.complex64)
            data[..., 20] = 1
            np.savez(source / "frame_000000.npz", range_fft=data, timestamp_ns=stamp)
            report = process_directory(source, dest)
            self.assertEqual(report["frames_with_global_doppler_power_peak_at_zero"], 1)
            with np.load(dest / "frame_000000.npz") as saved:
                self.assertEqual(saved["timestamp_ns"], stamp)
                self.assertEqual(saved["range_doppler"].dtype, np.complex64)
                self.assertTrue(saved["detection_mask"][20, 32])
                self.assertTrue(np.all(saved["detection_velocity_m_s"] == 0))


if __name__ == "__main__":
    unittest.main()
