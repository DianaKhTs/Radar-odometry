import csv
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from ProcessRawData.radar_config import load_config
from RangeDoppler.doppler import compute_doppler, doppler_axes
from .beamforming import load_array, compensate_tx, steering_vectors, bartlett, polar_to_xy
from .process_range_angle import process_directory, DEFAULT_ARRAY

ROOT = Path(__file__).resolve().parents[1]


class TestRangeAngle(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(ROOT / "radarcfg.tar", "radarcfg/outdoor_human_rcs_30m.cfg").metadata()
        self.axes = doppler_axes(self.cfg, 64)
        self.wavelength = self.axes["wavelength_m"]
        self.model, self.positions, self.correction = load_array(DEFAULT_ARRAY, self.cfg, self.wavelength)
        self.angles = np.linspace(-60, 60, 241)
        self.steering = steering_vectors(self.angles, self.positions, self.wavelength)

    def synthetic(self, theta, k):
        fd = k / (64 * self.cfg["same_tx_interval_s"])
        spatial = np.exp(-2j * np.pi * self.positions / self.wavelength * np.sin(np.deg2rad(theta)))
        times = np.arange(64)[:, None] * self.cfg["same_tx_interval_s"] + np.asarray(self.cfg["tx_offsets_s"])[None, :]
        samples = spatial[None, :, :] * np.exp(2j * np.pi * fd * times)[:, :, None]
        data = np.zeros((64, 2, 4, 32), np.complex64)
        data[..., 20] = samples
        cube, _ = compute_doppler(data)
        return fd, cube[20, (k + 32) % 64][None, ...]

    def test_angles_tx_timing_and_frequency_sign(self):
        for theta in (-35., 0., 27.5):
            for k in (-21, 0, 19):
                fd, samples = self.synthetic(theta, k)
                corrected = compensate_tx(samples, [fd], self.cfg["tx_offsets_s"])
                power, coherence = bartlett(corrected, self.steering)
                peak = power.argmax(axis=1)[0]
                self.assertEqual(self.angles[peak], theta)
                self.assertAlmostEqual(coherence[0, peak], 1, places=6)
                np.testing.assert_allclose(np.abs(corrected), np.abs(samples), rtol=1e-6)

    def test_wrong_compensation_degrades_motion_case(self):
        fd, samples = self.synthetic(20., 25)
        good, _ = bartlett(compensate_tx(samples, [fd], self.cfg["tx_offsets_s"]), self.steering)
        bad, _ = bartlett(compensate_tx(samples, [-fd], self.cfg["tx_offsets_s"]), self.steering)
        truebin = np.flatnonzero(self.angles == 20.)[0]
        self.assertGreater(good[0, truebin], 2 * bad[0, truebin])

    def test_alias_order_matters(self):
        # +39 bins aliases to -25; the actual TX time phase still uses +39.
        fd, samples = self.synthetic(-15., 39)
        wrapped = fd - 1 / self.cfg["same_tx_interval_s"]
        correct, _ = bartlett(compensate_tx(samples, [fd], self.cfg["tx_offsets_s"]), self.steering)
        incorrect, _ = bartlett(compensate_tx(samples, [wrapped], self.cfg["tx_offsets_s"]), self.steering)
        truebin = np.flatnonzero(self.angles == -15.)[0]
        self.assertEqual(self.angles[correct.argmax()], -15.)
        self.assertLess(incorrect[0, truebin], correct[0, truebin] * .01)

    def test_xy_and_channel_phase_calibration(self):
        x, y = polar_to_xy([10, 10, 10], [-30, 0, 30])
        np.testing.assert_allclose(x, [np.sqrt(75), 10, np.sqrt(75)])
        np.testing.assert_allclose(y, [-5, 0, 5], atol=1e-12)
        target = np.exp(-2j * np.pi * self.positions / self.wavelength * np.sin(np.deg2rad(30)))
        bias = np.exp(1j * np.arange(8).reshape(2, 4) * .8)
        with tempfile.TemporaryDirectory() as tmp:
            model = {**self.model, "correction_real": (1 / bias).real.tolist(),
                     "correction_imag": (1 / bias).imag.tolist()}
            path = Path(tmp) / "calibrated.json"
            path.write_text(json.dumps(model))
            _, _, correction = load_array(path, self.cfg, self.wavelength)
        power, _ = bartlett((target * bias * correction)[None], self.steering)
        self.assertEqual(self.angles[power.argmax()], 30.)

    def test_channel_permutation_and_geometry(self):
        self.assertEqual(self.positions.shape, (2, 4))
        with self.assertRaises(ValueError):
            load_array(DEFAULT_ARRAY, {**self.cfg, "tx_ids": [2, 0]}, self.wavelength)
        target = np.exp(-2j * np.pi * self.positions / self.wavelength * np.sin(np.deg2rad(25)))
        reverse = target.ravel()[::-1].reshape(1, 2, 4)
        power, _ = bartlett(reverse, self.steering)
        self.assertEqual(self.angles[power.argmax()], -25.)

    def test_empty_input_and_invalid_shapes(self):
        power, coherence = bartlett(np.zeros((0, 2, 4), complex), self.steering)
        self.assertEqual(power.shape, (0, 241))
        self.assertEqual(coherence.shape, (0, 241))
        with self.assertRaises(ValueError):
            compensate_tx(np.ones((1, 2, 4)), [0, 1], [0, 1])
        with self.assertRaises(ValueError):
            steering_vectors([90], self.positions, self.wavelength)

    def test_point_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, out = Path(tmp) / "rd", Path(tmp) / "points"
            source.mkdir()
            fd, samples = self.synthetic(25., 6)
            cube = np.zeros((32, 64, 2, 4), np.complex64)
            cube[20, 38] = samples[0]
            mask = np.zeros((32, 64), bool)
            mask[20, 38] = True
            timestamp = np.int64(1591549407472772011)
            metadata = {"axes": ["range_bin", "doppler_bin", "tx", "rx"], "doppler_fftshift": True,
                        "shape": list(cube.shape), "frames": 1, "velocity_sign": 1,
                        "input_metadata": {"input_metadata": self.cfg}, **{k: v for k, v in self.axes.items() if np.isscalar(v)}}
            (source / "metadata.json").write_text(json.dumps(metadata))
            np.savez(source / "axes.npz", range_m=np.arange(32) * .2,
                     doppler_frequency_hz=self.axes["doppler_frequency_hz"])
            np.savez(source / "frame_000000.npz", range_doppler=cube, detection_mask=mask,
                     timestamp_ns=timestamp, noise=np.ones((32, 64)), power=np.sum(abs(cube)**2, axis=(2, 3)))
            report = process_directory(source, out)
            self.assertEqual(report["points"], 1)
            with np.load(out / "frame_000000.npz") as points:
                self.assertEqual(points["timestamp_ns"], timestamp)
                self.assertEqual(points["azimuth_deg"][0], 25.)
                self.assertAlmostEqual(points["radial_velocity_m_s"][0], fd * self.wavelength / 2)
                self.assertAlmostEqual(points["x_m"][0], 4 * np.cos(np.deg2rad(25)))
            with (out / "points.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 1)


if __name__ == "__main__":
    unittest.main()
