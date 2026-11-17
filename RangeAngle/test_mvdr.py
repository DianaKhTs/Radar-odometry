import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from RangeDoppler.doppler import compute_doppler
from RangeFFT.range_fft import window_coefficients
from .beamforming import steering_vectors
from .mvdr import capon, reconstruct_slow_time, training_snapshots, CovarianceError
from . import test_range_angle
from .process_range_angle import process_directory


class TestMVDR(unittest.TestCase):
    def setUp(self):
        self.position = np.arange(8).reshape(2, 4) * .5
        self.angles = np.linspace(-60, 60, 241)
        self.steering = steering_vectors(self.angles, self.position, 1.)

    def test_white_covariance_analytic_scale(self):
        snapshots = (np.sqrt(8) * np.eye(8)).reshape(8, 2, 4).astype(complex)
        spectrum, diagnostics = capon(snapshots, self.steering, diagonal_loading=.01)
        np.testing.assert_allclose(spectrum, 1.01 / 8, rtol=1e-12)
        self.assertEqual(diagnostics["covariance_rank"], 8)
        self.assertAlmostEqual(diagnostics["loaded_condition"], 1)

    def test_single_angle_rank_deficiency_and_scale(self):
        for angle in (-30., 0., 25.):
            spatial = np.exp(-2j*np.pi*self.position*np.sin(np.deg2rad(angle)))
            snapshots = np.exp(1j*np.arange(32))[:,None,None] * spatial
            spectrum, diagnostics = capon(snapshots, self.steering)
            self.assertEqual(self.angles[np.argmax(spectrum)], angle)
            self.assertEqual(diagnostics["covariance_rank"], 1)
            self.assertTrue(np.isfinite(diagnostics["loaded_condition"]))
            scaled, _ = capon(3j * snapshots, self.steering)
            np.testing.assert_allclose(scaled, 9*spectrum, rtol=1e-10)

    def test_two_independent_sources_resolved(self):
        rng = np.random.default_rng(91)
        source_steering = steering_vectors([-6., 6.], self.position, 1.)
        sources = (rng.normal(size=(1024,2)) + 1j*rng.normal(size=(1024,2))) / np.sqrt(2)
        noise = .03*(rng.normal(size=(1024,8)) + 1j*rng.normal(size=(1024,8)))
        samples = (sources @ source_steering + noise).reshape(1024,2,4)
        spectrum, _ = capon(samples, self.steering, diagonal_loading=.001)
        for angle in (-6., 6.):
            neighborhood = np.flatnonzero(np.abs(self.angles-angle) <= 2)
            peak = neighborhood[np.argmax(spectrum[neighborhood])]
            self.assertLessEqual(abs(self.angles[peak]-angle), .5)
            self.assertGreater(spectrum[peak], 3*spectrum[np.flatnonzero(self.angles==0)[0]])

    def test_reconstruction_padding_windows_and_tx_phase(self):
        rng = np.random.default_rng(21)
        raw = (rng.normal(size=(64,2,4,5)) + 1j*rng.normal(size=(64,2,4,5))).astype(np.complex64)
        for window in ("none", "hann", "hamming"):
            cube, _ = compute_doppler(raw, n_fft=128, window=window)
            restored = reconstruct_slow_time(cube, 64)
            expected = (raw * window_coefficients(64, window)[:,None,None,None]).transpose(3,0,1,2)
            np.testing.assert_allclose(restored, expected, atol=2e-7, rtol=2e-6)
        # Signed fD and real TX timing: target demodulation removes all time phase.
        for fd in (-2500., 0., 3000.):
            offsets, interval = np.array([0.,31.38e-6]), 62.76e-6
            times = np.arange(64)[:,None]*interval + offsets[None,:]
            spatial = np.exp(-2j*np.pi*self.position*np.sin(np.deg2rad(-20)))
            data = spatial[None] * np.exp(2j*np.pi*fd*times)[:,:,None]
            data *= window_coefficients(64, "hann")[:,None,None]
            snapshots, effective = training_snapshots(data, fd, interval, offsets,
                np.ones((2,4)), block_length=4, window="hann")
            np.testing.assert_allclose(snapshots, np.broadcast_to(spatial, snapshots.shape), atol=1e-13)
            self.assertGreater(effective, 8)
            spectrum, _ = capon(snapshots, self.steering, effective_snapshots=effective)
            self.assertEqual(self.angles[np.argmax(spectrum)], -20.)

    def test_invalid_and_insufficient_training(self):
        with self.assertRaises(CovarianceError):
            capon(np.ones((1,2,4)), self.steering)
        with self.assertRaises(CovarianceError):
            capon(np.zeros((16,2,4)), self.steering)
        with self.assertRaises(CovarianceError):
            capon(np.ones((16,2,4)), self.steering, diagonal_loading=1e-12, max_condition=100)
        with self.assertRaises(CovarianceError):
            capon(np.ones((16,2,4)), self.steering, effective_snapshots=4)
        with self.assertRaises(ValueError):
            capon(np.ones((16,2,4))*np.nan, self.steering)
        with self.assertRaises(ValueError):
            capon(np.ones((16,2,4)), self.steering, diagonal_loading=0)

    def test_cli_export_and_fallback(self):
        fixture = test_range_angle.TestRangeAngle()
        fixture.setUp()
        with tempfile.TemporaryDirectory() as tmp:
            root, source = Path(tmp), Path(tmp)/"input"
            source.mkdir()
            # Full slow-time single plane wave at target bin 6, with TX phase.
            fd = fixture.axes["doppler_frequency_hz"][38]
            time = np.arange(64)[:,None]*fixture.cfg["same_tx_interval_s"] + np.array(fixture.cfg["tx_offsets_s"])[None]
            spatial = np.exp(-2j*np.pi*fixture.positions/fixture.wavelength*np.sin(np.deg2rad(25)))
            raw = np.zeros((64,2,4,32),np.complex64)
            raw[...,20] = spatial[None]*np.exp(2j*np.pi*fd*time)[:,:,None]
            cube, power = compute_doppler(raw)
            mask = np.zeros((32,64),bool)
            mask[20,38] = True
            meta = {"axes":["range_bin","doppler_bin","tx","rx"],"shape":list(cube.shape),
                    "doppler_fftshift":True,"doppler_window":"none","velocity_sign":1,"frames":2,
                    "input_metadata":{"input_metadata":fixture.cfg},
                    **{k:v for k,v in fixture.axes.items() if np.isscalar(v)}}
            (source/"metadata.json").write_text(json.dumps(meta))
            np.savez(source/"axes.npz",range_m=np.arange(32)*.2,
                     doppler_frequency_hz=fixture.axes["doppler_frequency_hz"])
            stamp = np.int64(1591549407472772011)
            for i in range(2):
                np.savez(source/f"frame_{i:06d}.npz",range_doppler=cube,
                         detection_mask=mask if i==0 else np.zeros_like(mask),timestamp_ns=stamp+i,
                         power=power,noise=np.ones((32,64)))
            for method, block, expected in (("bartlett",4,"bartlett"),("mvdr",4,"capon"),("capon",16,"bartlett")):
                out = root/f"{method}_{block}"
                report = process_directory(source,out,method=method,capon_block_length=block)
                with np.load(out/"frame_000000.npz") as data:
                    self.assertEqual(data["angle_method"][0],expected)
                    self.assertEqual(data["timestamp_ns"],stamp)
                    self.assertEqual(data["azimuth_deg"][0],25.)
                    self.assertEqual(data["bartlett_azimuth_deg"][0],25.)
                    if block==16:
                        self.assertIn("Insufficient",data["capon_fallback_reason"][0])
                        self.assertEqual(report["capon"]["bartlett_fallback_points"],1)
                with np.load(out/"frame_000001.npz") as empty:
                    self.assertEqual(empty["angle_method"].size,0)


if __name__ == "__main__":
    unittest.main()
