"""Ordering, malformed-input, and exporter-equivalence tests."""
from pathlib import Path
import struct
import tarfile
import unittest
import numpy as np
from .adc_decoder import decode_adc, payload_values
from .radar_config import load_config, parse_config

ROOT = Path(__file__).resolve().parents[1]


class TestRawData(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(ROOT / "radarcfg.tar", "radarcfg/outdoor_human_rcs_30m.cfg")

    def test_profile(self):
        self.assertEqual(self.cfg.shape, (64, 2, 4, 192))
        self.assertEqual(self.cfg.tx_ids, (0, 2))
        self.assertEqual(self.cfg.expected_int16, 196608)
        self.assertAlmostEqual(self.cfg.same_tx_interval_s, 62.76e-6)

    def test_known_axis_labels(self):
        l, t, r, s = np.indices(self.cfg.shape)
        real = (l * 100 + t * 20 + r * 3 + s).astype(np.int16)
        imag = (-l * 100 - t * 20 - r * 3 - s - 1).astype(np.int16)
        groups = np.concatenate((real.transpose(0, 1, 3, 2),
                                 imag.transpose(0, 1, 3, 2)), axis=-1)
        result = decode_adc(groups.ravel(), self.cfg)
        np.testing.assert_array_equal(result.real, real)
        np.testing.assert_array_equal(result.imag, imag)
        self.assertEqual(result.dtype, np.complex64)

    def test_matches_original_exporter(self):
        with tarfile.open(ROOT / "exporter.tar") as archive:
            source = archive.extractfile("exporter/dataloader/radar/ros_bridge.py").read()
        namespace = {}
        exec(compile(source, "exporter/ros_bridge.py", "exec"), namespace)
        raw = np.random.default_rng(42).integers(-32768, 32768,
                                                self.cfg.expected_int16, dtype=np.int16)
        msg = type("Message", (), {"data": raw})()
        original = namespace["rosmsg_to_radarcube_v1"](msg, {
            "numChirps": 128, "profiles": [{"adcSamples": 192}],
            "numLanes": 4, "chirps": [0, 1]})
        np.testing.assert_array_equal(decode_adc(raw, self.cfg).reshape(64, 8, 192), original)

    def test_payload_validation(self):
        raw = np.zeros(self.cfg.expected_int16, dtype="<i2")
        payload = struct.pack("<I", raw.size) + raw.tobytes()
        np.testing.assert_array_equal(payload_values(payload, self.cfg), raw)
        for bad in (b"", payload[:-1], payload + b"x", b"\x00\x00\x00\x00"):
            with self.assertRaises(ValueError):
                payload_values(bad, self.cfg)
        with self.assertRaises(ValueError):
            decode_adc(raw.astype(np.float32), self.cfg)

    def test_rejects_unsupported_config(self):
        with tarfile.open(ROOT / "radarcfg.tar") as archive:
            text = archive.extractfile("radarcfg/outdoor_human_rcs_30m.cfg").read().decode()
        for bad in (text.replace("adcCfg 2 1", "adcCfg 2 2"),
                    text.replace("channelCfg 15 5 0", "channelCfg 7 5 0"),
                    text.replace("chirpCfg 1 1 0 0 0 0 0 4", "chirpCfg 1 1 0 0 0 0 0 1")):
            with self.assertRaises(ValueError):
                parse_config(bad)


if __name__ == "__main__":
    unittest.main()
