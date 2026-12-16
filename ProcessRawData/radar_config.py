"""Parse the supported RaDICaL single-profile, four-RX TDM capture mode."""
from dataclasses import asdict, dataclass
from pathlib import Path
import tarfile


@dataclass(frozen=True)
class RadarConfig:
    source: str
    rx_ids: tuple[int, ...]
    tx_ids: tuple[int, ...]  # Physical TX IDs, in chronological chirp order.
    loops: int
    adc_samples: int
    sample_rate_hz: float
    start_frequency_hz: float
    slope_hz_per_s: float
    adc_start_s: float
    idle_s: float
    ramp_end_s: float
    frame_period_s: float

    @property
    def chirp_period_s(self):
        return self.idle_s + self.ramp_end_s

    @property
    def same_tx_interval_s(self):
        return len(self.tx_ids) * self.chirp_period_s

    @property
    def shape(self):
        return self.loops, len(self.tx_ids), len(self.rx_ids), self.adc_samples

    @property
    def expected_int16(self):
        a, b, c, d = self.shape
        return 2 * a * b * c * d

    def metadata(self):
        """
        Input:
            self: validated RadarConfig instance.

        Combine capture fields with axis names, dimensions and derived
        chirp timing, TX offsets and expected payload size.

        Output:
            Dictionary of acquisition metadata suitable for JSON export.
        """
        return {**asdict(self), "axes": ["loop", "tx", "rx", "sample"],
                "shape": self.shape, "expected_int16": self.expected_int16,
                "chirp_period_s": self.chirp_period_s,
                "same_tx_interval_s": self.same_tx_interval_s,
                "tx_offsets_s": [i * self.chirp_period_s for i in range(len(self.tx_ids))]}


def parse_config(text: str, source: str = "text") -> RadarConfig:
    """
    Input:
        text: TI radar commands; source: configuration provenance label.

    Parse and validate the supported single-profile, four-RX TDM capture
    mode and convert waveform parameters to SI units.

    Output:
        RadarConfig with acquisition dimensions, channel IDs and timing.
    """
    commands = {}
    for line in text.splitlines():
        parts = line.split("%", 1)[0].split()
        if parts:
            commands.setdefault(parts[0], []).append(parts[1:])

    def one(name):
        rows = commands.get(name, [])
        if len(rows) != 1:
            raise ValueError(f"Expected exactly one {name}, got {len(rows)}")
        return rows[0]

    channel, adc, profile, frame = (one(x) for x in
                                   ("channelCfg", "adcCfg", "profileCfg", "frameCfg"))
    if [int(x) for x in adc] != [2, 1]:
        raise ValueError("Only 16-bit complex 1x ADC mode is supported")
    if int(channel[0]) != 15 or int(channel[2]) != 0:
        raise ValueError("Exporter layout requires all four RX and non-cascaded mode")
    first, last, loops = map(int, frame[:3])
    chirps = {}
    for row in commands.get("chirpCfg", []):
        if int(row[2]) != int(profile[0]) or any(float(x) != 0 for x in row[3:7]):
            raise ValueError("Multiple profiles or chirp parameter variations are unsupported")
        for index in range(int(row[0]), int(row[1]) + 1):
            if index in chirps:
                raise ValueError("Overlapping chirp definitions")
            chirps[index] = int(row[7])
    masks = [chirps.get(i, 0) for i in range(first, last + 1)]
    if not masks or any(m not in (1, 2, 4) for m in masks) or len(set(masks)) != len(masks):
        raise ValueError("Require one distinct physical TX per chirp in the TDM cycle")
    if any(m & int(channel[1]) != m for m in masks) or sum(masks) != int(channel[1]):
        raise ValueError("Chirp TX schedule and channel TX mask differ")
    cfg = RadarConfig(source, (0, 1, 2, 3), tuple(m.bit_length() - 1 for m in masks),
                      loops, int(profile[9]), float(profile[10]) * 1e3,
                      float(profile[1]) * 1e9, float(profile[7]) * 1e12,
                      float(profile[3]) * 1e-6, float(profile[2]) * 1e-6,
                      float(profile[4]) * 1e-6, float(frame[4]) * 1e-3)
    if min(cfg.shape) <= 0 or min(cfg.sample_rate_hz, cfg.start_frequency_hz,
                                 cfg.slope_hz_per_s, cfg.chirp_period_s,
                                 cfg.frame_period_s) <= 0:
        raise ValueError("Invalid dimensions or waveform parameters")
    if cfg.adc_start_s + cfg.adc_samples / cfg.sample_rate_hz > cfg.ramp_end_s:
        raise ValueError("ADC sampling extends past the chirp ramp")
    if cfg.loops * cfg.same_tx_interval_s > cfg.frame_period_s:
        raise ValueError("Chirp sequence exceeds frame period")
    return cfg


def load_config(path: Path, member: str | None = None) -> RadarConfig:
    """
    Input:
        path: .cfg file or archive; member: optional archive member name.

    Read configuration text directly or from the named archive member
    without extracting files, then validate the capture configuration.

    Output:
        Parsed RadarConfig.
    """
    if member:
        with tarfile.open(path, "r:*") as archive:
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError(f"Not a regular archive member: {member}")
            text = stream.read().decode("utf-8")
        return parse_config(text, f"{path.resolve()}::{member}")
    return parse_config(path.read_text(), str(path.resolve()))
