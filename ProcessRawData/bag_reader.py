"""Stream indexed ROS 1 radar messages without exporting image streams."""
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
import numpy as np
from rosbags.rosbag1 import Reader
from .adc_decoder import decode_adc, validate_payload
from .radar_config import RadarConfig


@dataclass
class ADCFrame:
    timestamp_ns: int  # Bag recording timestamp, not radar acquisition timestamp.
    adc: np.ndarray
    clipped_int16: int


def read_frames(path: Path, config: RadarConfig, *, topic: str = "/radar_data", start_frame: int = 0, max_frames: int = 300):
    """
    Input:
        path: ROS bag; config: acquisition settings; topic: radar topic;
        start_frame and max_frames: selected message interval.

    Validate the radar schema and timestamp order, decode each selected
    payload, and count samples at the int16 limits.

    Output:
        Iterator of ADCFrame objects containing bag timestamp, complex ADC
        array [loop, TX, RX, sample], and int16-limit count.
    """
    if start_frame < 0 or max_frames <= 0:
        raise ValueError("start_frame must be nonnegative and max_frames positive")
    with Reader(path) as reader:
        connections = [c for c in reader.connections if c.topic == topic]
        if not connections:
            raise ValueError(f"Topic {topic} not found in {path}")
        for c in connections:
            if c.msgtype != "mmWave/msg/data_frame" or c.msgdef.data.strip() != "int16[] data":
                raise ValueError(f"Unexpected radar schema: {c.msgtype}: {c.msgdef.data}")
        selected = islice(reader.messages(connections=connections),
                          start_frame, start_frame + max_frames)
        previous = None
        for _, timestamp, payload in selected:
            if previous is not None and timestamp <= previous:
                raise ValueError("Radar timestamps are duplicate or non-increasing")
            values  = validate_payload(payload, config)
            clipped = int(np.count_nonzero((values == -32768) | (values == 32767)))
            yield ADCFrame(timestamp, decode_adc(values, config), clipped)
            previous = timestamp
