"""Reconstruct an offline trajectory from IMU and ordered RangeAngle files."""

import argparse
import json
from pathlib import Path

from . import Calibration, Initialization, RecoveryConfig, load_range_angle, reconstruct_offline
from .io import iter_imu, save_trajectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("imu", help="NPZ with timestamp_ns, angular_velocity and specific_force")
    parser.add_argument("frames", nargs="+", help="ordered RangeAngle NPZ files")
    parser.add_argument("-o", "--output", required=True)
    parser.add_argument("--config", type=Path, help="JSON calibration and recovery settings")
    args = parser.parse_args()

    settings = json.loads(args.config.read_text()) if args.config else {}
    calibration = Calibration(**settings.get("calibration", {}))
    initial = None

    if "initialization" in settings:
        initial = Initialization(**settings["initialization"], gyro_bias=calibration.gyro_bias)

    states = reconstruct_offline(
        iter_imu(args.imu),
        map(load_range_angle, args.frames),
        calibration,
        initialization=initial,
        recovery_config=RecoveryConfig(**settings.get("recovery", {})),
        bias_activation_ns=settings.get("bias_activation_ns"),
        maximum_bracket_s=settings.get("maximum_bracket_s", 0.8),
    )
    save_trajectory(args.output, states)


if __name__ == "__main__":
    main()
