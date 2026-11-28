import csv
import json
from pathlib import Path

import numpy as np
import pytest

from dsp_project.audit import audit_sequence


def test_audit_records_failed_scans_without_overwriting(tmp_path: Path) -> None:
    sequence = tmp_path / "sequence"
    sequence.mkdir()
    (sequence / "tf_static.launch").write_text(
        '<launch><node type="static_transform_publisher" '
        'args="0 0 0 0 0 0 1 /base_link /ars548 100" /></launch>'
    )
    for sensor in ("mti3dk", "x36d", "zed2i"):
        folder = sequence / sensor
        folder.mkdir()
        imu = np.zeros((3, 11))
        imu[:, 0] = [1.0, 1.01, 1.02]
        imu[:, 3] = 9.81
        if sensor == "x36d":
            imu[-1, 0] = imu[-2, 0]
        np.savetxt(folder / "imu.txt", imu)
    for radar in ("ars548/points", "eagleg7/pcl", "eagleg7/enhanced"):
        folder = sequence / radar
        folder.mkdir(parents=True)
        (folder / "times.txt").write_text("1.0\n2.0\n")
        for stamp, xyz in (("1.0", np.eye(3)), ("2.0", np.ones((3, 3)))):
            header = (
                b"FIELDS x y z doppler\nSIZE 4 4 4 4\nTYPE F F F F\n"
                b"WIDTH 3\nHEIGHT 1\nPOINTS 3\nDATA binary\n"
            )
            payload = np.column_stack([xyz, [-1, -2, -3]]).astype("<f4").tobytes()
            (folder / f"{stamp}.pcd").write_bytes(header + payload)
    output = tmp_path / "result"
    report = audit_sequence(sequence, output, robust_scale=0.25)
    assert report["imu"]["x36d"]["status"] == "invalid"
    assert report["imu"]["x36d"]["duplicate_timestamps"] == 1
    assert report["radar"]["ars548/points"]["ols_failed_scans"] == 1
    with (output / "ars548_points_ols.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows[1]["vx_m_s"] == ""
    assert "Rank-deficient" in rows[1]["cauchy_status"]
    original = (output / "audit.json").read_bytes()
    assert json.loads(original)["reference"].startswith("TLS/PGO reference files absent")
    with pytest.raises(FileExistsError):
        audit_sequence(sequence, output)
    assert (output / "audit.json").read_bytes() == original
    selected = audit_sequence(sequence, tmp_path / "selected", radar_streams=("ars548/points",))
    assert list(selected["radar"]) == ["ars548/points"]
    assert selected["selected_radar_streams"] == ["ars548/points"]
