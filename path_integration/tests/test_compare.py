import json
from pathlib import Path

import numpy as np
import pytest

from dsp_project.compare import compare_velocity
from dsp_project.reference import Reference


def test_reference_comparison_known_velocity(tmp_path: Path) -> None:
    sequence = tmp_path / "sequence"
    radar = sequence / "ars548/points"
    radar.mkdir(parents=True)
    (sequence / "tf_static.launch").write_text(
        '<launch><node type="static_transform_publisher" '
        'args="0 0 0 0 0 0 1 /base_link /PandarXT-32 100" />'
        '<node type="static_transform_publisher" '
        'args="0 0 0 0 0 0 1 /base_link /ars548 100" /></launch>'
    )
    (radar / "times.txt").write_text("1.2\n1.3\n")
    xyz = np.random.default_rng(5).normal(size=(30, 3))
    truth = np.array([3.0, -0.2, 0.1])
    d = -(xyz / np.linalg.norm(xyz, axis=1)[:, None]) @ truth
    header = (
        b"FIELDS x y z doppler doppler_std\nSIZE 4 4 4 4 4\nTYPE F F F F F\n"
        b"WIDTH 30\nHEIGHT 1\nPOINTS 30\nDATA binary\n"
    )
    for stamp in ("1.2", "1.3"):
        payload = np.column_stack([xyz, d, np.full(30, 0.25)]).astype("<f4").tobytes()
        (radar / f"{stamp}.pcd").write_bytes(header + payload)
    t = np.linspace(1, 1.5, 6)
    ref = tmp_path / "ref.csv"
    column_names = (
        "time(sec),M_p_L_x,M_p_L_y,M_p_L_z,M_q_L_x,M_q_L_y,M_q_L_z,M_q_L_w,M_v_L_x,M_v_L_y,M_v_L_z"
    )
    values = np.column_stack(
        [t, t[:, None] * truth, np.tile([0, 0, 0, 1], (6, 1)), np.tile(truth, (6, 1))]
    )
    np.savetxt(ref, values, delimiter=",", header=column_names, comments="#")
    np.savetxt(tmp_path / "deviations.csv", np.column_stack([t, np.zeros((6, 3))]), delimiter=",")
    output = tmp_path / "results"
    result = compare_velocity(sequence, ref, output, seed=3)
    assert result["common_support_count"] == 2
    for method in result["methods"].values():
        assert method["common"]["vector_rmse_m_s"] < 1e-6
        assert method["failed_or_nonconverged"] == 0
    assert json.loads((output / "metrics.json").read_text())["seed"] == 3
    with pytest.raises(FileExistsError):
        compare_velocity(sequence, ref, output)
    ref.write_text("#incorrect header\n")
    with pytest.raises(ValueError, match="column definitions"):
        Reference.load(ref)
