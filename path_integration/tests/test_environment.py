"""Installation and scientific-library smoke tests; these are not dataset results."""

import io
import json
import subprocess
from pathlib import Path

import matplotlib
import numpy as np
from numpy.testing import assert_allclose
from scipy.linalg import lstsq
from scipy.spatial.transform import Rotation


def test_installed_console_script(tmp_path: Path) -> None:
    completed = subprocess.run(
        ["dsp-project", "doctor", "--path", str(tmp_path)],
        check=True,
        text=True,
        capture_output=True,
    )
    report = json.loads(completed.stdout)
    assert report["python"].startswith("3.12.")
    assert report["packages"]["dsp-project"] == "0.1.0"
    assert 0 < report["storage"]["free_bytes"] <= report["storage"]["total_bytes"]
    assert report["storage"]["path"] == str(tmp_path)


def test_missing_storage_path_fails(tmp_path: Path) -> None:
    completed = subprocess.run(
        ["dsp-project", "doctor", "--path", str(tmp_path / "missing")],
        text=True,
        capture_output=True,
    )
    assert completed.returncode != 0
    assert not completed.stdout


def test_numerical_runtime() -> None:
    """Exercise linked BLAS/LAPACK and SO(3) operations with a known solution."""
    design = np.array([[1.0, 0, 0], [0, 1, 0], [0, 0, 1], [1, 2, -1]])
    truth = np.array([8.0, -0.5, 0.2])
    solution, _, rank, singular_values = lstsq(design, design @ truth)
    assert rank == 3
    assert np.all(singular_values > 0)
    assert_allclose(solution, truth, atol=1e-12)
    rotation = Rotation.from_rotvec([0.1, -0.2, 0.3]).as_matrix()
    assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-14)
    assert_allclose(np.linalg.det(rotation), 1.0, atol=1e-14)


def test_headless_plotting() -> None:
    """Verify plotting works without a display server and produces a PNG."""
    matplotlib.use("Agg", force=True)
    from matplotlib import pyplot as plt

    figure, axes = plt.subplots()
    try:
        axes.plot([0, 1], [0, 1])
        with io.BytesIO() as stream:
            figure.savefig(stream, format="png")
            assert stream.getvalue().startswith(b"\x89PNG\r\n\x1a\n")
    finally:
        plt.close(figure)
