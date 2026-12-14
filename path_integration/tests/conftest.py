"""Read-only upstream fixtures are opt-in."""

import os
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def root():
    folder = os.environ.get("RADAR_TEST_ROOT")
    if not folder:
        pytest.skip("Incomplete regression gate. Set RADAR_TEST_ROOT to the DSP_project directory.")
    path = Path(folder)
    assert path.is_dir()
    return path
