import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from dsp_project.sensitivity import integrate_held


def test_dropout_propagation_is_causal_and_tracks_age() -> None:
    t = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    rm = Rotation.identity(4)
    rt = np.array([0.0, 1.0])
    rv = np.array([[1.0, 0, 0], [3.0, 0, 0]])
    p, age = integrate_held(t, rm, np.zeros((4, 3)), rt, rv, np.eye(4))
    assert_allclose(p[:, 0], [0, 0.5, 1, 2.5, 4])
    assert_allclose(age, [0, 0.5, 0, 0.5, 1])
    with pytest.raises(ValueError, match="before"):
        integrate_held(t, rm, np.zeros((4, 3)), np.array([0.1]), rv[:1], np.eye(4))
