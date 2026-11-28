"""Boundary information for a quadratic velocity smoother with a finite buffer."""

from numpy.typing import NDArray


def advance_boundary(
    weight: float,
    observation: NDArray,
    prior_weight: float,
    prior_rhs: NDArray,
    coupling: float,
) -> tuple[float, NDArray]:
    """Eliminate the oldest knot from a first-difference quadratic objective.

    The past enters the next retained knot as w ||v||² - 2 b·v, expressed
    in velocity-fidelity units. The eliminated knot adds only one scalar
    and one 3-vector to the state, regardless of elapsed time.
    """
    total = weight + prior_weight
    rhs = weight * observation + prior_rhs
    multiplier = coupling / (total + coupling)
    return total * multiplier, rhs * multiplier
