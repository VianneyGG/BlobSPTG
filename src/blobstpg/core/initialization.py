import numpy as np
import numpy.random as rd


def initialisation(Graphe: np.array) -> np.array:
    """Initialize the Blob conductivity matrix based on the topology of ``Graphe``.

    Existing edges in ``Graphe`` receive a uniform initial conductivity in [0.5, 1].
    Non-edges are set to ``np.inf``.

    Args:
        Graphe: Weighted adjacency matrix (np.inf means no edge).

    Returns:
        np.array: Blob conductivity matrix.
    """
    n = np.shape(Graphe)[0]
    Blob = np.inf * np.ones((n, n))

    # Mask for existing edges
    mask_exist = Graphe != np.inf

    # Single random conductivity for all existing edges
    initial_conductivity_value = rd.uniform(0.5, 1)
    Blob[mask_exist] = initial_conductivity_value
    return Blob
