import numpy as np
import scipy.sparse as spa
from scipy.sparse.linalg import spsolve


def voisins(S: int, G: np.array) -> list:
    """Return list of neighbors of node ``S`` in adjacency matrix ``G`` (np.inf means no edge)."""
    indices = np.where(G[S, :] != np.inf)[0]
    return list(indices)


def calculNouvellesPressions(
    Graphe: np.array,
    Blob: np.array,
    Terminaux: list,
    puit: int,
    débitEntrant: float,
    epsilon: float,
) -> np.array:
    """Solve sparse linear system for node pressures based on Kirchhoff's law."""
    n = np.shape(Graphe)[0]

    A = spa.lil_matrix((n, n), dtype=float)
    B = np.zeros((n,))

    # Sources
    for k in Terminaux:
        if k != puit:
            B[k] = -débitEntrant

    for S in range(n):
        if S == puit:
            A[S, S] = 1.0
            B[S] = 0.0
        else:
            sum_conductance_over_length = 0.0
            for V in voisins(S, Blob):
                if Blob[S, V] != np.inf and Graphe[S, V] != np.inf and Graphe[S, V] > 0:
                    term = Blob[S, V] / Graphe[S, V]
                    A[S, V] += term
                    sum_conductance_over_length += term
            A[S, S] = -sum_conductance_over_length
            if abs(A[S, S]) < epsilon and S not in Terminaux:
                A[S, S] = 1.0
                B[S] = 0.0

    try:
        Pression = spsolve(A.tocsr(), B)
    except Exception as e:
        print(f"Erreur spsolve: {e}")
        Pression = np.full((n,), np.nan)

    return Pression
