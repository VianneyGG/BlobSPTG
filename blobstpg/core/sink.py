import numpy as np
import numpy.random as rd

from .pressure import voisins


def longueurNoeuds(Graphe: np.array, Noeud: int) -> float:
    res = 0.0
    for k in voisins(Noeud, Graphe):
        res += Graphe[Noeud, k]
    return float(res)


def proba(Graphe: np.array, Terminaux_list: list) -> list:
    n = len(Terminaux_list)
    if n == 0:
        return []
    lengths = [longueurNoeuds(Graphe, T) for T in Terminaux_list]
    sorted_pairs = sorted(zip(Terminaux_list, lengths), key=lambda x: x[1])
    sorted_lengths = [l for _, l in sorted_pairs]
    index_in_sorted = {node: i for i, (node, _) in enumerate(sorted_pairs)}
    total_length = sum(sorted_lengths)
    if total_length == 0:
        return [1.0 / n] * n
    probabilities = [sorted_lengths[n - index_in_sorted[node] - 1] / total_length for node in Terminaux_list]
    return probabilities


def selectionPuit(Graphe: np.array, Terminaux: set, mode: str) -> int:
    if not Terminaux:
        raise ValueError("L'ensemble des terminaux ne peut pas être vide.")
    terminaux_list = list(Terminaux)
    if mode == 'unif':
        return int(rd.choice(terminaux_list))
    else:
        probabilities = proba(Graphe, terminaux_list)
        probabilities_np = np.array(probabilities, dtype=float)
        prob_sum = probabilities_np.sum()
        if prob_sum <= 0:
            return int(rd.choice(terminaux_list))
        probabilities_np /= prob_sum
        return int(rd.choice(terminaux_list, p=probabilities_np))
