import numpy as np
import networkx as nx


def poids(Graphe: np.array, arbre: np.array) -> float:
    mask_arbre = arbre != np.inf
    mask_graphe = Graphe != np.inf
    valid_mask = mask_arbre & mask_graphe
    poids_total = np.sum(Graphe[valid_mask]) / 2.0
    return float(poids_total)


def np2nx(Graphe: np.array) -> nx.Graph:
    G_temp = np.where(Graphe == np.inf, 0, Graphe)
    G_nx = nx.from_numpy_array(G_temp)
    edges_to_remove = []
    for u, v, d in G_nx.edges(data=True):
        original_weight = Graphe[u, v]
        if original_weight == np.inf:
            edges_to_remove.append((u, v))
        else:
            d['poids'] = float(original_weight)
    G_nx.remove_edges_from(edges_to_remove)
    return G_nx


def nx2np(Graphe_nx: nx.Graph, nodelist=None) -> np.array:
    if nodelist is None:
        nodelist = sorted(Graphe_nx.nodes())
    G_np = nx.to_numpy_array(Graphe_nx, nodelist=nodelist, weight='weight', nonedge=np.inf)
    np.fill_diagonal(G_np, np.inf)
    return G_np
