import time
import heapq
import numpy as np

from blobstpg.core.initialization import initialisation
from blobstpg.core.pressure import calculNouvellesPressions
from blobstpg.core.update import miseAJour
from blobstpg.core.tools import poids
from blobstpg.core.pressure import voisins  # if needed by internals


def MSTbyPrim(graph_matrix: np.array, start_node_hint: int = 0) -> np.array:
    num_nodes = graph_matrix.shape[0]
    if num_nodes == 0:
        return np.full((0, 0), np.inf)

    start_node = start_node_hint if 0 <= start_node_hint < num_nodes else 0
    mst_matrix = np.full((num_nodes, num_nodes), np.inf)
    visited_nodes = set()
    min_weight = np.full(num_nodes, np.inf)
    parent_node = np.full(num_nodes, -1, dtype=int)
    priority_queue = []
    min_weight[start_node] = 0
    import heapq as _hq
    _hq.heappush(priority_queue, (0.0, start_node))
    while priority_queue and len(visited_nodes) < num_nodes:
        current_weight, current_node = _hq.heappop(priority_queue)
        if current_node in visited_nodes or current_weight > min_weight[current_node]:
            continue
        visited_nodes.add(current_node)
        if parent_node[current_node] != -1:
            prev_node = parent_node[current_node]
            edge_weight_in_mst = min_weight[current_node]
            mst_matrix[current_node, prev_node] = edge_weight_in_mst
            mst_matrix[prev_node, current_node] = edge_weight_in_mst
        for neighbor_node in range(num_nodes):
            edge_weight = graph_matrix[current_node, neighbor_node]
            if edge_weight != np.inf and neighbor_node not in visited_nodes:
                if edge_weight < min_weight[neighbor_node]:
                    min_weight[neighbor_node] = edge_weight
                    parent_node[neighbor_node] = current_node
                    _hq.heappush(priority_queue, (edge_weight, neighbor_node))
    return mst_matrix


def MS3_PO(
    Graphe: np.array,
    Terminaux: set[int],
    M: int = 1,
    K: int = 3000,
    alpha: float = 0.15,
    mu: float = 1,
    delta: float = 0.2,
    epsilon: float = 1e-3,
    débitEntrant: float = 1,
    modeProba: str = 'unif',
    modeRenfo: str = 'simple',
    display_result: bool = True,
    step_callback=None,
) -> np.array:
    t_start = time.time()
    Pressions = np.array([])
    meilleur_blob = None
    meilleur_poids = np.inf
    num_simulations = 1
    for _ in range(num_simulations):
        current_blob = initialisation(Graphe)
        current_step_index = 0
        if display_result and step_callback is not None:
            step_callback(current_blob.copy(), current_step_index)
        from blobstpg.core.sink import selectionPuit  # local import to avoid cycles if any
        for j in range(K):
            current_step_index = j + 1
            Puit = selectionPuit(Graphe, Terminaux, modeProba)
            Pressions = calculNouvellesPressions(Graphe, current_blob, Terminaux, Puit, débitEntrant, epsilon)
            miseAJour(Graphe, np.full_like(Graphe, np.inf), current_blob, j, Pressions, alpha, mu, delta, epsilon, False, modeRenfo)
            if display_result and step_callback is not None and current_step_index % 10 == 0:
                step_callback(current_blob.copy(), current_step_index)
        mst_start_node = next(iter(Terminaux)) if Terminaux else 0
        mst_input_matrix = np.full_like(current_blob, np.inf)
        finite_mask = np.isfinite(current_blob)
        current_step_index = K + 1
        if np.any(finite_mask):
            max_finite_conductivity = np.max(current_blob[finite_mask]) + 1
            mst_input_matrix[finite_mask] = max_finite_conductivity - current_blob[finite_mask]
            mst_sim_structure = MSTbyPrim(mst_input_matrix, start_node_hint=mst_start_node)
            deleted_edges_mask = np.isinf(mst_sim_structure)
            current_blob[deleted_edges_mask] = np.inf
            tree_edges_mask = np.isfinite(mst_sim_structure)
            if np.any(tree_edges_mask):
                current_blob[tree_edges_mask] = max_finite_conductivity + 1 - mst_sim_structure[tree_edges_mask]
            if display_result and step_callback is not None:
                step_callback(current_blob.copy(), current_step_index)
            from blobstpg.core.sink import selectionPuit as _sel
            for j in range(K // 3):
                current_step_index = K + 1 + j + 1
                Puit = _sel(Graphe, Terminaux, modeProba)
                Pressions = calculNouvellesPressions(Graphe, current_blob, Terminaux, Puit, débitEntrant, epsilon)
                miseAJour(Graphe, np.full_like(Graphe, np.inf), current_blob, K + j, Pressions, alpha, mu, delta, epsilon, False, modeRenfo)
                if display_result and step_callback is not None and (j + 1) % 10 == 0:
                    step_callback(current_blob.copy(), current_step_index)
        else:
            current_blob.fill(np.inf)
            if display_result and step_callback is not None:
                step_callback(current_blob.copy(), current_step_index)
        current_poids = poids(Graphe, current_blob)
        if np.isfinite(current_poids) and current_poids < meilleur_poids and current_poids > 0:
            meilleur_blob = current_blob.copy()
            meilleur_poids = current_poids
        elif meilleur_blob is None and np.isfinite(current_poids) and current_poids > 0:
            meilleur_blob = current_blob.copy()
            meilleur_poids = current_poids
    return meilleur_blob if (meilleur_blob is not None and meilleur_poids != np.inf) else np.full_like(Graphe, np.inf)
