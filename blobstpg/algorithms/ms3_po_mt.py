import time
import numpy as np
from multiprocessing import Pool, cpu_count
from tqdm.auto import tqdm

from blobstpg.core.initialization import initialisation
from blobstpg.core.sink import selectionPuit
from blobstpg.core.pressure import calculNouvellesPressions
from blobstpg.core.update import miseAJour
from blobstpg.core.tools import poids


def MSTbyPrim(graph_matrix: np.array, start_node_hint: int = 0, ST: bool = False) -> np.array:
    import heapq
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
    heapq.heappush(priority_queue, (0.0, start_node))
    while priority_queue and len(visited_nodes) < num_nodes:
        current_weight, current_node = heapq.heappop(priority_queue)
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
                    heapq.heappush(priority_queue, (edge_weight, neighbor_node))
    if len(visited_nodes) < num_nodes and not ST:
        print(f"Warning: Input graph appears disconnected. MST found only for the component containing the start node ({start_node}).")
    return mst_matrix


def run_single_blob_simulation(
    Graphe,
    Best_blob: np.array,
    Terminaux,
    K,
    alpha,
    mu,
    delta,
    epsilon,
    débitEntrant,
    evol: bool,
    modeProba,
    modeRenfo,
    should_record_steps,
    m_idx,
):
    intermediate_steps = [] if should_record_steps else None
    current_blob = initialisation(Graphe)
    current_step_index = 0
    if should_record_steps:
        intermediate_steps.append((current_step_index, current_blob.copy()))
    for j in range(K):
        current_step_index = j + 1
        Puit = selectionPuit(Graphe, Terminaux, modeProba)
        Pressions = calculNouvellesPressions(Graphe, current_blob, Terminaux, Puit, débitEntrant, epsilon)
        miseAJour(Graphe, Best_blob, current_blob, j, Pressions, alpha, mu, delta, epsilon, evol, modeRenfo)
        if should_record_steps and current_step_index % 10 == 0:
            intermediate_steps.append((current_step_index, current_blob.copy()))
    mst_start_node = next(iter(Terminaux)) if Terminaux else 0
    current_step_index = K + 1
    mst_input_matrix = np.full_like(current_blob, np.inf)
    finite_mask = np.isfinite(current_blob)
    if np.any(finite_mask):
        max_finite_conductivity = np.max(current_blob[finite_mask]) + 1
        mst_input_matrix[finite_mask] = max_finite_conductivity - current_blob[finite_mask]
        mst_sim_structure = MSTbyPrim(mst_input_matrix, start_node_hint=mst_start_node, ST=True)
        deleted_edges_mask = np.isinf(mst_sim_structure)
        current_blob[deleted_edges_mask] = np.inf
        tree_edges_mask = np.isfinite(mst_sim_structure)
        if np.any(tree_edges_mask):
            current_blob[tree_edges_mask] = max_finite_conductivity + 1 - mst_sim_structure[tree_edges_mask]
        if should_record_steps:
            intermediate_steps.append((current_step_index, current_blob.copy()))
        for j in range(K // 3):
            current_step_index = K + 1 + j + 1
            Puit = selectionPuit(Graphe, Terminaux, modeProba)
            Pressions = calculNouvellesPressions(Graphe, current_blob, Terminaux, Puit, débitEntrant, epsilon)
            miseAJour(Graphe, Best_blob, current_blob, K + j, Pressions, alpha, mu, delta, epsilon, evol, modeRenfo)
            if should_record_steps and (j + 1) % 10 == 0:
                intermediate_steps.append((current_step_index, current_blob.copy()))
    else:
        current_blob.fill(np.inf)
        if should_record_steps:
            intermediate_steps.append((current_step_index, current_blob.copy()))
    current_poids = poids(Graphe, current_blob)
    return current_blob, current_poids, intermediate_steps


def MS3_PO_MT(
    Graphe: np.array,
    Terminaux: set[int],
    M: int = 1,
    K: int = 3000,
    alpha: float = 0.15,
    mu: float = 1,
    delta: float = 0.2,
    epsilon: float = 1e-3,
    S: int = 5,
    évol: bool = False,
    débitEntrant: float = 1,
    modeProba: str = 'unif',
    modeRenfo: str = 'simple',
    display_result: bool = True,
    step_callback=None,
) -> np.array:
    t_start = time.time()
    if not évol:
        num_workers = min(M, cpu_count())
        tasks_args = []
        for i in range(M):
            should_record = display_result and i == 0 and step_callback is not None
            tasks_args.append((
                Graphe,
                np.full_like(Graphe, np.inf),
                Terminaux,
                K,
                alpha,
                mu,
                delta,
                epsilon,
                débitEntrant,
                False,
                modeProba,
                modeRenfo,
                should_record,
                i,
            ))
        recorded_steps = None
        with Pool(processes=num_workers) as pool:
            results = list(tqdm(pool.starmap(run_single_blob_simulation, tasks_args), total=M))
        best_blob = None
        best_weight = np.inf
        for i, (blob, poids_blob, steps) in enumerate(results):
            if poids_blob < best_weight and poids_blob > 0:
                best_weight = poids_blob
                best_blob = blob
            if i == 0 and steps is not None:
                recorded_steps = steps
        if recorded_steps and step_callback:
            for original_step_index, step_data in recorded_steps:
                step_callback(step_data, original_step_index)
        return best_blob if best_blob is not None else np.full_like(Graphe, np.inf)
    else:
        best_blob = MS3_PO_MT(
            Graphe,
            Terminaux,
            M=M,
            K=K,
            alpha=alpha,
            mu=mu,
            delta=delta,
            epsilon=epsilon,
            S=1,
            évol=False,
            débitEntrant=débitEntrant,
            modeProba=modeProba,
            modeRenfo=modeRenfo,
            display_result=False,
        )
        for outer in range(S - 1):
            num_workers = min(M, cpu_count())
            tasks_args = []
            for i in range(M):
                should_record = display_result and i == 0 and step_callback is not None
                tasks_args.append((
                    Graphe,
                    np.full_like(Graphe, np.inf),
                    Terminaux,
                    K,
                    alpha,
                    mu,
                    delta,
                    epsilon,
                    débitEntrant,
                    True,
                    modeProba,
                    modeRenfo,
                    should_record,
                    i,
                ))
            recorded_steps = None
            with Pool(processes=num_workers) as pool:
                results = list(tqdm(pool.starmap(run_single_blob_simulation, tasks_args), total=M))
            best_blob = None
            best_weight = np.inf
            for i, (blob, poids_blob, steps) in enumerate(results):
                if poids_blob < best_weight and poids_blob > 0:
                    best_weight = poids_blob
                    best_blob = blob
                if i == 0 and steps is not None:
                    recorded_steps = steps
            if recorded_steps and step_callback:
                for original_step_index, step_data in recorded_steps:
                    step_callback(step_data, original_step_index)
        return best_blob if best_blob is not None else np.full_like(Graphe, np.inf)
