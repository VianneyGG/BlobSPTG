"""MS3-PO: multiple sources, single sink Physarum optimisation.

One simulation: every edge is a tube with a conductivity. At each step one terminal is drawn
as the sink and the others inject one unit of flow. Tubes that carry flow widen, the others
wither and are cut. After ``K`` steps the widest spanning tree is kept, the branches that lead
to no terminal are pruned, and ``refine`` reconnects the surviving nodes at the lowest cost.
"""

import os
from multiprocessing import Pool

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
from scipy.sparse.linalg import splu

from .graph import tree_cost


def sink_probabilities(G: np.ndarray, terminals: np.ndarray, mode: str) -> np.ndarray:
    """``uniform``, or ``weighted``: the shorter the edges around a terminal, the likelier."""
    k = len(terminals)
    if mode == "uniform":
        return np.full(k, 1 / k)
    if mode != "weighted":
        raise ValueError(f"unknown sink mode: {mode}")
    lengths = np.where(np.isfinite(G[terminals]), G[terminals], 0).sum(axis=1)
    order = np.argsort(lengths, kind="stable")
    p = np.empty(k)
    p[order] = lengths[order[::-1]]
    return p / p.sum()


def survival(step: int, mu: float, decay: str) -> float:
    """Share of its conductivity a tube keeps from one step to the next, before the flow term."""
    if decay == "constant":
        return 1 - mu
    if decay == "ageing":
        return float(np.exp(-(step - 10) / 100)) if step > 10 else 0.5
    raise ValueError(f"unknown decay: {decay}")


def pressures(n, u, v, conductance, terminals, sink) -> np.ndarray:
    """Solve Kirchhoff's law: the sink is held at 0 and every other terminal injects 1."""
    diagonal = np.bincount(u, conductance, n) + np.bincount(v, conductance, n)
    inflow = np.zeros(n)
    inflow[terminals] = 1
    # Nodes without tubes, and the sink, get the trivial equation p = 0.
    fixed = diagonal == 0
    fixed[sink] = True
    diagonal[fixed], inflow[fixed] = 1, 0
    free = ~fixed[u] & ~fixed[v]
    a, b, g = u[free], v[free], conductance[free]
    nodes = np.arange(n)
    laplacian = sp.csc_matrix(
        (np.r_[-g, -g, diagonal], (np.r_[a, b, nodes], np.r_[b, a, nodes])), shape=(n, n)
    )
    return splu(laplacian, permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True}).solve(inflow)


def prune(n, u, v, terminals) -> np.ndarray:
    """Mask of the tree edges left once dead-end branches without a terminal are removed."""
    keep = np.ones(len(u), bool)
    is_terminal = np.zeros(n, bool)
    is_terminal[terminals] = True
    while True:
        degree = np.bincount(u[keep], minlength=n) + np.bincount(v[keep], minlength=n)
        dead_end = (degree == 1) & ~is_terminal
        drop = keep & (dead_end[u] | dead_end[v])
        if not drop.any():
            return keep
        keep &= ~drop


def refine(G, tree, terminals) -> tuple[np.ndarray, np.ndarray]:
    """Cheapest tree on the nodes of ``tree`` in the full graph, pruned, until nothing changes.

    The mould picks good nodes but not always the cheapest edges between them.
    """
    n = len(G)
    inside = np.isfinite(tree).any(axis=0)
    while True:
        nodes = np.flatnonzero(inside)
        block = np.triu(G[np.ix_(nodes, nodes)], 1)
        a, b = np.nonzero(np.isfinite(block) & (block > 0))
        mst = minimum_spanning_tree(sp.csr_matrix((block[a, b], (a, b)), shape=block.shape)).tocoo()
        u, v = nodes[mst.row], nodes[mst.col]
        keep = prune(n, u, v, terminals)
        u, v = u[keep], v[keep]
        if len(u) + 1 == len(nodes):
            return u, v
        inside = np.zeros(n, bool)
        inside[u] = inside[v] = True


def simulate(
    G, terminals, K, alpha, mu, delta, epsilon, sink_mode, decay, polish, seed, best=None, on_step=None
):
    """One simulation. Returns the tree as a matrix of conductivities (``inf`` = no edge).

    ``best`` is the best tree of the previous rounds. While the living network costs more than it,
    its edges are reinforced by ``1 + delta`` and the others weakened by ``1 - delta``.
    ``on_step(matrix, step)`` is called every 10 steps and on the final tree.
    """
    n = len(G)
    rng = np.random.default_rng(seed)
    terminals = np.array(sorted(terminals))
    p_sink = sink_probabilities(G, terminals, sink_mode)
    u, v = np.nonzero(np.triu(np.isfinite(G), 1))
    cost = G[u, v]
    in_best = np.isfinite(best[u, v]) if best is not None else np.ones(len(u), bool)
    best_cost = tree_cost(G, best) if best is not None else np.inf
    width = np.full(len(u), rng.uniform(0.5, 1))

    def matrix():
        M = np.full((n, n), np.inf)
        M[u, v] = M[v, u] = width
        return M

    def select(mask):
        nonlocal u, v, cost, in_best, width
        u, v, cost, in_best, width = u[mask], v[mask], cost[mask], in_best[mask], width[mask]

    def drop_unreachable():
        """Forget the tubes cut off from the terminals. False when the terminals are split."""
        _, part = connected_components(sp.coo_matrix((width, (u, v)), shape=(n, n)), directed=False)
        if (part[terminals] != part[terminals[0]]).any():
            return False
        select(part[u] == part[terminals[0]])
        return True

    nothing = np.full((n, n), np.inf)
    if not drop_unreachable():
        return nothing
    if on_step:
        on_step(matrix(), 0)
    for step in range(K):
        sink = rng.choice(terminals, p=p_sink)
        p = pressures(n, u, v, width / cost, terminals, sink)
        flow = np.abs(p[u] - p[v]) * width / cost
        width = np.maximum(0, alpha * flow + survival(step, mu, decay) * width)
        if cost.sum() < best_cost:
            in_best[:] = True
        width *= np.where(in_best, 1 + delta, 1 - delta)
        if (width < epsilon).any():
            select(width >= epsilon)
            if not drop_unreachable():
                return nothing
        if on_step and (step + 1) % 10 == 0:
            on_step(matrix(), step + 1)

    # Widest spanning tree: a minimum spanning tree on the reversed conductivities.
    reversed_width = sp.csr_matrix((width.max() + 1 - width, (u, v)), shape=(n, n))
    kept = minimum_spanning_tree(reversed_width).tocoo()
    in_tree = np.isin(u * n + v, np.minimum(kept.row, kept.col) * n + np.maximum(kept.row, kept.col))
    select(in_tree)
    select(prune(n, u, v, terminals))
    tree = matrix()
    if polish:
        a, b = refine(G, tree, terminals)
        # An edge brought back from the cut ones gets the width of a tube carrying one unit.
        widths = np.where(np.isfinite(tree[a, b]), tree[a, b], alpha)
        tree = np.full((n, n), np.inf)
        tree[a, b] = tree[b, a] = widths
    if on_step:
        on_step(tree, K + 1)
    return tree


def _simulate(args):
    return simulate(*args)


def MS3_PO(
    G: np.ndarray,
    terminals: set[int],
    M: int = 1,
    K: int = 500,
    alpha: float = 0.15,
    mu: float = 1.0,
    delta: float = 0.2,
    epsilon: float = 1e-3,
    sink_mode: str = "weighted",
    decay: str = "ageing",
    polish: bool = True,
    rounds: int = 1,
    workers: int = 1,
    seed: int | None = None,
    step_callback=None,
) -> np.ndarray:
    """Best tree of ``rounds`` x ``M`` simulations, as a matrix of conductivities.

    Simulations of one round are independent; each round is biased by ``delta`` towards the best
    tree of the previous ones. ``M=1`` with many rounds is the algorithm of the paper.
    ``step_callback`` follows the first simulation. All ``inf`` means no tree was found.
    """
    if len(terminals) < 2:
        raise ValueError("a Steiner tree needs at least 2 terminals")
    best, best_cost = np.full_like(G, np.inf), np.inf
    workers = min(workers, M, os.cpu_count() or 1)
    pool = Pool(workers) if workers > 1 else None
    try:
        for r, round_seed in enumerate(np.random.SeedSequence(seed).spawn(rounds)):
            jobs = [
                (G, terminals, K, alpha, mu, delta, epsilon, sink_mode, decay, polish, s, best if r else None)
                for s in round_seed.spawn(M)
            ]
            if step_callback and r == 0:
                trees = [simulate(*jobs.pop(0), on_step=step_callback)]
            else:
                trees = []
            trees += pool.map(_simulate, jobs, chunksize=1) if pool else map(_simulate, jobs)
            for tree in trees:
                if (cost := tree_cost(G, tree)) < best_cost:
                    best, best_cost = tree, cost
    finally:
        if pool:
            pool.terminate()
    return best
