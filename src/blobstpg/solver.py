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
from scipy.linalg import lapack
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
from scipy.sparse.linalg import splu

from .graph import tree_cost

try:
    from . import compiled
except ImportError:  # numba is optional: the scipy path does the same work
    compiled = None

LAWS = ("linear", "power", "saturating", "log")  # how a tube widens with its flow, see ``reinforce``
DENSE_LIMIT = 300  # below this many nodes, a dense solve beats the sparse one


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


def survival(step: int, mu: float, decay: str, lifetime: float = 100) -> float:
    """Share of its conductivity a tube keeps from one step to the next, before the flow term."""
    if decay == "constant":
        return 1 - mu
    if decay == "ageing":
        return float(np.exp(-(step - 10) / lifetime)) if step > 10 else 0.5
    raise ValueError(f"unknown decay: {decay}")


def reinforce(flow: np.ndarray, law: str, gamma: float) -> np.ndarray:
    """What a tube gains from its flow Q, before ``alpha``.

    ``linear``: Q. ``power``: Q^gamma. ``saturating``: Q^gamma / (1 + Q^gamma), the sigmoid of Tero et al.;
    a tube that carries the unit of one terminal gains half the maximum. ``log``: log(1 + Q).
    """
    if law == "linear":
        return flow
    if law == "power":
        return flow**gamma
    if law == "saturating":
        return flow**gamma / (1 + flow**gamma)
    if law == "log":
        return np.log1p(flow)
    raise ValueError(f"unknown reinforcement: {law}")


def pressures(n, u, v, conductance, terminals, sink) -> np.ndarray:
    """Solve Kirchhoff's law: every terminal injects 1 and the sink, any node, takes the total.

    Only pressure differences matter, so one alive node is grounded and the system is reduced
    to the other alive nodes. The matrix does not depend on the sink. The result is shifted so that
    the sink is at 0.
    """
    degree = np.bincount(u, conductance, n) + np.bincount(v, conductance, n)
    alive = np.flatnonzero(degree)
    index = np.full(n, -1)
    index[alive] = np.arange(len(alive))
    m = len(alive) - 1
    a, b = index[u] - 1, index[v] - 1  # -1 for the grounded node
    free = (a >= 0) & (b >= 0)
    a, b, g = a[free], b[free], conductance[free]
    diagonal = (np.bincount(index[u], conductance, len(alive)) + np.bincount(index[v], conductance, len(alive)))[1:]
    inflow = np.zeros(len(alive))
    inflow[index[terminals]] = 1
    inflow[index[sink]] -= len(terminals)
    inflow = inflow[1:]
    nodes = np.arange(m)
    rows, cols = np.r_[a, b, nodes], np.r_[b, a, nodes]
    data = np.r_[-g, -g, diagonal]
    if m <= DENSE_LIMIT:
        dense = np.zeros((m, m), order="F")
        dense[rows, cols] = data
        x = lapack.dposv(dense, inflow, lower=1, overwrite_a=1, overwrite_b=1)[1]
    else:
        laplacian = sp.csc_matrix((data, (rows, cols)), shape=(m, m))
        x = splu(laplacian, permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True}).solve(inflow)
    p = np.zeros(n)
    p[alive[1:]] = x
    return p - p[sink]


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


def reachable(n, u, v, terminals):
    """Whether the terminals are in one piece, and the mask of the edges of their piece."""
    _, part = connected_components(sp.coo_matrix((np.ones(len(u)), (u, v)), shape=(n, n)), directed=False)
    return not (part[terminals] != part[terminals[0]]).any(), part[u] == part[terminals[0]]


def pick_node(n, u, v, terminals, x) -> int:
    """The node at the fraction ``x`` of the living non-terminal ones, or -1 when none is left."""
    nodes = np.setdiff1d(np.r_[u, v], terminals)
    return int(nodes[int(x * len(nodes))]) if len(nodes) else -1


def _grow_python(
    n, u, v, cost, in_best, width, terminals, sinks, elsewhere, first, alpha, mu, delta, epsilon, best_cost,
    lifetime, law, gamma, current_life,
):  # fmt: skip
    """The step loop without Numba, same contract as ``compiled.grow``."""
    decay = "ageing" if lifetime > 0 else "constant"
    for k, sink in enumerate(sinks):
        step = first + k
        if elsewhere[k] >= 0:
            node = pick_node(n, u, v, terminals, elsewhere[k])
            sink = node if node >= 0 else sink
        p = pressures(n, u, v, width / cost, terminals, sink)
        flow = np.abs(p[u] - p[v]) * width / cost
        if current_life > 0:
            flow = flow * np.exp(-step / current_life)
        flow = reinforce(flow, LAWS[law], gamma)
        width = np.maximum(0, alpha * flow + survival(step, mu, decay, lifetime) * width)
        if cost.sum() < best_cost:
            in_best[:] = True
        width *= np.where(in_best, 1 + delta, 1 - delta)
        if (width < epsilon).any():
            keep = width >= epsilon
            u, v, cost, in_best, width = u[keep], v[keep], cost[keep], in_best[keep], width[keep]
            ok, mask = reachable(n, u, v, terminals)
            if not ok:
                return u, v, cost, in_best, width, False
            u, v, cost, in_best, width = u[mask], v[mask], cost[mask], in_best[mask], width[mask]
    return u, v, cost, in_best, width, True


def simulate(
    G, terminals, K, alpha, mu, delta, epsilon, sink_mode, decay, polish, seed, best=None, lifetime=100, on_step=None,
    current_life=None, reinforcement="linear", gamma=1.0, terminal_share=1.0, width_range=(0.5, 1.0),
    distinct_widths=False,
):  # fmt: skip
    """One simulation. Returns the tree as a matrix of conductivities (``inf`` = no edge).

    ``best`` is the best tree of the previous rounds. While the living network costs more than it,
    its edges are reinforced by ``1 + delta`` and the others weakened by ``1 - delta``.
    ``on_step(matrix, step)`` is called every 10 steps and on the final tree.
    The parameters after ``on_step`` are described in ``MS3_PO``.
    The steps run in one compiled call (in chunks of 10 steps when ``on_step`` is given).
    """
    if decay not in ("ageing", "constant"):
        raise ValueError(f"unknown decay: {decay}")
    if reinforcement not in LAWS:
        raise ValueError(f"unknown reinforcement: {reinforcement}")
    if not 0 <= terminal_share <= 1:
        raise ValueError("terminal_share is a probability")
    low, high = width_range
    if not 0 < low <= high:
        raise ValueError("width_range needs 0 < low <= high")
    if current_life is not None and current_life <= 0:
        raise ValueError("current_life must be positive, or None for a constant current")
    n = len(G)
    rng = np.random.default_rng(seed)
    terminals = np.array(sorted(terminals))
    p_sink = sink_probabilities(G, terminals, sink_mode)
    u, v = np.nonzero(np.isfinite(G))
    u, v = u[u < v], v[u < v]
    cost = G[u, v]
    in_best = np.isfinite(best[u, v]) if best is not None else np.ones(len(u), bool)
    best_cost = tree_cost(G, best) if best is not None else np.inf
    width = rng.uniform(low, high, len(u)) if distinct_widths else np.full(len(u), rng.uniform(low, high))
    cumulated = p_sink.cumsum()  # the same draws as K calls to rng.choice(terminals, p=p_sink)
    sinks = terminals[(cumulated / cumulated[-1]).searchsorted(rng.random(K), side="right")]
    elsewhere = np.full(K, -1.0)  # where the sink goes when it is not a terminal; nothing drawn by default
    if terminal_share < 1:
        away = rng.random(K) >= terminal_share
        elsewhere[away] = rng.random(away.sum())

    def matrix(u, v, width):
        M = np.full((n, n), np.inf)
        M[u, v] = M[v, u] = width
        return M

    ok, mask = reachable(n, u, v, terminals)
    if not ok:
        return np.full((n, n), np.inf)
    u, v, cost, in_best, width = u[mask], v[mask], cost[mask], in_best[mask], width[mask]
    if on_step:
        on_step(matrix(u, v, width), 0)
    grow = compiled.grow if compiled is not None else _grow_python
    chunk = 10 if on_step else max(K, 1)
    ages = float(lifetime) if decay == "ageing" else 0.0
    for first in range(0, K, chunk):
        part, away = sinks[first : first + chunk], elsewhere[first : first + chunk]
        u, v, cost, in_best, width, ok = grow(
            n, u, v, cost, in_best, width, terminals, part, away, first, alpha, mu, delta, epsilon, best_cost,
            ages, LAWS.index(reinforcement), float(gamma), float(current_life or 0),
        )  # fmt: skip
        if not ok:
            return np.full((n, n), np.inf)
        if on_step and (first + len(part)) % 10 == 0:
            on_step(matrix(u, v, width), first + len(part))

    # Widest spanning tree: a minimum spanning tree on the reversed conductivities.
    reversed_width = sp.csr_matrix((width.max() + 1 - width, (u, v)), shape=(n, n))
    kept = minimum_spanning_tree(reversed_width).tocoo()
    in_tree = np.isin(u * n + v, np.minimum(kept.row, kept.col) * n + np.maximum(kept.row, kept.col))
    u, v, width = u[in_tree], v[in_tree], width[in_tree]
    keep = prune(n, u, v, terminals)
    u, v, width = u[keep], v[keep], width[keep]
    tree = matrix(u, v, width)
    if polish:
        a, b = refine(G, tree, terminals)
        # An edge brought back from the cut ones gets the width of a tube carrying one unit.
        widths = np.where(np.isfinite(tree[a, b]), tree[a, b], alpha)
        tree = np.full((n, n), np.inf)
        tree[a, b] = tree[b, a] = widths
    if on_step:
        on_step(tree, K + 1)
    return tree


def _best_of(batch):
    """Cheapest tree of a batch of simulations and its cost, the first one if several are equal."""
    before, seeds, after, options = batch
    best, best_cost = None, np.inf
    for seed in seeds:
        tree = simulate(*before, seed, *after, **options)
        if best is None or tree_cost(before[0], tree) < best_cost:
            best, best_cost = tree, tree_cost(before[0], tree)
    return best, best_cost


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
    lifetime: float = 100,
    polish: bool = True,
    rounds: int = 1,
    workers: int = 1,
    seed: int | None = None,
    step_callback=None,
    current_life: float | None = None,
    reinforcement: str = "linear",
    gamma: float = 1.0,
    terminal_share: float = 1.0,
    width_range: tuple[float, float] = (0.5, 1.0),
    distinct_widths: bool = False,
) -> np.ndarray:
    """Best tree of ``rounds`` x ``M`` simulations, as a matrix of conductivities.

    Simulations of one round are independent; each round is biased by ``delta`` towards the best
    tree of the previous ones. ``M=1`` with many rounds is the algorithm of the paper.
    ``lifetime`` sets how fast the ageing decay speeds up: the share kept is ``exp(-(step - 10) / lifetime)``.
    ``current_life``: each terminal injects ``exp(-step / current_life)`` instead of 1.
    ``reinforcement`` and ``gamma``: how a tube widens with its flow, see ``reinforce``.
    ``terminal_share``: probability that the sink is a terminal, drawn with ``sink_mode``. Otherwise it is any
    other living node, all equally likely; ``len(terminals) / len(G)`` is a sink uniform over all nodes.
    ``width_range``: bounds of the random starting width, one for all tubes, or one each with ``distinct_widths``.
    ``step_callback`` follows the first simulation. All ``inf`` means no tree was found.
    """
    if len(terminals) < 2:
        raise ValueError("a Steiner tree needs at least 2 terminals")
    best, best_cost = np.full_like(G, np.inf), np.inf
    workers = min(workers, M, os.cpu_count() or 1)
    pool = Pool(workers) if workers > 1 else None
    try:
        for r, round_seed in enumerate(np.random.SeedSequence(seed).spawn(rounds)):
            before = (G, terminals, K, alpha, mu, delta, epsilon, sink_mode, decay, polish)
            after = (best if r else None, lifetime)
            options = dict(
                current_life=current_life, reinforcement=reinforcement, gamma=gamma,
                terminal_share=terminal_share, width_range=width_range, distinct_widths=distinct_widths,
            )  # fmt: skip
            seeds = round_seed.spawn(M)
            found = []
            if step_callback and r == 0:
                tree = simulate(*before, seeds.pop(0), *after, on_step=step_callback, **options)
                found.append((tree, tree_cost(G, tree)))
            size = -(-len(seeds) // (4 * workers)) or 1  # few batches: each one carries whole matrices
            batches = [(before, seeds[i : i + size], after, options) for i in range(0, len(seeds), size)]
            found += pool.map(_best_of, batches, chunksize=1) if pool else map(_best_of, batches)
            for tree, cost in found:
                if cost < best_cost:
                    best, best_cost = tree, cost
    finally:
        if pool:
            pool.terminate()
    return best
