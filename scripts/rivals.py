"""The algorithms the solver is compared with, written plainly. Each returns (cost, proven optimal).

- ``kou``: distance-network heuristic of Kou, Markowsky and Berman (1981), from NetworkX.
- ``shortest_paths``: shortest-path heuristic of Takahashi and Matsuyama (1980), from every terminal.
- ``local_search``: the same trees improved by adding or removing one Steiner node at a time, restarted
  from randomly perturbed costs. A plain version of the multistart local searches that lead the heuristics.
- ``cutting_planes``: linear program over directed cuts (Wong, 1984), the model behind exact solvers
  such as SCIP-Jack. When its solution is integral, the tree is proven optimal.
"""

import time

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog
from scipy.sparse.csgraph import breadth_first_order, dijkstra, maximum_flow, minimum_spanning_tree


def kou(G, terminals, seconds=None, seed=0):
    import networkx as nx

    graph = nx.from_numpy_array(np.where(np.isfinite(G), G, 0))
    return nx.algorithms.approximation.steiner_tree(graph, terminals, method="kou").size("weight"), False


def sparse(G):
    return sp.csr_matrix(np.where(np.isfinite(G), G, 0))


def nodes_from(start, terminals, distance, parent):
    """Grow a tree from ``start``: join the closest missing terminal by a shortest path, repeat."""
    inside = np.zeros(len(distance), bool)
    inside[start] = True
    missing = np.array([t for t in terminals if t != start])
    closest, source = distance[start].copy(), np.full(len(distance), start)
    while len(missing):
        t = missing[np.argmin(closest[missing])]
        x, new = t, []
        while not inside[x]:
            inside[x] = True
            new.append(x)
            x = parent[source[t], x]
        for y in new:
            better = distance[y] < closest
            closest[better], source[better] = distance[y][better], y
        missing = missing[~inside[missing]]
    return inside


def spanning_cost(G, inside, is_terminal):
    """Cost of the cheapest tree on ``inside`` without its dead ends, and its nodes; inf if disconnected."""
    nodes = np.flatnonzero(inside)
    mst = minimum_spanning_tree(sparse(G[np.ix_(nodes, nodes)]))
    if mst.nnz < len(nodes) - 1:
        return np.inf, inside
    a, b, w = *mst.nonzero(), mst.data
    while True:
        degree = np.bincount(a, minlength=len(nodes)) + np.bincount(b, minlength=len(nodes))
        dead = (degree == 1) & ~is_terminal[nodes]
        keep = ~(dead[a] | dead[b])
        if keep.all():
            left = np.zeros(len(G), bool)
            left[nodes[degree > 0]] = True
            return w.sum(), left
        a, b, w = a[keep], b[keep], w[keep]


def shortest_paths(G, terminals, seconds=None, seed=0):
    is_terminal = np.isin(np.arange(len(G)), list(terminals))
    distance, parent = dijkstra(sparse(G), return_predecessors=True)
    trees = (nodes_from(t, terminals, distance, parent) for t in terminals)
    return min(spanning_cost(G, inside, is_terminal)[0] for inside in trees), False


def local_search(G, terminals, seconds=2.0, seed=0):
    end, rng = time.perf_counter() + seconds, np.random.default_rng(seed)
    is_terminal = np.isin(np.arange(len(G)), list(terminals))
    start, best = rng.permutation(list(terminals)), np.inf
    for attempt in range(10**9):
        noise = np.triu(rng.uniform(1, 1.4, G.shape)) if attempt else np.ones(G.shape)
        distance, parent = dijkstra(sparse(G * np.maximum(noise, noise.T)), return_predecessors=True)
        inside = nodes_from(start[attempt % len(start)], terminals, distance, parent)
        cost, inside = spanning_cost(G, inside, is_terminal)
        improved = True
        while improved:
            improved = False
            for x in rng.permutation(np.flatnonzero(~is_terminal)):
                if not inside[x] and np.isfinite(G[x, inside]).sum() < 2:
                    continue
                inside[x] = not inside[x]
                new_cost, new_inside = spanning_cost(G, inside, is_terminal)
                if new_cost < cost - 1e-9:
                    cost, inside, improved = new_cost, new_inside, True
                else:
                    inside[x] = not inside[x]
                if time.perf_counter() > end:
                    return min(best, cost), False
        best = min(best, cost)


def cutting_planes(G, terminals, seconds=60.0, seed=0):
    end = time.perf_counter() + seconds
    n, root = len(G), min(terminals)
    tail, head = np.nonzero(np.isfinite(G))
    into_others = head != root
    tail, head = tail[into_others], head[into_others]
    cost = G[tail, head]
    others = [t for t in terminals if t != root]
    cuts = {np.flatnonzero(head == t).tobytes() for t in others}
    while True:
        rows = [np.frombuffer(c, dtype=np.int64) for c in cuts]
        A = sp.csr_matrix(
            (-np.ones(sum(map(len, rows))), np.concatenate(rows), np.cumsum([0, *map(len, rows)])),
            shape=(len(rows), len(cost)),
        )
        lp = linprog(cost, A_ub=A, b_ub=-np.ones(len(rows)), bounds=(0, 1), method="highs")
        x, found = np.round(lp.x * 10**6).astype(np.int32), len(cuts)
        for t in others:
            # Tiny capacities keep the cuts small and vary them from one terminal to the next.
            capacity = sp.csr_matrix((x + 1, (tail, head)), shape=(n, n), dtype=np.int32)
            result = maximum_flow(capacity, root, t)
            if result.flow_value < 10**6 - 10**3:
                residual = capacity - result.flow
                residual.data[residual.data < 0] = 0
                residual.eliminate_zeros()
                reached = np.zeros(n, bool)
                reached[breadth_first_order(residual, root, return_predecessors=False)] = True
                cuts.add(np.flatnonzero(reached[tail] & ~reached[head]).tobytes())
                backwards = np.zeros(n, bool)
                backwards[breadth_first_order(residual.T.tocsr(), t, return_predecessors=False)] = True
                cuts.add(np.flatnonzero(~backwards[tail] & backwards[head]).tobytes())
        if len(cuts) == found:
            return lp.fun, bool(np.abs(lp.x - lp.x.round()).max() < 1e-5)
        if time.perf_counter() > end:
            return np.nan, False
