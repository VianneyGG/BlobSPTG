"""Generated graphs for the night run. None of them comes from the OR-Library."""

import numpy as np


def random_graph(n, m, t, seed):
    """Like the OR-Library: a random tree plus random edges, whole costs from 1 to 10."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    edges = {tuple(sorted((int(order[i]), int(order[rng.integers(i)])))) for i in range(1, n)}
    while len(edges) < m:
        a, b = rng.integers(n, size=2)
        if a != b:
            edges.add((int(min(a, b)), int(max(a, b))))
    G = np.full((n, n), np.inf)
    for a, b in sorted(edges):
        G[a, b] = G[b, a] = rng.integers(1, 11)
    return G, {int(x) for x in rng.choice(n, t, replace=False)}


def board(rows, share, t, seed):
    """Like the playground: nudged grid points linked to their eight neighbours."""
    rng = np.random.default_rng(seed)
    cols = round(rows * 1.3)
    while True:
        r, c = np.nonzero(rng.random((rows, cols)) < share)
        xy = np.c_[c, r] + 0.44 * (rng.random((len(r), 2)) - 0.5)
        near = np.maximum(abs(r[:, None] - r), abs(c[:, None] - c)) == 1
        G = np.where(near, np.linalg.norm(xy[:, None] - xy[None], axis=2), np.inf)
        group, stack = {0}, [0]
        while stack:
            for j in np.flatnonzero(near[stack.pop()]):
                if int(j) not in group:
                    group.add(int(j))
                    stack.append(int(j))
        if len(group) > 0.7 * len(r):
            return G, {int(x) for x in rng.choice(sorted(group), t, replace=False)}


SPEED = {
    "sparse100": random_graph(100, 200, 25, 1),
    "sparse500": random_graph(500, 1000, 125, 2),
    "medium500": random_graph(500, 2500, 60, 3),
    "dense500": random_graph(500, 12500, 100, 4),
    "board10": board(10, 0.75, 6, 5),
    "board24": board(24, 0.75, 10, 6),
}
