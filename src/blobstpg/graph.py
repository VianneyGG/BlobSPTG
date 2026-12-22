"""Graphs are dense cost matrices: ``G[u, v]`` is the edge cost, ``np.inf`` means no edge."""

from pathlib import Path

import numpy as np


def adjacency(n: int, edges) -> np.ndarray:
    """Cost matrix from ``(u, v, cost)`` triples with 0-based nodes."""
    G = np.full((n, n), np.inf)
    for u, v, cost in edges:
        G[u, v] = G[v, u] = cost
    return G


def load_stein(path) -> tuple[np.ndarray, set[int]]:
    """Read an OR-Library ``stein*.txt`` file: cost matrix and 0-based terminals."""
    numbers = [int(x) for x in Path(path).read_text().split()]
    n, m = numbers[:2]
    edges = np.array(numbers[2 : 2 + 3 * m]).reshape(m, 3) - [1, 1, 0]
    count, *terminals = numbers[2 + 3 * m :]
    if len(terminals) != count:
        raise ValueError(f"{path}: expected {count} terminals, found {len(terminals)}")
    return adjacency(n, edges), {t - 1 for t in terminals}


def tree_cost(G: np.ndarray, tree: np.ndarray) -> float:
    """Total cost of the edges present (finite) in ``tree``; ``inf`` when it has none."""
    used = np.isfinite(tree) & np.isfinite(G)
    return float(G[used].sum() / 2) if used.any() else float("inf")
