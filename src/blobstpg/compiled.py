"""The step loop of MS3-PO, compiled with Numba: no Python runs between two steps.

Pressures: nodes of degree 1 and 2 are eliminated one by one (a dead end, or two tubes in series
replaced by one equivalent tube, the injections moving with them). The core left is solved densely,
then the eliminated nodes are recovered in reverse order. The grounded node is never eliminated.
"""

import numpy as np
from numba import njit


MAX_DEGREE = 3  # nodes with at most this many tubes are eliminated: dead ends, chains and stars


@njit(cache=True)
def solve_pressures(n, u, v, conductance, terminals, sink):
    """Each terminal but the sink injects 1, the sink takes the total, terminals[0] is at 0.

    Eliminating a node x with tubes g_i to its neighbours i (total G) gives p_x = (b_x + sum g_i p_i) / G,
    and adds to the neighbours a tube g_i g_j / G between each pair and an injection g_i b_x / G.
    """
    ground = terminals[0]
    W = np.zeros((n, n))
    deg = np.zeros(n, np.int64)
    b = np.zeros(n)
    for i in range(len(u)):
        W[u[i], v[i]] = conductance[i]
        W[v[i], u[i]] = conductance[i]
        deg[u[i]] += 1
        deg[v[i]] += 1
    for t in terminals:
        b[t] = 1.0
    b[sink] = 1.0 - len(terminals)

    eliminated = np.zeros(n, np.bool_)
    stack = np.empty((MAX_DEGREE + 1) * n + 1, np.int64)
    top = 0
    for x in range(n):
        if 1 <= deg[x] <= MAX_DEGREE:
            stack[top] = x
            top += 1
    rec_node = np.empty(n, np.int64)
    rec_inj = np.empty(n)
    rec_total = np.empty(n)
    rec_nb = np.empty((n, MAX_DEGREE), np.int64)
    rec_g = np.empty((n, MAX_DEGREE))
    rec_deg = np.empty(n, np.int64)
    count = 0
    while top > 0:
        top -= 1
        x = stack[top]
        if eliminated[x] or x == ground or not 1 <= deg[x] <= MAX_DEGREE:
            continue
        r, k, total = count, 0, 0.0
        for j in range(n):
            if W[x, j] > 0:
                rec_nb[r, k] = j
                rec_g[r, k] = W[x, j]
                total += W[x, j]
                k += 1
        rec_node[r], rec_inj[r], rec_total[r], rec_deg[r] = x, b[x], total, k
        for i in range(k):
            a = rec_nb[r, i]
            b[a] += rec_g[r, i] * b[x] / total
            W[x, a] = W[a, x] = 0.0
            deg[a] -= 1
            stack[top] = a
            top += 1
        for i in range(k):
            for j in range(i + 1, k):
                a, c = rec_nb[r, i], rec_nb[r, j]
                e = rec_g[r, i] * rec_g[r, j] / total
                if W[a, c] > 0:
                    W[a, c] += e
                    W[c, a] += e
                else:
                    W[a, c] = W[c, a] = e
                    deg[a] += 1
                    deg[c] += 1
        deg[x] = 0
        eliminated[x] = True
        count += 1

    index = np.full(n, -1, np.int64)
    size = 0
    for x in range(n):
        if not eliminated[x] and x != ground and deg[x] > 0:
            index[x] = size
            size += 1
    p = np.zeros(n)
    if size > 0:
        A = np.zeros((size, size))
        rhs = np.zeros(size)
        for x in range(n):
            i = index[x]
            if i < 0:
                continue
            rhs[i] = b[x]
            for j in range(n):
                if W[x, j] > 0:
                    A[i, i] += W[x, j]
                    if index[j] >= 0:
                        A[i, index[j]] = -W[x, j]
        core = np.linalg.solve(A, rhs)
        for x in range(n):
            if index[x] >= 0:
                p[x] = core[index[x]]
    for r in range(count - 1, -1, -1):
        s = rec_inj[r]
        for i in range(rec_deg[r]):
            s += rec_g[r, i] * p[rec_nb[r, i]]
        p[rec_node[r]] = s / rec_total[r]
    return p


@njit(cache=True)
def _find(parent, x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


@njit(cache=True)
def reachable(n, u, v, terminals):
    """Whether the terminals are in one piece, and the mask of the edges of their piece."""
    parent = np.arange(n)
    for i in range(len(u)):
        parent[_find(parent, u[i])] = _find(parent, v[i])
    root = _find(parent, terminals[0])
    ok = True
    for t in terminals:
        ok = ok and _find(parent, t) == root
    mask = np.zeros(len(u), np.bool_)
    for i in range(len(u)):
        mask[i] = _find(parent, u[i]) == root
    return ok, mask


@njit(cache=True)
def grow(n, u, v, cost, in_best, width, terminals, sinks, first, alpha, mu, delta, epsilon, best_cost, ageing):
    """One step per sink, numbered from ``first``. False in the last slot when the terminals split."""
    for k in range(len(sinks)):
        step = first + k
        g = width / cost
        p = solve_pressures(n, u, v, g, terminals, sinks[k])
        flow = np.abs(p[u] - p[v]) * g
        if ageing:
            survival = np.exp(-(step - 10) / 100) if step > 10 else 0.5
        else:
            survival = 1 - mu
        width = alpha * flow + survival * width
        for i in range(len(width)):
            width[i] = max(width[i], 0.0)
        if cost.sum() < best_cost:
            in_best[:] = True
        for i in range(len(width)):
            width[i] *= (1 + delta) if in_best[i] else (1 - delta)
        if (width < epsilon).any():
            keep = width >= epsilon
            u, v, cost, in_best, width = u[keep], v[keep], cost[keep], in_best[keep], width[keep]
            ok, mask = reachable(n, u, v, terminals)
            if not ok:
                return u, v, cost, in_best, width, False
            u, v, cost, in_best, width = u[mask], v[mask], cost[mask], in_best[mask], width[mask]
    return u, v, cost, in_best, width, True
