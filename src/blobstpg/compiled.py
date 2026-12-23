"""The step loop of MS3-PO, compiled with Numba: no Python runs between two steps.

Pressures: nodes of degree 1 and 2 are eliminated one by one (a dead end, or two tubes in series
replaced by one equivalent tube, the injections moving with them). The core left is solved densely,
then the eliminated nodes are recovered in reverse order. The grounded node is never eliminated.
"""

import numpy as np
from numba import njit


@njit(cache=True)
def solve_pressures(n, u, v, conductance, terminals, sink):
    """Each terminal but the sink injects 1, the sink takes the total, terminals[0] is at 0."""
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
    stack = np.empty(3 * n + 1, np.int64)
    top = 0
    for x in range(n):
        if 1 <= deg[x] <= 2:
            stack[top] = x
            top += 1
    rec_node = np.empty(n, np.int64)
    rec_a = np.empty(n, np.int64)
    rec_c = np.empty(n, np.int64)
    rec_g1 = np.empty(n)
    rec_g2 = np.empty(n)
    rec_inj = np.empty(n)
    count = 0
    while top > 0:
        top -= 1
        x = stack[top]
        if eliminated[x] or x == ground or not 1 <= deg[x] <= 2:
            continue
        a, c = -1, -1
        for j in range(n):
            if W[x, j] > 0:
                if a < 0:
                    a = j
                else:
                    c = j
        rec_node[count], rec_a[count], rec_c[count] = x, a, c
        rec_inj[count] = b[x]
        rec_g1[count] = W[x, a]
        W[x, a] = W[a, x] = 0.0
        deg[a] -= 1
        if c < 0:
            rec_g2[count] = 0.0
            b[a] += b[x]
        else:
            g1, g2 = rec_g1[count], W[x, c]
            rec_g2[count] = g2
            total = g1 + g2
            b[a] += g1 * b[x] / total
            b[c] += g2 * b[x] / total
            W[x, c] = W[c, x] = 0.0
            deg[c] -= 1
            e = g1 * g2 / total
            if W[a, c] > 0:
                W[a, c] += e
                W[c, a] += e
            else:
                W[a, c] = W[c, a] = e
                deg[a] += 1
                deg[c] += 1
            stack[top] = c
            top += 1
        stack[top] = a
        top += 1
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
        x, a, c = rec_node[r], rec_a[r], rec_c[r]
        if c < 0:
            p[x] = p[a] + rec_inj[r] / rec_g1[r]
        else:
            g1, g2 = rec_g1[r], rec_g2[r]
            p[x] = (rec_inj[r] + g1 * p[a] + g2 * p[c]) / (g1 + g2)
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
