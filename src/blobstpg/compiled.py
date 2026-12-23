"""The step loop of MS3-PO, compiled with Numba: no Python runs between two steps.

Pressures: a plan orders the nodes of an edge set once (minimum degree, while the remaining core stays
sparse) and stores the slot of every entry of the reduced matrix. Each step reuses it: the Laplacian
values go to their slots, the sparse nodes are eliminated in that order, the dense core left is solved
by a Cholesky factor, and the eliminated nodes are recovered in reverse order. The grounded node is never
in the plan. Edges that disappear keep their slots with conductance 0; the plan is rebuilt once 20 % of
its edges are gone.
"""

import numpy as np
from numba import njit

REPLAN = 0.8  # rebuild the plan when this share of its edges is left
CG_TOL = 1e-12  # relative residual at which conjugate gradient stops
CG_MAX = 200  # iterations allowed before the plan takes over for that step
CG_START = 100  # first guess of the iterations, then the last count


@njit(cache=True)
def build_plan(n, u, v, ground):
    """Order the nodes (renumbered 0..M-1, the grounded one left out) and the slots of the matrix.

    Returns the renumbering, the elimination order, the core left, the slot of each entry (-1 if
    absent), the later neighbours of each eliminated node, the ends of each edge, and work arrays.
    """
    used = np.zeros(n, np.bool_)
    for i in range(len(u)):
        used[u[i]] = True
        used[v[i]] = True
    used[ground] = False
    nodes = np.flatnonzero(used)
    M = len(nodes)
    pos = np.full(n, -1, np.int64)
    for i in range(M):
        pos[nodes[i]] = i
    ea = np.full(len(u), -1, np.int64)
    eb = np.full(len(u), -1, np.int64)
    adj = np.zeros((M, M), np.bool_)
    for e in range(len(u)):
        ea[e], eb[e] = pos[u[e]], pos[v[e]]
        if ea[e] >= 0 and eb[e] >= 0:
            adj[ea[e], eb[e]] = True
            adj[eb[e], ea[e]] = True

    alive = np.ones(M, np.bool_)
    deg = np.zeros(M, np.int64)
    for i in range(M):
        deg[i] = np.sum(adj[i])
    order = np.empty(M, np.int64)
    s = 0
    while s < M:
        x = -1
        for i in range(M):
            if alive[i] and (x < 0 or deg[i] < deg[x]):
                x = i
        if 3 * deg[x] > M - s:  # the core left is about as dense as it is large: stop ordering
            break
        order[s] = x
        s += 1
        alive[x] = False
        nbrs = np.flatnonzero(adj[x] & alive)
        for a in nbrs:
            deg[a] -= 1  # x leaves
        for a in nbrs:
            for b in nbrs:
                if a < b and not adj[a, b]:  # a fill edge: both ends gain one neighbour
                    adj[a, b] = adj[b, a] = True
                    deg[a] += 1
                    deg[b] += 1
    order = order[:s].copy()
    core = np.flatnonzero(alive)

    rank = np.full(M, M, np.int64)
    for k in range(s):
        rank[order[k]] = k
    slot = np.full((M, M), -1, np.int64)
    nslot = 0
    for i in range(M):  # one slot per pair: the matrix is symmetric
        for j in range(i, M):
            if i == j or adj[i, j]:
                slot[i, j] = slot[j, i] = nslot
                nslot += 1
    later = np.zeros((M, M), np.int64)
    later_n = np.zeros(M, np.int64)
    for k in range(s):
        x = order[k]
        for i in range(M):
            if adj[x, i] and rank[i] > rank[x]:
                later[x, later_n[x]] = i
                later_n[x] += 1
    c = len(core)
    core_slot = np.full(c * c, nslot, np.int64)  # nslot: the extra zero of ``val``
    for a in range(c):
        for b in range(c):
            if slot[core[a], core[b]] >= 0:
                core_slot[a * c + b] = slot[core[a], core[b]]
    return (
        nodes,
        pos,
        order,
        core,
        slot,
        later,
        later_n,
        ea,
        eb,
        np.zeros(nslot + 1),
        np.zeros(M),
        np.zeros(M),
        core_slot,
    )


@njit(cache=True)
def solve_pressures(plan, ids, g, terminals, sink):
    """Potentials with ``p[terminals[0]] = 0`` for the injections of the model.

    ``ids[i]`` is the plan edge of the current edge i, whose conductance is ``g[i]``. Each terminal but
    the sink injects 1, the sink takes the total. A node without tubes gets the trivial equation p = 0.
    """
    nodes, pos, order, core, slot, later, later_n, ea, eb, val, rhs, pr, core_slot = plan
    n = len(pos)
    val[:] = 0.0
    for i in range(len(ids)):
        a, b = ea[ids[i]], eb[ids[i]]
        if a >= 0:
            val[slot[a, a]] += g[i]
        if b >= 0:
            val[slot[b, b]] += g[i]
        if a >= 0 and b >= 0:
            val[slot[a, b]] -= g[i]
    rhs[:] = 0.0
    for t in terminals:
        if pos[t] >= 0:
            rhs[pos[t]] = 1.0
    if pos[sink] >= 0:
        rhs[pos[sink]] = 1.0 - len(terminals)
    for x in range(len(nodes)):
        if val[slot[x, x]] == 0.0:
            val[slot[x, x]] = 1.0
            rhs[x] = 0.0

    for k in range(len(order)):
        x = order[k]
        pivot = val[slot[x, x]]
        for ii in range(later_n[x]):
            i = later[x, ii]
            m = val[slot[i, x]] / pivot
            rhs[i] -= m * rhs[x]
            for jj in range(later_n[x]):
                j = later[x, jj]
                if j >= i:  # the upper triangle only
                    val[slot[i, j]] -= m * val[slot[x, j]]

    c = len(core)
    if c > 0:
        L = np.linalg.cholesky(val[core_slot].reshape((c, c)))
        for a in range(c):
            pr[core[a]] = rhs[core[a]]
        for a in range(c):
            for b in range(a):
                pr[core[a]] -= L[a, b] * pr[core[b]]
            pr[core[a]] /= L[a, a]
        for a in range(c - 1, -1, -1):
            for b in range(a + 1, c):
                pr[core[a]] -= L[b, a] * pr[core[b]]
            pr[core[a]] /= L[a, a]
    for k in range(len(order) - 1, -1, -1):
        x = order[k]
        acc = rhs[x]
        for ii in range(later_n[x]):
            i = later[x, ii]
            acc -= val[slot[x, i]] * pr[i]
        pr[x] = acc / val[slot[x, x]]

    p = np.zeros(n)
    for x in range(len(nodes)):
        p[nodes[x]] = pr[x]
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
def _laplacian(u, v, g, q, Aq, ground):
    """``Aq = L q`` restricted to the nodes but the grounded one (its row is zero)."""
    Aq[:] = 0.0
    for e in range(len(u)):
        f = g[e] * (q[u[e]] - q[v[e]])
        Aq[u[e]] += f
        Aq[v[e]] -= f
    Aq[ground] = 0.0


@njit(cache=True)
def cg_solve(u, v, g, terminals, sink, ground, x, work, maxit):
    """Pressures by Jacobi-preconditioned conjugate gradient, same injections as ``solve_pressures``.

    Returns (converged, iterations). ``work`` holds six node-sized arrays reused between steps.
    """
    d, b, r, z, q, Aq = work
    d[:] = 0.0
    for e in range(len(u)):
        d[u[e]] += g[e]
        d[v[e]] += g[e]
    b[:] = 0.0
    for t in terminals:
        if d[t] > 0:
            b[t] = 1.0
    if d[sink] > 0:
        b[sink] = 1.0 - len(terminals)
    b[ground] = 0.0
    for i in range(len(d)):
        if d[i] == 0:  # no tube: the trivial equation p = 0, b is 0 there
            d[i] = 1.0
    x[:] = 0.0
    r[:] = b
    nb = np.sqrt(b @ b)
    z[:] = r / d
    q[:] = z
    rz = r @ z
    for it in range(maxit):
        if np.sqrt(r @ r) <= CG_TOL * nb:
            return True, it
        _laplacian(u, v, g, q, Aq, ground)
        a = rz / (q @ Aq)
        for i in range(len(x)):
            x[i] += a * q[i]
            r[i] -= a * Aq[i]
        z[:] = r / d
        rz_new = r @ z
        beta = rz_new / rz
        for i in range(len(q)):
            q[i] = z[i] + beta * q[i]
        rz = rz_new
    return bool(np.sqrt(r @ r) <= CG_TOL * nb), maxit


@njit(cache=True)
def grow(n, u, v, cost, in_best, width, terminals, sinks, first, alpha, mu, delta, epsilon, best_cost, lifetime):
    """One step per sink, numbered from ``first``. False in the last slot when the terminals split.

    ``lifetime`` is that of the ageing decay, or 0 for the constant decay ``mu``.
    """
    ground = terminals[0]
    plan = build_plan(n, u, v, ground)
    plan_edges = len(u)
    ids = np.arange(len(u))
    work = (np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n))
    p_cg = np.zeros(n)
    iters = CG_START
    for k in range(len(sinks)):
        step = first + k
        if len(u) < REPLAN * plan_edges:
            plan = build_plan(n, u, v, ground)
            plan_edges = len(u)
            ids = np.arange(len(u))
        g = width / cost
        # CG costs about 3 operations per edge and 5 per node, per iteration; the plan a Cholesky of its core
        core = len(plan[3])
        converged = False
        if iters * (3 * len(u) + 5 * n) < core**3 / 3:
            converged, iters = cg_solve(u, v, g, terminals, sinks[k], ground, p_cg, work, CG_MAX)
        if converged:
            p = p_cg
        else:
            p = solve_pressures(plan, ids, g, terminals, sinks[k])
        flow = np.abs(p[u] - p[v]) * g
        if lifetime > 0:
            survival = np.exp(-(step - 10) / lifetime) if step > 10 else 0.5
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
            ids = ids[keep]
            ok, mask = reachable(n, u, v, terminals)
            if not ok:
                return u, v, cost, in_best, width, False
            u, v, cost, in_best, width = u[mask], v[mask], cost[mask], in_best[mask], width[mask]
            ids = ids[mask]
    return u, v, cost, in_best, width, True
