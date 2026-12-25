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
CG_START = 50  # first guess of the iterations, then the last count
CG_COST = 2.5  # how much faster an operation of Cholesky is than one of the iterations, measured


@njit(cache=True)
def build_plan(n, u, v, ground):
    """Order the nodes (renumbered 0..M-1, the grounded one left out) and lay out the reduced matrix.

    Its values are one flat array: for each eliminated node its diagonal then its later neighbours, then
    the dense core, then one spare cell for what is not stored. Returns the nodes, their numbers, the
    elimination order, the start of each row, the neighbours of each row, the core, where the core
    starts, the cells changed by each edge (two diagonals and the pair), the cells changed by each
    elimination in the order the loop meets them, and work arrays.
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
    adj = np.zeros((M, M), np.uint8)
    deg = np.zeros(M, np.int64)
    for e in range(len(u)):
        a, b = pos[u[e]], pos[v[e]]
        if a >= 0 and b >= 0:
            adj[a, b] = adj[b, a] = 1
            deg[a] += 1
            deg[b] += 1

    left = np.arange(M)  # the nodes not eliminated yet
    order = np.empty(M, np.int64)
    start = np.zeros(M + 1, np.int64)
    later = np.empty(M * M // 2 + M, np.int64)  # aligned with the values: the diagonal cell holds the node
    s = 0
    while s < M:
        at = 0
        for i in range(1, M - s):
            if deg[left[i]] < deg[left[at]]:
                at = i
        x = left[at]
        if 3 * deg[x] > M - s:  # the core left is about as dense as it is large: stop ordering
            break
        for i in range(at, M - s - 1):  # keep them sorted: ties go to the lowest number
            left[i] = left[i + 1]
        order[s] = x
        first = start[s]
        later[first] = x
        end = first + 1
        for i in range(M - s - 1):
            if adj[x, left[i]]:
                later[end] = left[i]
                end += 1
        s += 1
        start[s] = end
        for ii in range(first + 1, end):
            a = later[ii]
            deg[a] -= 1  # x leaves
            for jj in range(ii + 1, end):
                b = later[jj]
                if not adj[a, b]:  # a fill edge: both ends gain one neighbour
                    adj[a, b] = adj[b, a] = 1
                    deg[a] += 1
                    deg[b] += 1
    core = left[: M - s].copy()
    c, dense = len(core), start[s]
    spare = dense + c * c

    slot = np.empty((M, M), np.int32)  # only the cells in use are ever written or read
    updates = 0
    for k in range(s):
        x = order[k]
        row = start[k + 1] - start[k] - 1
        updates += row * (row + 1) // 2
        for ii in range(start[k], start[k + 1]):
            slot[x, later[ii]] = slot[later[ii], x] = ii
    for a in range(c):
        for b in range(a, c):  # the lower triangle, the one Cholesky reads
            slot[core[a], core[b]] = slot[core[b], core[a]] = dense + b * c + a
    target = np.empty(updates, np.int32)
    t = 0
    for k in range(s):
        for ii in range(start[k] + 1, start[k + 1]):
            for jj in range(ii, start[k + 1]):
                target[t] = slot[later[ii], later[jj]]
                t += 1
    cells = np.full((len(u), 3), spare, np.int32)
    for e in range(len(u)):
        a, b = pos[u[e]], pos[v[e]]
        if a >= 0:
            cells[e, 0] = slot[a, a]
        if b >= 0:
            cells[e, 1] = slot[b, b]
        if a >= 0 and b >= 0:
            cells[e, 2] = slot[a, b]
    diagonal = np.empty(M, np.int64)
    for x in range(M):
        diagonal[x] = slot[x, x]
    return (
        nodes,
        pos,
        order[:s].copy(),
        core,
        start[: s + 1].copy(),
        later[:dense].copy(),
        cells,
        target,
        diagonal,
        np.zeros(spare + 1),
        np.zeros(M),
        np.zeros(M),
    )


@njit(cache=True)
def solve_pressures(plan, ids, g, terminals, sink):
    """Potentials with ``p[terminals[0]] = 0`` for the injections of the model.

    ``ids[i]`` is the plan edge of the current edge i, whose conductance is ``g[i]``. Each terminal
    injects 1 and the sink, any node, takes the total. A node without tubes gets the trivial equation p = 0.
    """
    nodes, pos, order, core, start, later, cells, target, diagonal, val, rhs, pr = plan
    val[:] = 0.0
    for i in range(len(ids)):
        e = ids[i]
        val[cells[e, 0]] += g[i]
        val[cells[e, 1]] += g[i]
        val[cells[e, 2]] -= g[i]
    rhs[:] = 0.0
    for t in terminals:
        if pos[t] >= 0:
            rhs[pos[t]] = 1.0
    if pos[sink] >= 0:
        rhs[pos[sink]] -= len(terminals)
    for x in range(len(nodes)):
        if val[diagonal[x]] == 0.0:
            val[diagonal[x]] = 1.0
            rhs[x] = 0.0

    t = 0
    for k in range(len(order)):
        first, end = start[k], start[k + 1]
        scaled = rhs[order[k]]
        for ii in range(first + 1, end):
            m = val[ii] / val[first]
            rhs[later[ii]] -= m * scaled
            for jj in range(ii, end):
                val[target[t]] -= m * val[jj]
                t += 1

    c = len(core)
    if c > 0:
        dense = start[len(order)]
        L = np.linalg.cholesky(val[dense : dense + c * c].reshape((c, c)))
        y = rhs[core]
        for a in range(c):
            for b in range(a):
                y[a] -= L[a, b] * y[b]
            y[a] /= L[a, a]
        for a in range(c - 1, -1, -1):
            y[a] /= L[a, a]
            for b in range(a):  # along the row: contiguous
                y[b] -= L[a, b] * y[a]
        for a in range(c):
            pr[core[a]] = y[a]
    for k in range(len(order) - 1, -1, -1):
        acc = rhs[order[k]]
        for ii in range(start[k] + 1, start[k + 1]):
            acc -= val[ii] * pr[later[ii]]
        pr[order[k]] = acc / val[start[k]]

    p = np.zeros(len(pos))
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
    used = np.zeros(n, np.bool_)
    for i in range(len(u)):
        used[u[i]] = True
        used[v[i]] = True
    links = np.sum(used) - 1  # what it takes to join them all
    for i in range(len(u)):
        a, b = _find(parent, u[i]), _find(parent, v[i])
        if a != b:
            parent[a] = b
            links -= 1
            if links == 0:
                break
    root = _find(parent, terminals[0])
    ok = True
    for t in terminals:
        ok = ok and _find(parent, t) == root
    mask = np.ones(len(u), np.bool_)
    if ok and links == 0:
        return ok, mask
    for i in range(len(u)):
        mask[i] = _find(parent, u[i]) == root
    return ok, mask


@njit(cache=True)
def cg_solve(u, v, g, terminals, sink, ground, x, work, maxit):
    """Pressures by conjugate gradient, same injections as ``solve_pressures``.

    The matrix is scaled to a unit diagonal, I + L + L', and preconditioned by (I + L)(I + L')
    (symmetric Gauss-Seidel). With Eisenstat's trick an iteration costs the same as without it: one
    sweep up the edges, one down. This needs ``u < v`` and the edges sorted by ``u``.
    Returns (converged, iterations). ``work`` holds five node-sized arrays and one of edge size.
    """
    scale, r, q, t, Bq, a = work
    n, m = len(x), len(u)
    scale[:] = 0.0
    for e in range(m):
        scale[u[e]] += g[e]
        scale[v[e]] += g[e]
    r[:] = 0.0
    for i in terminals:
        if scale[i] > 0:
            r[i] = 1.0
    if scale[sink] > 0:
        r[sink] -= len(terminals)
    r[ground] = 0.0
    for i in range(n):  # no tube: the trivial equation p = 0, r is 0 there
        scale[i] = 1 / np.sqrt(scale[i]) if scale[i] > 0 else 1.0
        r[i] *= scale[i]
    for e in range(m):
        a[e] = 0.0 if u[e] == ground or v[e] == ground else g[e] * scale[u[e]] * scale[v[e]]
    for e in range(m):  # r = (I + L)^-1 r
        r[v[e]] += a[e] * r[u[e]]
    x[:] = 0.0
    q[:] = r
    rr = r @ r
    goal = CG_TOL**2 * rr
    it = 0
    while rr > goal and it < maxit:
        t[:] = q
        for e in range(m - 1, -1, -1):  # t = (I + L')^-1 q
            t[u[e]] += a[e] * t[v[e]]
        for i in range(n):
            Bq[i] = q[i] - t[i]
        for e in range(m):
            Bq[v[e]] += a[e] * Bq[u[e]]
        for i in range(n):
            Bq[i] += t[i]
        step = rr / (q @ Bq)
        for i in range(n):
            x[i] += step * q[i]
            r[i] -= step * Bq[i]
        rr_new = r @ r
        beta = rr_new / rr
        for i in range(n):
            q[i] = r[i] + beta * q[i]
        rr = rr_new
        it += 1
    for e in range(m - 1, -1, -1):
        x[u[e]] += a[e] * x[v[e]]
    for i in range(n):
        x[i] *= scale[i]
    return rr <= goal, it


@njit(cache=True)
def pick_node(n, u, v, terminals, x):
    """The node at the fraction ``x`` of the living non-terminal ones, or -1 when none is left."""
    free = np.zeros(n, np.bool_)
    for i in range(len(u)):
        free[u[i]] = True
        free[v[i]] = True
    free[terminals] = False
    nodes = np.flatnonzero(free)
    return nodes[int(x * len(nodes))] if len(nodes) else -1


@njit(cache=True)
def grow(
    n, u, v, cost, in_best, width, terminals, sinks, elsewhere, first, alpha, mu, delta, epsilon, best_cost,
    lifetime, law, gamma, current_life,
):  # fmt: skip
    """One step per sink, numbered from ``first``. False in the last slot when the terminals split.

    ``lifetime`` is that of the ageing decay, or 0 for the constant decay ``mu``. Where ``elsewhere[k]``
    is not negative, the sink is a living non-terminal node instead of ``sinks[k]``. ``law`` is the index
    in ``solver.LAWS``. ``current_life`` is 0 for a constant current.
    """
    ground = terminals[0]
    plan = build_plan(n, u, v, ground)
    plan_edges = len(u)
    ids = np.arange(len(u))
    work = (np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(len(u)))
    p_cg = np.zeros(n)
    iters = CG_START
    for k in range(len(sinks)):
        step = first + k
        if len(u) < REPLAN * plan_edges:
            plan = build_plan(n, u, v, ground)
            plan_edges = len(u)
            ids = np.arange(len(u))
        g = width / cost
        sink = sinks[k]
        if elsewhere[k] >= 0:
            node = pick_node(n, u, v, terminals, elsewhere[k])
            sink = node if node >= 0 else sink
        # CG makes about 3 operations per edge and 5 per node, per iteration; the plan a Cholesky of its core,
        # whose operations are CG_COST times faster
        core = len(plan[3])
        converged = False
        if CG_COST * iters * (3 * len(u) + 5 * n) < core**3 / 3:
            converged, iters = cg_solve(u, v, g, terminals, sink, ground, p_cg, work, CG_MAX)
        if converged:
            p = p_cg
        else:
            p = solve_pressures(plan, ids, g, terminals, sink)
        flow = np.abs(p[u] - p[v]) * g
        if current_life > 0:
            flow *= np.exp(-step / current_life)
        if law == 1:
            flow = flow**gamma
        elif law == 2:
            flow = flow**gamma
            flow /= 1 + flow
        elif law == 3:
            flow = np.log1p(flow)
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
            if not mask.all():
                u, v, cost, in_best, width = u[mask], v[mask], cost[mask], in_best[mask], width[mask]
                ids = ids[mask]
    return u, v, cost, in_best, width, True
