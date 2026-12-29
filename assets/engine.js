// The solver of src/blobstpg/solver.py, for the browser. No dependency; also loads in Node for the tests.
// A graph is {n, u, v, cost}: edge i joins u[i] and v[i]. Terminals are node indices.
(function (root) {
  "use strict";

  function random(seed) {
    let a = seed >>> 0;
    return () => {
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  // Rebuild the plan of the sparse system once this share of its edges is left.
  const REPLAN = 0.8;

  // Plan of the system for the edges `edges` (ids), grounded at `ground`: the nodes are ordered once
  // (minimum degree, while the core left stays sparse), each matrix entry gets a slot, and each eliminated
  // node lists its later neighbours. Later steps may use only some of these edges, with conductance 0 for the rest.
  function buildPlan(n, u, v, edges, ground) {
    const used = new Uint8Array(n), pos = new Int32Array(n).fill(-1);
    for (const e of edges) used[u[e]] = used[v[e]] = 1;
    used[ground] = 0;
    let M = 0;
    for (let x = 0; x < n; x++) if (used[x]) pos[x] = M++;
    const adj = new Uint8Array(M * M), deg = new Int32Array(M), free = new Uint8Array(M).fill(1);
    for (const e of edges) {
      const a = pos[u[e]], b = pos[v[e]];
      if (a >= 0 && b >= 0) adj[a * M + b] = adj[b * M + a] = 1;
    }
    for (let a = 0; a < M; a++) for (let b = 0; b < M; b++) deg[a] += adj[a * M + b];

    const order = [];
    while (order.length < M) {
      let x = -1;
      for (let a = 0; a < M; a++) if (free[a] && (x < 0 || deg[a] < deg[x])) x = a;
      if (2 * deg[x] > M - order.length) break; // the core left is about as dense as it is large
      order.push(x);
      free[x] = 0;
      const nb = [];
      for (let a = 0; a < M; a++) if (free[a] && adj[x * M + a]) nb.push(a);
      for (const a of nb) for (const b of nb) if (a !== b) adj[a * M + b] = 1;
      for (const a of nb) {
        deg[a] = 0;
        for (let b = 0; b < M; b++) if (free[b] && adj[a * M + b]) deg[a]++;
      }
    }

    const core = [], rank = new Int32Array(M).fill(M), slot = new Int32Array(M * M).fill(-1);
    for (let a = 0; a < M; a++) if (free[a]) core.push(a);
    order.forEach((x, k) => { rank[x] = k; });
    let nslot = 0;
    for (let a = 0; a < M; a++) for (let b = 0; b < M; b++) if (a === b || adj[a * M + b]) slot[a * M + b] = nslot++;
    const later = [], start = [0];
    for (const x of order) {
      for (let a = 0; a < M; a++) if (adj[x * M + a] && rank[a] > rank[x]) later.push(a);
      start.push(later.length);
    }
    return {
      n, M, pos, slot, edges: edges.length,
      order: Int32Array.from(order), start: Int32Array.from(start), later: Int32Array.from(later),
      core: Int32Array.from(core), val: new Float64Array(nslot), rhs: new Float64Array(M),
      pr: new Float64Array(M), C: new Float64Array(core.length * core.length), p: new Float64Array(n),
    };
  }

  // Potentials for the conductances g (by edge id) of `edges`: one unit enters every terminal but the sink,
  // which takes the total. Eliminate in the plan's order, Cholesky on the dense core, then recover. Result in plan.p.
  function solve(plan, u, v, edges, g, terminals, sink) {
    const { n, M, pos, slot, order, start, later, core, val, rhs, pr, C, p } = plan;
    val.fill(0);
    for (const e of edges) {
      const a = pos[u[e]], b = pos[v[e]];
      if (a >= 0) val[slot[a * M + a]] += g[e];
      if (b >= 0) val[slot[b * M + b]] += g[e];
      if (a >= 0 && b >= 0) { val[slot[a * M + b]] -= g[e]; val[slot[b * M + a]] -= g[e]; }
    }
    rhs.fill(0);
    for (const t of terminals) if (pos[t] >= 0) rhs[pos[t]] = 1;
    if (pos[sink] >= 0) rhs[pos[sink]] = 1 - terminals.length;
    for (let x = 0; x < M; x++) {
      if (val[slot[x * M + x]] === 0) { val[slot[x * M + x]] = 1; rhs[x] = 0; } // no tube: trivial equation
    }

    for (let k = 0; k < order.length; k++) {
      const x = order[k], pivot = val[slot[x * M + x]];
      for (let i = start[k]; i < start[k + 1]; i++) {
        const y = later[i], m = val[slot[y * M + x]] / pivot;
        rhs[y] -= m * rhs[x];
        for (let j = start[k]; j < start[k + 1]; j++) val[slot[y * M + later[j]]] -= m * val[slot[x * M + later[j]]];
      }
    }

    // Dense core, lower triangle only, row by row: C[i * c + j] for j <= i.
    const c = core.length;
    for (let a = 0; a < c; a++) {
      for (let b = 0; b <= a; b++) {
        const sl = slot[core[a] * M + core[b]];
        C[a * c + b] = sl >= 0 ? val[sl] : 0;
      }
    }
    for (let i = 0; i < c; i++) {
      for (let j = 0; j <= i; j++) {
        let s = C[i * c + j];
        for (let k = 0; k < j; k++) s -= C[i * c + k] * C[j * c + k];
        C[i * c + j] = j < i ? s / C[j * c + j] : Math.sqrt(s);
      }
    }
    for (let i = 0; i < c; i++) {
      let s = rhs[core[i]];
      for (let k = 0; k < i; k++) s -= C[i * c + k] * pr[core[k]];
      pr[core[i]] = s / C[i * c + i];
    }
    for (let i = c - 1; i >= 0; i--) {
      let s = pr[core[i]];
      for (let k = i + 1; k < c; k++) s -= C[k * c + i] * pr[core[k]];
      pr[core[i]] = s / C[i * c + i];
    }

    for (let k = order.length - 1; k >= 0; k--) {
      const x = order[k];
      let s = rhs[x];
      for (let i = start[k]; i < start[k + 1]; i++) s -= val[slot[x * M + later[i]]] * pr[later[i]];
      pr[x] = s / val[slot[x * M + x]];
    }
    for (let x = 0; x < n; x++) p[x] = pos[x] >= 0 ? pr[pos[x]] : 0;
    return p;
  }

  // Kirchhoff's law with the sink at 0 and one unit entering at every other terminal.
  function pressures(n, u, v, g, terminals, sink) {
    const edges = [...u.keys()], plan = buildPlan(n, u, v, edges, terminals[0]);
    const p = solve(plan, u, v, edges, g, terminals, sink), shift = p[sink];
    for (let x = 0; x < n; x++) p[x] -= shift;
    return p;
  }

  function sinkProbabilities(graph, terminals, mode) {
    if (mode === "uniform") return terminals.map(() => 1 / terminals.length);
    const length = new Float64Array(graph.n);
    graph.cost.forEach((c, e) => { length[graph.u[e]] += c; length[graph.v[e]] += c; });
    const order = terminals.map((_, i) => i).sort((a, b) => length[terminals[a]] - length[terminals[b]]);
    const total = terminals.reduce((s, t) => s + length[t], 0), p = [];
    order.forEach((i, rank) => { p[i] = length[terminals[order[order.length - 1 - rank]]] / total; });
    return p;
  }

  const survival = (step, decay) => (decay === "constant" ? 0 : step > 10 ? Math.exp(-(step - 10) / 100) : 0.5);

  function components(n, u, v, edges) {
    const parent = Int32Array.from({ length: n }, (_, i) => i);
    const find = (x) => { while (parent[x] !== x) x = parent[x] = parent[parent[x]]; return x; };
    const joined = [];
    for (const e of edges) {
      const a = find(u[e]), b = find(v[e]);
      if (a !== b) { parent[a] = b; joined.push(e); }
    }
    return { find, joined };
  }

  // Kruskal: edge ids of the spanning forest that takes edges in increasing key.
  const spanning = (graph, edges, key) =>
    components(graph.n, graph.u, graph.v, [...edges].sort((a, b) => key(a) - key(b))).joined;

  function prune(graph, edges, terminals) {
    const wanted = new Set(terminals);
    for (;;) {
      const degree = new Int32Array(graph.n);
      for (const e of edges) { degree[graph.u[e]]++; degree[graph.v[e]]++; }
      const dead = (x) => degree[x] === 1 && !wanted.has(x);
      const kept = edges.filter((e) => !dead(graph.u[e]) && !dead(graph.v[e]));
      if (kept.length === edges.length) return kept;
      edges = kept;
    }
  }

  // Cheapest tree on the nodes of `tree` in the whole graph, pruned, until nothing changes.
  function refine(graph, tree, terminals) {
    for (;;) {
      const inside = new Set(tree.flatMap((e) => [graph.u[e], graph.v[e]]));
      const all = [...graph.cost.keys()].filter((e) => inside.has(graph.u[e]) && inside.has(graph.v[e]));
      tree = prune(graph, spanning(graph, all, (e) => graph.cost[e]), terminals);
      if (tree.length + 1 === inside.size) return tree;
    }
  }

  const costOf = (graph, edges) => edges.reduce((s, e) => s + graph.cost[e], 0);

  class Simulation {
    constructor(graph, terminals, { alpha = 0.15, gamma = 1.2, epsilon = 1e-3, sinkMode = "uniform", decay = "ageing", seed = 0 } = {}) {
      Object.assign(this, { graph, terminals, alpha, gamma, epsilon, decay, step: 0, sink: -1, plan: null });
      this.random = random(seed);
      this.p = sinkProbabilities(graph, terminals, sinkMode);
      this.width = new Float64Array(graph.cost.length).fill(0.5 + this.random() / 2);
      this.g = new Float64Array(graph.cost.length);
      this.alive = [...graph.cost.keys()];
      this.connected = this.dropUnreachable();
    }

    dropUnreachable() {
      const { find } = components(this.graph.n, this.graph.u, this.graph.v, this.alive);
      const home = find(this.terminals[0]);
      if (this.terminals.some((t) => find(t) !== home)) return false;
      this.alive = this.alive.filter((e) => find(this.graph.u[e]) === home || (this.width[e] = 0));
      return true;
    }

    advance() {
      const { graph: { n, u, v, cost }, alive, width, g, terminals } = this;
      let r = this.random(), i = 0;
      while (i < terminals.length - 1 && (r -= this.p[i]) > 0) i++;
      this.sink = terminals[i];
      if (!this.plan || alive.length < REPLAN * this.plan.edges) this.plan = buildPlan(n, u, v, alive, terminals[0]);
      for (const e of alive) g[e] = width[e] / cost[e];
      const p = solve(this.plan, u, v, alive, g, terminals, this.sink), keep = survival(this.step, this.decay);
      let cut = false;
      for (const e of alive) {
        width[e] = this.alpha * (Math.abs(p[u[e]] - p[v[e]]) * g[e]) ** this.gamma + keep * width[e];
        if (width[e] < this.epsilon) { width[e] = 0; cut = true; }
      }
      this.step++;
      if (cut) {
        const kept = [];
        for (const e of alive) if (width[e] > 0) kept.push(e);
        this.alive = kept;
        this.connected = this.dropUnreachable();
      }
      return this.connected;
    }

    // Widest spanning tree, pruned: what the mould alone has found so far.
    tree() {
      return prune(this.graph, spanning(this.graph, this.alive, (e) => -this.width[e]), this.terminals);
    }
  }

  // Exact optimum (Dreyfus-Wagner), in time 3^terminals: only for small sets of terminals.
  function optimum(graph, terminals) {
    const { n, u, v, cost } = graph, k = terminals.length - 1, full = 1 << k;
    const near = Array.from({ length: n }, () => []);
    cost.forEach((c, e) => { near[u[e]].push([v[e], c]); near[v[e]].push([u[e], c]); });
    const best = Array.from({ length: full }, () => new Float64Array(n).fill(Infinity));
    for (let S = 1; S < full; S++) {
      const d = best[S];
      if ((S & (S - 1)) === 0) d[terminals[Math.log2(S)]] = 0;
      for (let A = (S - 1) & S; A > S >> 1; A = (A - 1) & S)
        for (let x = 0; x < n; x++) d[x] = Math.min(d[x], best[A][x] + best[S ^ A][x]);
      // Spread along the edges, always from the closest node (Dijkstra with a binary heap).
      const heap = [];
      const push = (item) => {
        let i = heap.push(item) - 1;
        for (let up; i > 0 && heap[(up = (i - 1) >> 1)][0] > item[0]; i = up) heap[i] = heap[up];
        heap[i] = item;
      };
      const pop = () => {
        const top = heap[0], last = heap.pop();
        if (heap.length) {
          let i = 0;
          for (;;) {
            let c = 2 * i + 1;
            if (c + 1 < heap.length && heap[c + 1][0] < heap[c][0]) c++;
            if (c >= heap.length || heap[c][0] >= last[0]) break;
            heap[i] = heap[c];
            i = c;
          }
          heap[i] = last;
        }
        return top;
      };
      for (let x = 0; x < n; x++) if (d[x] < Infinity) push([d[x], x]);
      while (heap.length) {
        const [dx, x] = pop();
        if (dx > d[x]) continue;
        for (const [y, c] of near[x]) if (dx + c < d[y]) push([(d[y] = dx + c), y]);
      }
    }
    return best[full - 1][terminals[k]];
  }

  const Blob = { random, pressures, sinkProbabilities, refine, costOf, optimum, Simulation };
  if (typeof module !== "undefined") module.exports = Blob;
  else root.Blob = Blob;
})(this);
