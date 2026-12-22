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

  // Kirchhoff's law with the sink at 0 and one unit entering at every other terminal.
  // Cholesky inside the envelope of the matrix: short rows when neighbours have close indices.
  function pressures(n, u, v, g, terminals, sink) {
    const diag = new Float64Array(n), x = new Float64Array(n), first = new Int32Array(n);
    for (let i = 0; i < n; i++) first[i] = i;
    for (let e = 0; e < u.length; e++) { diag[u[e]] += g[e]; diag[v[e]] += g[e]; }
    for (const t of terminals) x[t] = 1;
    const fixed = (i) => i === sink || diag[i] === 0;
    for (let e = 0; e < u.length; e++) {
      if (fixed(u[e]) || fixed(v[e])) continue;
      const hi = Math.max(u[e], v[e]), lo = Math.min(u[e], v[e]);
      if (lo < first[hi]) first[hi] = lo;
    }
    const L = Array.from({ length: n }, (_, i) => new Float64Array(i - first[i] + 1));
    for (let i = 0; i < n; i++) {
      if (fixed(i)) x[i] = 0;
      L[i][i - first[i]] = fixed(i) ? 1 : diag[i];
    }
    for (let e = 0; e < u.length; e++) {
      if (fixed(u[e]) || fixed(v[e])) continue;
      const hi = Math.max(u[e], v[e]), lo = Math.min(u[e], v[e]);
      L[hi][lo - first[hi]] -= g[e];
    }
    for (let i = 0; i < n; i++) {
      const Li = L[i], fi = first[i];
      for (let j = fi; j <= i; j++) {
        const Lj = L[j], fj = first[j];
        let s = Li[j - fi];
        for (let k = Math.max(fi, fj); k < j; k++) s -= Li[k - fi] * Lj[k - fj];
        Li[j - fi] = j < i ? s / Lj[j - fj] : Math.sqrt(s);
      }
      let s = x[i];
      for (let k = fi; k < i; k++) s -= Li[k - fi] * x[k];
      x[i] = s / Li[i - fi];
    }
    for (let i = n - 1; i >= 0; i--) {
      x[i] /= L[i][i - first[i]];
      for (let k = first[i]; k < i; k++) x[k] -= L[i][k - first[i]] * x[i];
    }
    return x;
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
    constructor(graph, terminals, { alpha = 0.15, epsilon = 1e-3, sinkMode = "weighted", decay = "ageing", seed = 0 } = {}) {
      Object.assign(this, { graph, terminals, alpha, epsilon, decay, step: 0, sink: -1 });
      this.random = random(seed);
      this.p = sinkProbabilities(graph, terminals, sinkMode);
      this.width = new Float64Array(graph.cost.length).fill(0.5 + this.random() / 2);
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
      const { graph: { n, u, v, cost }, alive, width, terminals } = this;
      let r = this.random(), i = 0;
      while (i < terminals.length - 1 && (r -= this.p[i]) > 0) i++;
      this.sink = terminals[i];
      const a = alive.map((e) => u[e]), b = alive.map((e) => v[e]), g = alive.map((e) => width[e] / cost[e]);
      const p = pressures(n, a, b, g, terminals, this.sink), kept = survival(this.step, this.decay);
      let cut = false;
      alive.forEach((e, k) => {
        width[e] = this.alpha * Math.abs(p[a[k]] - p[b[k]]) * g[k] + kept * width[e];
        if (width[e] < this.epsilon) { width[e] = 0; cut = true; }
      });
      this.step++;
      if (cut) {
        this.alive = alive.filter((e) => width[e] > 0);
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
