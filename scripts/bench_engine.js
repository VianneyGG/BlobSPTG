// Speed of Simulation.advance: node scripts/bench_engine.js REFERENCE_ENGINE CANDIDATE_ENGINE
// Same graphs, seeds and steps for both engines; trees (sets of edges) are compared after the last step.
"use strict";

const path = require("path");

const [refFile, candFile] = process.argv.slice(2).map((f) => path.resolve(f));
const ref = require(refFile), cand = require(candFile);

const STEPS = 200, SEEDS = 5;

// Small seeded generator, so that every run builds the same graphs.
function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// A random connected graph: a random tree, then random extra edges.
function randomGraph(n, m, seed) {
  const r = rng(seed), u = [], v = [], cost = [], seen = new Set();
  const add = (a, b) => {
    const key = Math.min(a, b) * n + Math.max(a, b);
    if (a === b || seen.has(key)) return;
    seen.add(key); u.push(a); v.push(b); cost.push(1 + Math.floor(r() * 9));
  };
  for (let i = 1; i < n; i++) add(i, Math.floor(r() * i));
  while (u.length < m) add(Math.floor(r() * n), Math.floor(r() * n));
  const terminals = [...Array(n).keys()].sort(() => r() - 0.5).slice(0, 10);
  return { graph: { n, u, v, cost }, terminals };
}

// An 8-neighbour board with 75 % of the spots, jittered lengths, terminals in the largest group.
function boardGraph(w, h, seed) {
  const r = rng(seed), id = (x, y) => y * w + x, alive = [];
  for (let i = 0; i < w * h; i++) alive.push(r() < 0.75);
  const u = [], v = [], cost = [];
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++)
      for (const [dx, dy] of [[1, 0], [0, 1], [1, 1], [1, -1]]) {
        const X = x + dx, Y = y + dy;
        if (X < 0 || X >= w || Y < 0 || Y >= h) continue;
        if (!alive[id(x, y)] || !alive[id(X, Y)]) continue;
        u.push(id(x, y)); v.push(id(X, Y)); cost.push(Math.round((dx && dy ? 1.4 : 1) * (0.8 + 0.4 * r()) * 100));
      }
  // Largest group of spots, by union-find.
  const parent = [...Array(w * h).keys()];
  const find = (x) => (parent[x] === x ? x : (parent[x] = find(parent[x])));
  u.forEach((a, i) => { parent[find(a)] = find(v[i]); });
  const size = new Map();
  for (let i = 0; i < w * h; i++) if (alive[i]) size.set(find(i), (size.get(find(i)) || 0) + 1);
  const big = [...size.entries()].sort((a, b) => b[1] - a[1])[0][0];
  const pool = [...Array(w * h).keys()].filter((i) => alive[i] && find(i) === big);
  const terminals = pool.sort(() => r() - 0.5).slice(0, 8);
  // Renumber the nodes so that indices are dense; keep only the largest group.
  const keep = pool, index = new Map(keep.map((x, i) => [x, i]));
  const edges = u.map((a, i) => i).filter((i) => index.has(u[i]));
  return {
    graph: { n: keep.length, u: edges.map((i) => index.get(u[i])), v: edges.map((i) => index.get(v[i])), cost: edges.map((i) => cost[i]) },
    terminals: terminals.map((x) => index.get(x)),
  };
}

const CASES = [
  ["random 100/200", () => randomGraph(100, 200, 1)],
  ["random 500/1000", () => randomGraph(500, 1000, 2)],
  ["random 500/2500", () => randomGraph(500, 2500, 3)],
  ["board 13x10", () => boardGraph(13, 10, 4)],
  ["board 31x24", () => boardGraph(31, 24, 5)],
];

function timeRun(engine, { graph, terminals }, seed) {
  const sim = new engine.Simulation(graph, terminals, { seed });
  const t0 = process.hrtime.bigint();
  for (let k = 0; k < STEPS; k++) sim.advance();
  const ms = Number(process.hrtime.bigint() - t0) / 1e6;
  // A tree is a set of edges: compare them sorted, the order of the list is not meaningful.
  return { ms, tree: JSON.stringify(sim.tree().sort((a, b) => a - b)) };
}

const median = (xs) => { const s = [...xs].sort((a, b) => a - b); return s[s.length >> 1]; };

const gains = [];
console.log(`reference: ${refFile}\ncandidate: ${candFile}\n`);
console.log("graph".padEnd(18) + "ref ms".padStart(10) + "cand ms".padStart(10) + "gain".padStart(9) + "  same trees");
for (const [name, make] of CASES) {
  const built = make();
  const tr = [], tc = [];
  let same = true;
  for (let s = 0; s < SEEDS; s++) {
    // Alternate the order of the two engines from one seed to the next.
    const first = s % 2 ? cand : ref, second = s % 2 ? ref : cand;
    const a = timeRun(first, built, s), b = timeRun(second, built, s);
    const [r, c] = s % 2 ? [b, a] : [a, b];
    tr.push(r.ms); tc.push(c.ms);
    if (r.tree !== c.tree) same = false;
  }
  const mr = median(tr), mc = median(tc), gain = 100 * (1 - mc / mr);
  gains.push(gain);
  console.log(name.padEnd(18) + mr.toFixed(1).padStart(10) + mc.toFixed(1).padStart(10) + `${gain.toFixed(1)} %`.padStart(9) + `  ${same ? "yes" : "NO"}`);
}
const mean = gains.reduce((s, g) => s + g, 0) / gains.length;
console.log(`\nmean gain ${mean.toFixed(1)} %, worst ${Math.min(...gains).toFixed(1)} %`);
