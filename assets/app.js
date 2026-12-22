// The playground of index.html: draws a graph, runs engine.js on it, shows the tubes.
{
  const $ = (id) => document.getElementById(id);
  const canvas = $("dish"), ctx = canvas.getContext("2d");
  const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const NODE = 1, TERMINAL = 2, REACH = 1.5, MAX_EXACT = 10;

  const square = innerWidth < 520; // the dish is square on a phone, 4:3 elsewhere
  let cols, rows;
  let cells = new Map();           // "r,c" -> NODE or TERMINAL, in grid mode
  let graph, terminals, spots;     // the graph being solved, and where its nodes are drawn (0..1)
  let known = null;                // optimal cost
  let run = null, tree = null, playing = false, busy = false, best = null, tried = 0, dishSeed = 1;

  // Each grid point is nudged once and for all, so that costs differ and shapes look grown.
  const nudge = (r, c, k) => 0.44 * (Blob.random(r * 977 + c * 131 + k * 7919)() - 0.5);

  const settings = () => ({ alpha: +$("alpha").value, sinkMode: $("sink").value, decay: $("decay").value });
  const steps = () => +$("steps").value;
  const show = (x) => (x === null || x === Infinity ? "–" : Number.isInteger(x) ? String(x) : x.toFixed(2));

  function buildFromCells() {
    const keys = [...cells.keys()].map((k) => k.split(",").map(Number)).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const at = keys.map(([r, c]) => [c + nudge(r, c, 1), r + nudge(r, c, 2)]);
    graph = { n: keys.length, u: [], v: [], cost: [] };
    keys.forEach(([r, c], i) => keys.forEach(([s, d], j) => {
      if (j > i && Math.hypot(r - s, c - d) <= REACH) {
        graph.u.push(i);
        graph.v.push(j);
        graph.cost.push(Math.hypot(at[i][0] - at[j][0], at[i][1] - at[j][1]));
      }
    }));
    terminals = keys.flatMap(([r, c], i) => (cells.get(`${r},${c}`) === TERMINAL ? [i] : []));
    spots = at.map(([x, y]) => [(x + 0.6) / (cols + 0.2), (y + 0.6) / (rows + 0.2)]);
    known = null;
  }

  function fresh() {
    playing = false;
    run = tree = best = null;
    tried = 0;
    if (terminals.length > 1) {
      const r = new Blob.Simulation(graph, terminals, { ...settings(), seed: dishSeed });
      if (r.connected) {
        run = r;
        if (known === null && terminals.length <= MAX_EXACT) known = Blob.optimum(graph, terminals);
        say("Ready. Press Grow.");
      } else say("Some terminals cannot reach each other. Add nodes between them.");
    } else say("Place at least two terminals: click an empty spot, then click the node again.");
    render();
  }

  function resize() {
    rows = +$("size").value;
    cols = square ? rows : Math.round(rows * 1.3);
  }

  // The largest group of nodes that can all reach each other.
  function mainland() {
    const left = new Set(cells.keys());
    let largest = [];
    while (left.size) {
      const group = [left.values().next().value];
      left.delete(group[0]);
      for (const key of group) {
        const [r, c] = key.split(",").map(Number);
        for (const dr of [-1, 0, 1]) for (const dc of [-1, 0, 1]) {
          const next = `${r + dr},${c + dc}`;
          if (left.delete(next)) group.push(next);
        }
      }
      if (group.length > largest.length) largest = group;
    }
    return largest;
  }

  function scatter() {
    $("source").value = "grid";
    const rnd = Blob.random((Math.random() * 2 ** 32) >>> 0), wanted = +$("count").value, share = $("density").value / 100;
    let land = [];
    for (let attempt = 0; attempt < 50 && land.length < wanted; attempt++) {
      cells = new Map();
      for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) if (rnd() < share) cells.set(`${r},${c}`, NODE);
      land = mainland();
    }
    // Terminals all sit in the largest group, so a sparse board can still be solved.
    for (let left = Math.min(wanted, land.length); left > 0; left--) {
      cells.set(land.splice(Math.floor(rnd() * land.length), 1)[0], TERMINAL);
    }
    buildFromCells();
    fresh();
  }

  function loadInstance(name) {
    const it = INSTANCES[name];
    graph = { n: it.n, u: it.edges.map((e) => e[0]), v: it.edges.map((e) => e[1]), cost: it.edges.map((e) => e[2]) };
    ({ terminals, spots } = it);
    known = it.optimum;
    fresh();
  }

  function finish() {
    playing = false;
    const raw = run.tree(), refined = Blob.refine(graph, raw, terminals);
    const a = Blob.costOf(graph, raw), b = Blob.costOf(graph, refined);
    keep(refined, b);
    tree = refined;
    say(a - b > 1e-9
      ? `The mould's own tree costs ${show(a)}. Reconnecting its nodes at the lowest cost gives ${show(b)}.`
      : `The mould's own tree costs ${show(a)}; reconnecting its nodes finds nothing cheaper.`);
  }

  function keep(edges, cost) {
    tried++;
    if (!best || cost < best.cost - 1e-9) best = { edges, cost };
  }

  function advance() {
    if (tree || !run) return;
    if (!run.advance()) {
      playing = false;
      run = null;
      say("The network broke apart before joining every terminal. Reset, or lower the cut by raising the feedback.");
    } else if (run.step >= steps()) finish();
  }

  function growMany(count) {
    playing = false;
    let left = count;
    busy = true;
    const mine = graph;
    const batch = () => {
      if (mine !== graph) { busy = false; render(); return; }
      const until = performance.now() + 30;
      while (left > 0 && performance.now() < until) {
        const r = new Blob.Simulation(graph, terminals, { ...settings(), seed: 1000 + tried * 7 + dishSeed });
        let ok = r.connected;
        for (let k = 0; ok && k < steps(); k++) ok = r.advance();
        if (ok) { const t = Blob.refine(graph, r.tree(), terminals); keep(t, Blob.costOf(graph, t)); } else tried++;
        left--;
      }
      if (best) tree = best.edges;
      say(left ? `Growing, ${left} to go.` : best ? `Best tree of ${tried} shown.` : "No tree survived with these settings.");
      busy = left > 0;
      render();
      if (busy) requestAnimationFrame(batch);
    };
    batch();
  }

  const say = (text) => { $("status").textContent = text; };

  function render() {
    const w = canvas.clientWidth, h = canvas.clientHeight, dpr = Math.min(devicePixelRatio || 1, 2);
    if (canvas.width !== Math.round(w * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const P = spots.map(([x, y]) => [x * w, y * h]), unit = Math.min(w / cols, h / rows);
    const line = (e, width, color) => {
      const [a, b] = P[graph.u[e]], [c, d] = P[graph.v[e]];
      ctx.lineWidth = width;
      ctx.strokeStyle = color;
      ctx.beginPath();
      ctx.moveTo(a, b);
      ctx.lineTo(c, d);
      ctx.stroke();
    };
    ctx.lineCap = "round";
    if ($("source").value === "grid") {
      ctx.fillStyle = "#55613a";
      for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) if (!cells.has(`${r},${c}`)) {
        ctx.beginPath();
        ctx.arc(((c + 0.6) / (cols + 0.2)) * w, ((r + 0.6) / (rows + 0.2)) * h, 1.6, 0, 7);
        ctx.fill();
      }
    }
    graph.cost.forEach((_, e) => line(e, 1, "#4d5934"));
    if (tree) {
      for (const e of tree) line(e, unit * 0.27, "#a88508");
      for (const e of tree) line(e, unit * 0.17, "#f7cf1d");
    } else if (run) {
      const top = Math.max(...run.alive.map((e) => run.width[e]), 1e-9);
      const size = (e) => 1 + unit * 0.3 * Math.sqrt(run.width[e] / top);
      for (const e of run.alive) line(e, size(e) + 2, "#a88508");
      for (const e of run.alive) line(e, size(e), "#f7cf1d");
    }
    const isTerminal = new Set(terminals);
    P.forEach(([x, y], i) => {
      ctx.beginPath();
      ctx.arc(x, y, isTerminal.has(i) ? Math.max(6, unit * 0.17) : 2.6, 0, 7);
      ctx.fillStyle = isTerminal.has(i) ? "#ff7d5c" : "#d9dbbf";
      ctx.fill();
      if (isTerminal.has(i)) { ctx.lineWidth = 2; ctx.strokeStyle = "#1b2110"; ctx.stroke(); }
      if (run && !tree && i === run.sink) {
        ctx.beginPath();
        ctx.arc(x, y, Math.max(11, unit * 0.3), 0, 7);
        ctx.lineWidth = 2;
        ctx.strokeStyle = "#f4f3df";
        ctx.stroke();
      }
    });
    $("step").textContent = run ? `${run.step} / ${steps()}` : "–";
    $("network").textContent = tree ? show(Blob.costOf(graph, tree)) : run ? show(Blob.costOf(graph, run.alive)) : "–";
    $("found").textContent = best ? show(best.cost) : "–";
    $("found").className = best && known !== null && best.cost - known < 1e-6 ? "win" : "";
    $("optimum").textContent = show(known);
    $("play").textContent = playing ? "Pause" : tree ? "Grow again" : "Grow";
    $("play").disabled = $("many").disabled = !run || busy;
    $("once").disabled = !run || !!tree;
  }

  function tick() {
    if (playing) {
      for (let k = 0; k < +$("speed").value && playing; k++) advance();
      render();
    }
    requestAnimationFrame(tick);
  }

  function play() {
    if (tree) { dishSeed++; restart(); }
    if (!run) return;
    playing = !playing;
    if (playing) say("Growing. The white ring is the terminal drawn as the sink.");
    if (playing && calm) { while (playing) advance(); }
    render();
  }

  // New run on the same graph; the best tree so far stays.
  function restart() {
    const memory = [best, tried];
    fresh();
    [best, tried] = memory;
    render();
  }

  canvas.addEventListener("click", (event) => {
    if ($("source").value !== "grid") { say("This is a fixed benchmark graph. Choose “Your own graph” to edit."); return; }
    const box = canvas.getBoundingClientRect();
    const c = Math.round(((event.clientX - box.left) / box.width) * (cols + 0.2) - 0.6);
    const r = Math.round(((event.clientY - box.top) / box.height) * (rows + 0.2) - 0.6);
    if (r < 0 || c < 0 || r >= rows || c >= cols) return;
    const key = `${r},${c}`, state = cells.get(key);
    if (state === TERMINAL) cells.delete(key);
    else cells.set(key, state === NODE ? TERMINAL : NODE);
    buildFromCells();
    fresh();
  });
  $("play").onclick = play;
  $("once").onclick = () => { playing = false; advance(); render(); };
  $("reset").onclick = fresh;
  $("shuffle").onclick = scatter;
  $("clear").onclick = () => { $("source").value = "grid"; cells = new Map(); buildFromCells(); fresh(); };
  $("many").onclick = () => growMany(20);
  $("source").onchange = (e) => { if (e.target.value === "grid") { cells.size ? (buildFromCells(), fresh()) : scatter(); } else loadInstance(e.target.value); };
  for (const id of ["alpha", "sink", "decay"]) $(id).onchange = fresh;
  for (const id of ["size", "density", "alpha", "steps", "speed", "count"]) {
    const label = () => {
      const n = $(id).value;
      $(id + "-out").textContent = id === "size" ? `${square ? n : Math.round(n * 1.3)} × ${n}` : id === "density" ? `${n}%` : n;
    };
    $(id).addEventListener("input", label);
    label();
  }
  $("steps").onchange = fresh;
  $("count").onchange = $("density").onchange = scatter;
  $("size").onchange = () => { resize(); scatter(); };
  addEventListener("keydown", (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey || /INPUT|SELECT|BUTTON/.test(e.target.tagName)) return;
    const action = { r: play, c: $("clear").onclick, n: scatter }[e.key.toLowerCase()];
    if (action) action();
  });
  const sizer = new ResizeObserver(render);

  for (const name of Object.keys(INSTANCES)) {
    const it = INSTANCES[name];
    $("source").add(new Option(`${name}: ${it.n} nodes, ${it.terminals.length} terminals`, name));
  }
  resize();
  scatter();
  sizer.observe(canvas);
  tick();
  if (!calm) play();
}
