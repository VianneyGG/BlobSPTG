"""Measure the solver and write one table per question in ``docs/data/``.

    python scripts/run_experiments.py                 # everything, a few minutes on 18 cores
    python scripts/run_experiments.py quality speed   # some of them

``original`` re-measures the first version of the code, from a checkout of it:

    git worktree add ../blob-v1 64809c8
    BLOB_V1=../blob-v1 python scripts/run_experiments.py original
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import csv
import importlib
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from blobstpg import MS3_PO, load_stein, tree_cost  # noqa: E402
from blobstpg.solver import refine, simulate  # noqa: E402

WORKERS = int(os.environ.get("WORKERS", max(1, (os.cpu_count() or 1) - 4)))
# Published optima of the OR-Library instances, in order.
OPTIMA = {
    "b": [82, 83, 138, 59, 61, 122, 111, 104, 220, 86, 88, 174, 165, 235, 318, 127, 131, 218],
    "c": [85, 144, 754, 1079, 1579, 55, 102, 509, 707, 1093, 32, 46, 258, 323, 556, 11, 18, 113, 146, 267],
}
B = [f"b{i}" for i in range(1, 19)]
C = [f"c{i}" for i in range(1, 21)]
DEFAULTS = dict(K=200, alpha=0.15, epsilon=1e-3, sink_mode="uniform", decay="ageing", gamma=1.2)


def load(name):
    return load_stein(ROOT / "data" / f"stein{name}.txt")


def warm():
    """Load the compiled code before any clock starts; the very first time, compile it."""
    simulate(*load("b1"), 60, 0.15, 1.0, 0.0, 1e-3, "weighted", "ageing", True, 0)


def gap(name, cost):
    return 100 * (cost / OPTIMA[name[0]][int(name[1:]) - 1] - 1)


def one_simulation(job):
    """Cost of one simulation before and after the final refinement."""
    name, seed, changes = job
    p = DEFAULTS | changes
    G, terminals = load(name)
    start = time.perf_counter()
    tree = simulate(
        G, terminals, p["K"], p["alpha"], 1.0, 0.0, p["epsilon"], p["sink_mode"], p["decay"], False, seed,
        gamma=p["gamma"],
    )  # fmt: skip
    seconds = time.perf_counter() - start
    raw = refined = tree_cost(G, tree)
    if np.isfinite(raw):
        u, v = refine(G, tree, np.array(sorted(terminals)))
        refined = G[u, v].sum()
    return dict(
        instance=name, seed=seed, **p, raw_gap=gap(name, raw), refined_gap=gap(name, refined), seconds=seconds
    )


def quality(pool):
    """Independent simulations on the 18 B instances: how good is one, how good is the best of M?"""
    jobs = [(n, s, dict(decay=d)) for n in B for s in range(100) for d in ("ageing", "constant")]
    return pool.map(one_simulation, jobs, chunksize=4)


def larger(pool):
    """The same on the 20 C instances (500 nodes, up to 12,500 edges)."""
    return pool.map(one_simulation, [(n, s, {}) for n in reversed(C) for s in range(10)], chunksize=1)


def parameters(pool):
    """One parameter at a time around the defaults."""
    sweep = dict(
        K=[25, 50, 100, 200, 400, 800],
        alpha=[0.02, 0.05, 0.15, 0.5, 1.5],
        epsilon=[1e-4, 1e-3, 1e-2, 5e-2],
        sink_mode=["weighted", "uniform"],
        gamma=[0.8, 1.0, 1.1, 1.2, 1.3, 1.5],
    )
    jobs = [(k, x, n, s) for k, xs in sweep.items() for x in xs for n in B for s in range(12)]
    rows = pool.map(one_simulation, [(n, s, {k: x}) for k, x, n, s in jobs], chunksize=2)
    return [dict(parameter=k, value=x, **row) for (k, x, _, _), row in zip(jobs, rows, strict=True)]


def one_strategy(job):
    name, seed, rounds, M, delta, decay, polish = job
    G, terminals = load(name)
    tree = MS3_PO(
        G, terminals, M=M, rounds=rounds, K=200, delta=delta, decay=decay, polish=polish, seed=seed
    )
    return dict(
        instance=name, seed=seed, rounds=rounds, M=M, delta=delta, decay=decay, polish=polish,
        gap=gap(name, tree_cost(G, tree)),
    )  # fmt: skip


def evolution(pool):
    """20 simulations spent as independent runs, or as rounds that learn from the best tree."""
    plans = [(1, 20, 0.0), (4, 5, 0.05), (4, 5, 0.2), (20, 1, 0.05), (20, 1, 0.2)]
    jobs = [
        (n, s, *plan, decay, polish)
        for n in reversed(B) for s in range(2) for plan in plans
        for decay in ("ageing", "constant") for polish in (True, False)
    ]  # fmt: skip
    return pool.map(one_strategy, jobs, chunksize=1)


def speed(pool):
    """Seconds per simulation against graph size; run alone, not in the pool."""
    rows = []
    for name in ["b1", "b10", "b18", "c1", "c6", "c11", "c16", "d1", "d6", "d11"]:
        G, terminals = load(name)
        edges = int(np.isfinite(G).sum() // 2)
        for seed in range(3):
            start = time.perf_counter()
            simulate(G, terminals, 50, 0.15, 1.0, 0.0, 1e-3, "weighted", "ageing", False, seed)
            rows.append(
                dict(instance=name, nodes=len(G), edges=edges, steps=50, seconds=time.perf_counter() - start)
            )
    return rows


def workers(pool):
    """Wall time of 512 simulations of c1 against the number of processes, start of the processes included."""
    G, terminals = load("c1")
    rows = []
    for w in [1, 2, 4, 8, 16]:
        if w <= (os.cpu_count() or 1):
            start = time.perf_counter()
            MS3_PO(G, terminals, M=512, K=200, workers=w, seed=0)
            rows.append(dict(workers=w, simulations=512, seconds=time.perf_counter() - start))
    return rows


def mould(G, terminals, seconds, seed):
    """This solver, restarted until the time is up; the last simulation is allowed to finish."""
    end, best = time.perf_counter() + seconds, np.inf
    for s in np.random.SeedSequence(seed).spawn(10**4):
        tree = simulate(G, terminals, 200, 0.15, 1.0, 0.0, 1e-3, "uniform", "ageing", True, s)
        best = min(best, tree_cost(G, tree))
        if time.perf_counter() > end:
            return best, False


def one_rival(job):
    import rivals

    name, method, seed = job
    G, terminals = load(name)
    if method == "kou":
        rivals.kou(G, terminals)  # the first call pays for the import of NetworkX
    start = time.perf_counter()
    solve = mould if method == "mould" else getattr(rivals, method)
    cost, proven = solve(G, terminals, 20.0 if method == "cutting_planes" else 2.0, seed)
    seconds = time.perf_counter() - start
    return dict(instance=name, method=method, seed=seed, gap=gap(name, cost), proven=proven, seconds=seconds)


def compare(pool):
    """Classical algorithms against this one, single-threaded. The two that restart get 2 s, the exact one 20 s."""
    jobs = [(n, m, s) for n in C[::-1] + B for m in ("mould", "local_search") for s in range(3)]
    jobs += [(n, m, 0) for n in C[::-1] + B for m in ("cutting_planes", "shortest_paths", "kou")]
    with Pool(min(6, WORKERS), initializer=warm) as few:  # few, so that they do not slow each other
        return few.map(one_rival, jobs, chunksize=1)


def one_original(job):
    name, seed, steps = job
    run = importlib.import_module("blobstpg.algorithms.ms3_po_mt").run_single_blob_simulation
    G, terminals = load(name)
    nothing = np.full_like(G, np.inf)
    np.random.seed(seed)
    start = time.perf_counter()
    _, cost, _ = run(
        G, nothing, terminals, steps, 0.15, 1, 0.1, 1e-3, 1, False, "weighted", "vieillesse", False, 0
    )
    return dict(instance=name, seed=seed, steps=steps, gap=gap(name, cost) if name[0] in OPTIMA else "",
                seconds=time.perf_counter() - start)  # fmt: skip


def use_original():
    for module in [m for m in sys.modules if m.startswith("blobstpg")]:
        del sys.modules[module]
    sys.path.insert(0, str(Path(os.environ["BLOB_V1"]).resolve() / "src"))


def original(pool):
    """The first version (commit 64809c8), one simulation per seed, same instances and steps."""
    with Pool(WORKERS, initializer=use_original) as old:
        rows = old.map(one_original, [(n, s, 200) for n in B for s in range(20)], chunksize=1)
    with Pool(1, initializer=use_original) as old:
        rows += old.map(one_original, [(n, 0, 50) for n in ["b1", "b10", "b18", "c1", "c6", "c11", "c16"]])
    return rows


EXPERIMENTS = [quality, larger, parameters, evolution, speed, workers, compare, original]


def main():
    warm()
    names = sys.argv[1:] or [f.__name__ for f in EXPERIMENTS if f is not original]
    out = ROOT / "docs" / "data"
    out.mkdir(parents=True, exist_ok=True)
    for f in EXPERIMENTS:
        if f.__name__ not in names:
            continue
        start = time.perf_counter()
        with Pool(WORKERS, initializer=warm) as pool:
            rows = f(pool)
        with open(out / f"{f.__name__}.csv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(
                {k: f"{x:.6g}" if isinstance(x, float) else x for k, x in row.items()} for row in rows
            )
        print(f"{f.__name__}: {len(rows)} rows in {time.perf_counter() - start:.0f}s", flush=True)
    cpu = subprocess.run(["lscpu"], capture_output=True, text=True).stdout if sys.platform == "linux" else ""
    model = next((x.split(":")[1].strip() for x in cpu.splitlines() if "Model name" in x or "Nom de mod" in x), "?")
    (out / "machine.txt").write_text(f"{model}, {os.cpu_count()} threads, Python {sys.version.split()[0]}\n")


if __name__ == "__main__":
    main()
