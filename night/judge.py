"""Compare a candidate solver with the reference, alternating the two on the same graphs and seeds.

    python night/judge.py REFERENCE_SRC CANDIDATE_SRC [--quick]

Accepted when the mean gain is at least 10 %, no graph is more than 5 % slower, and every tree is
the same after EARLY steps, and the final trees are not dearer on average. Rounding errors of 1e-13
are amplified by the model itself: after 200 steps two exact solvers can disagree on some trees.
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
from graphs import SPEED

RUNS, STEPS, SEEDS, EARLY = 5, 200, 12, 60


def package(name, src):
    folder = Path(src).resolve() / "blobstpg"
    spec = importlib.util.spec_from_file_location(
        name, folder / "__init__.py", submodule_search_locations=[str(folder)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return importlib.import_module(name + ".solver")


def grow(solver, G, terminals, seed, steps=STEPS):
    start = time.perf_counter()
    tree = solver.simulate(G, terminals, steps, 0.15, 1.0, 0.0, 1e-3, "weighted", "ageing", False, seed)
    return time.perf_counter() - start, tree


def main():
    solvers = [package("reference", sys.argv[1]), package("candidate", sys.argv[2])]
    quick = "--quick" in sys.argv
    gains, slowest, identical, late, trees, costs = [], np.inf, 0, 0, 0, []
    for name, (G, terminals) in SPEED.items():
        if quick and name == "dense500":
            continue
        first = [grow(s, G, terminals, 0)[0] for s in solvers]  # warm-up, compilation included
        seconds = np.array([[grow(s, G, terminals, r)[0] for s in solvers] for r in range(RUNS)])
        reference, candidate = np.median(seconds, axis=0)
        gain = 1 - candidate / reference
        gains.append(gain)
        same = 0
        seeds = range(3 if quick or name == "dense500" else SEEDS)
        for seed in seeds:
            a, b = (grow(s, G, terminals, seed, EARLY)[1] for s in solvers)
            same += np.array_equal(np.isfinite(a), np.isfinite(b)) and np.allclose(a, b, rtol=1e-6)
            a, b = (grow(s, G, terminals, seed)[1] for s in solvers)
            late += np.array_equal(np.isfinite(a), np.isfinite(b))
            a, b = (np.where(np.isfinite(t), G, 0).sum() / 2 for t in (a, b))
            costs.append(b / a if a and b else np.nan if a == b else np.inf if a else 0)
        identical, trees = identical + same, trees + len(seeds)
        print(
            f"{name:10} {1000 * reference:8.1f} ms -> {1000 * candidate:8.1f} ms  gain {100 * gain:6.1f} %"
            f"  same early {same}/{len(seeds)}  first call {1000 * first[1]:.0f} ms"
        )
    slowest = min(gains)
    print(
        f"mean gain {100 * np.mean(gains):.1f} %, worst {100 * slowest:.1f} %, "
        f"same early {identical}/{trees}, same final {late}/{trees}, cost x{np.nanmean(costs):.4f}"
    )
    fast = np.mean(gains) >= 0.10 and slowest >= -0.05
    print(
        "SPEED OK" if fast else "SPEED NOT ENOUGH",
        "| SAME" if identical == trees and np.nanmean(costs) < 1.005 else "| DIFFERENT",
    )


if __name__ == "__main__":
    main()
