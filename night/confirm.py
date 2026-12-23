"""One chosen setting against the defaults, on 120 new generated graphs, then on the OR-Library.

    python night/confirm.py fresh       # graphs 90 to 209
    python night/confirm.py library     # series B and C: used once, at the very end

``CHOSEN`` is the best trial of the validation, fixed before either run.
"""

import json
import sys
from pathlib import Path

import numpy as np
import tune
from graphs import tuning_graph

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE.parent / "scripts")]

CHOSEN = dict(
    decay="ageing", lifetime=356.0, K=60, growth=0.473, alpha=0.377, epsilon=0.026, sink_mode="uniform"
)  # fmt: skip
REPEATS = 5


def reference(i):
    from rivals import local_search

    G, terminals = tuning_graph(i)
    return [len(G), len(terminals), min(local_search(G, terminals, 1.5, s)[0] for s in (0, 1))]


def compare(pool, graphs):
    gaps = [
        np.reshape(
            pool.map(tune.evaluate, [(i, c, r) for i in graphs for r in range(REPEATS)], chunksize=1), (-1, REPEATS)
        ).mean(axis=1)
        for c in (tune.DEFAULT, CHOSEN)
    ]
    gain = gaps[0] - gaps[1]
    draws = np.random.default_rng(0).choice(gain, (10000, len(gain))).mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    print(
        f"{len(gain)} graphs: default {gaps[0].mean():.3f} %, chosen {gaps[1].mean():.3f} %, "
        f"gain {gain.mean():+.3f} [{low:+.3f}, {high:+.3f}], better on {(gain > 0).sum()}, worse on {(gain < 0).sum()}"
    )
    return [[float(x) for x in g] for g in gaps]


def fresh():
    file = HERE / "references_fresh.json"
    if not file.exists():
        with tune.make_pool() as pool:
            file.write_text(json.dumps(pool.map(reference, range(90, 210), chunksize=1)) + "\n")
    tune.REFERENCES += json.loads(file.read_text())
    with tune.make_pool() as pool:
        both = compare(pool, range(90, 210))
    (HERE / "fresh.json").write_text(json.dumps(dict(chosen=CHOSEN, default_gap=both[0], chosen_gap=both[1])) + "\n")


def library():
    from run_experiments import OPTIMA, B, C, load

    names = B + C
    for k, name in enumerate(names):
        tune.GRAPHS[1000 + k] = load(name)
    tune.REFERENCES = {1000 + k: [0, 0, OPTIMA[name[0]][int(name[1:]) - 1]] for k, name in enumerate(names)}
    out = {}
    with tune.make_pool() as pool:
        for series, ids in (("B", range(1000, 1018)), ("C", range(1018, 1038))):
            print("series", series, end=": ")
            out[series] = compare(pool, ids)
    (HERE / "library.json").write_text(json.dumps(dict(names=names, chosen=CHOSEN, gaps=out)) + "\n")


if __name__ == "__main__":
    {"fresh": fresh, "library": library}[sys.argv[1]]()
