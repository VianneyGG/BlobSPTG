"""The settings kept from ``variants.py`` and ``tune.py search2``, on graphs no choice was made on.

    python night/confirm2.py validate   # best 5 trials of search2 on graphs 60 to 89, to pick one
    python night/confirm2.py fresh      # graphs 210 to 329
    python night/confirm2.py library    # series D: 20 graphs, 1000 nodes, never used for quality before
    python night/confirm2.py seen       # series B and C: already used on 23 December, for comparison only

Every setting is compared with the defaults, at equal computing time. ``POWER`` changes one thing.
"""

import json
import sys
from pathlib import Path

import confirm
import numpy as np
import tune
from variants import interval

HERE = Path(__file__).parent
POWER = tune.DEFAULT | dict(reinforcement="power", gamma=1.2)
JOINT = json.loads((HERE / "joint.json").read_text()) if (HERE / "joint.json").exists() else None
D = [106, 220, 1565, 1935, 3250, 67, 103, 1072, 1448, 2110, 29, 42, 500, 667, 1116, 13, 23, 223, 310, 537]
SHIFT = 200  # random draws no earlier run has used


def table(pool, graphs, settings, repeats):
    gaps = {}
    for name, c in settings.items():
        jobs = [(i, c, r + SHIFT) for i in graphs for r in range(repeats)]
        gaps[name] = np.reshape(pool.map(tune.evaluate, jobs, chunksize=1), (-1, repeats)).mean(axis=1)
    for name, g in gaps.items():
        gain = gaps["default"] - g
        low, high = interval(gain)
        print(f"  {name:10} gap {g.mean():6.3f} %  gain {gain.mean():+.3f} [{low:+.3f}, {high:+.3f}]"
              f"  better {(gain > 1e-9).sum()}, worse {(gain < -1e-9).sum()}", flush=True)  # fmt: skip
    return {k: [round(float(x), 5) for x in g] for k, g in gaps.items()}


def save(name, settings, gaps):
    text = json.dumps(dict(settings=settings, gaps=gaps))
    (HERE / f"{name}.json").write_text(text + "\n")


def validate():
    done = [t for t in tune.study("blob2").trials if "config" in t.user_attrs]
    best = sorted(done, key=lambda t: t.value)[:5]
    settings = dict(default=tune.DEFAULT, tuned=confirm.CHOSEN, power=POWER)
    settings |= {f"trial {t.number}": t.user_attrs["config"] for t in best}
    with tune.make_pool() as pool:
        gaps = table(pool, range(60, 90), settings, 5)
    save("validation2", settings, gaps)


def final():
    return dict(default=tune.DEFAULT, tuned=confirm.CHOSEN, power=POWER) | (dict(joint=JOINT) if JOINT else {})


def fresh():
    file = HERE / "references_fresh2.json"
    ids = range(210, 330)
    if not file.exists():
        with tune.make_pool() as pool:
            file.write_text(json.dumps(pool.map(confirm.reference, ids, chunksize=1)) + "\n")
    tune.REFERENCES = dict(zip(ids, json.loads(file.read_text()), strict=True))
    with tune.make_pool() as pool:
        save("fresh2", final(), table(pool, ids, final(), 5))


def library(names=None, optima=None, repeats=2):
    from run_experiments import load

    names, optima = names or [f"d{i}" for i in range(1, 21)], optima or D
    ids = range(1000, 1000 + len(names))
    for i, name, best in zip(ids, names, optima, strict=True):
        tune.GRAPHS[i], tune.REFERENCES[i] = load(name), [0, 0, best]
    with tune.make_pool() as pool:
        return table(pool, ids, final(), repeats)


def seen():
    from run_experiments import OPTIMA, B, C

    save("seen2", final(), {"B": library(B, OPTIMA["b"], 5), "C": library(C, OPTIMA["c"], 5)})


if __name__ == "__main__":
    tune.REFERENCES = dict(enumerate(tune.REFERENCES))
    task = sys.argv[1]
    if task == "library":
        save("library2", final(), library())
    else:
        dict(validate=validate, fresh=fresh, seen=seen)[task]()
