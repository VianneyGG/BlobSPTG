"""The new defaults against the old ones, on graphs no choice was made on: writes night/fresh3.json.

    python night/confirm2.py

120 new generated graphs (330 to 449) and series D of the OR-Library, at equal computing time.
"""

import json
from pathlib import Path

import confirm
import numpy as np
import tune

HERE = Path(__file__).parent
POWER = tune.DEFAULT | dict(gamma=1.2)
SETTINGS = dict(linear=tune.DEFAULT, power=POWER, power_uniform=POWER | dict(sink_mode="uniform"))
D = [106, 220, 1565, 1935, 3250, 67, 103, 1072, 1448, 2110, 29, 42, 500, 667, 1116, 13, 23, 223, 310, 537]


def table(pool, name, ids, repeats):
    gaps = {}
    for key, c in SETTINGS.items():
        jobs = [(i, c, r + 600) for i in ids for r in range(repeats)]
        gaps[key] = np.reshape(pool.map(tune.evaluate, jobs, chunksize=1), (-1, repeats)).mean(axis=1)
        gain = gaps["linear"] - gaps[key]
        draws = np.random.default_rng(0).choice(gain, (10000, len(gain))).mean(axis=1)
        low, high = np.percentile(draws, [2.5, 97.5])
        print(f"{name} {key:14} gap {gaps[key].mean():.3f} %  gain {gain.mean():+.3f} [{low:+.3f}, {high:+.3f}]")
    return {k: [round(float(x), 5) for x in g] for k, g in gaps.items()}


def main():
    from run_experiments import load

    ids, file = range(330, 450), HERE / "references_fresh3.json"
    if not file.exists():
        with tune.make_pool() as pool:
            file.write_text(json.dumps(pool.map(confirm.reference, ids, chunksize=1)) + "\n")
    tune.REFERENCES = dict(zip(ids, json.loads(file.read_text()), strict=True))
    for k, best in enumerate(D):
        tune.GRAPHS[2000 + k], tune.REFERENCES[2000 + k] = load(f"d{k + 1}"), [0, 0, best]
    with tune.make_pool() as pool:
        gaps = dict(fresh3=table(pool, "new", ids, 5), D=table(pool, "D", range(2000, 2020), 2))
    (HERE / "fresh3.json").write_text(json.dumps(dict(settings=SETTINGS, gaps=gaps)) + "\n")


if __name__ == "__main__":
    main()
