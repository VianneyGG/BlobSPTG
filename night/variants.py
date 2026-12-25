"""One idea at a time around two settings, at equal computing time, on the training graphs.

    python night/variants.py            # writes night/variants.csv

Same measure as ``tune.py``: gap of the best tree found in the time of 8 default simulations. The two
settings are the defaults and the one tuned for sparse graphs (``confirm.CHOSEN``). ``control`` is the
setting itself with other random draws: differences of its size mean nothing.
"""

import csv
from pathlib import Path

import numpy as np
import tune
from confirm import CHOSEN

HERE = Path(__file__).parent
GRAPHS, REPEATS = range(60), 3
FRESH = 50  # not the draws CHOSEN was picked on: with those it looks 0.2 points better than it is
VARIANTS = (
    [("current", dict(current_life=x)) for x in (25, 50, 100, 200, 400)]
    + [("law", dict(reinforcement="power", gamma=x)) for x in (0.5, 0.7, 0.85, 1.07, 1.15, 1.22, 1.3, 1.45, 1.6)]
    + [("law", dict(reinforcement="saturating", gamma=x)) for x in (1.0, 1.5, 2.0)]
    + [("law", dict(reinforcement="log"))]
    + [("sink", dict(terminal_share=x)) for x in (0.0, "nodes", 0.25, 0.5, 0.75, 0.9)]
    + [("bounds", dict(width_range=x)) for x in ((0.05, 0.1), (0.1, 1), (0.1, 10), (5, 10))]
    + [
        ("distinct", dict(width_range=x, distinct_widths=True))
        for x in ((0.9, 1.1), (0.5, 1), (0.1, 1), (0.01, 1), (0.1, 10))
    ]
)


def gaps(pool, c, shift=FRESH):
    jobs = [(i, c, r + shift) for i in GRAPHS for r in range(REPEATS)]
    return np.reshape(pool.map(tune.evaluate, jobs, chunksize=1), (-1, REPEATS)).mean(axis=1)


def interval(gain):
    draws = np.random.default_rng(0).choice(gain, (10000, len(gain))).mean(axis=1)
    return np.percentile(draws, [2.5, 97.5])


def main():
    rows = []
    with tune.make_pool() as pool:
        for base, setting in (("default", tune.DEFAULT), ("tuned", CHOSEN)):
            reference = gaps(pool, setting)
            for idea, change in [("control", {})] + VARIANTS:
                found = gaps(pool, setting | change, shift=FRESH if change else 2 * FRESH)
                gain = reference - found
                low, high = interval(gain)
                rows.append(
                    dict(base=base, idea=idea, change=" ".join(f"{k}={v}" for k, v in change.items()),
                         gap=found.mean(), gain=gain.mean(), low=low, high=high,
                         better=(gain > 1e-9).sum(), worse=(gain < -1e-9).sum())
                )  # fmt: skip
                print(" ".join(f"{x:.3f}" if isinstance(x, float) else str(x) for x in rows[-1].values()), flush=True)
    with open(HERE / "variants.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: f"{x:.4g}" if isinstance(x, float) else x for k, x in row.items()} for row in rows)


if __name__ == "__main__":
    main()
