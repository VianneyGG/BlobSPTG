"""Tune the parameters at equal computing time: Optuna's TPE sampler with Hyperband pruning.

    python night/tune.py search 300     # training graphs 0 to 59; resumes where it stopped
    python night/tune.py search2 300    # the same with the options of ``NEW``, in a study of its own
    python night/tune.py validate 5     # the best trials and the present defaults on graphs 60 to 89

One evaluation of a graph: as many simulations as fit in the time of EQUAL simulations with the
present defaults, timed just before on the same core; the result is the gap of the best tree.
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src"))

from graphs import tuning_graph  # noqa: E402

from blobstpg import tree_cost  # noqa: E402
from blobstpg.solver import simulate  # noqa: E402

EQUAL, BATCH, WORKERS = 8, 12, 12
STORAGE = f"sqlite:///{HERE.parent.parent / 'tuning.db'}"
REFERENCES = json.loads((HERE / "references.json").read_text())
DEFAULT = dict(K=200, growth=0.0, alpha=0.15, epsilon=1e-3, lifetime=100.0, sink_mode="weighted", decay="ageing")
NEW = ("current_life", "reinforcement", "gamma", "terminal_share", "width_range", "distinct_widths")
GRAPHS = {}


def run(i, c, seed):
    """Cost and processor time of one simulation; ``growth`` makes K depend on the number of nodes."""
    if i not in GRAPHS:
        GRAPHS[i] = tuning_graph(i)
    G, terminals = GRAPHS[i]
    K = max(10, round(c["K"] * (len(G) / 200) ** c["growth"]))
    extra = {k: c[k] for k in NEW if k in c}
    if extra.get("terminal_share") == "nodes":  # every node equally likely to be the sink
        extra["terminal_share"] = len(terminals) / len(G)
    start = time.process_time()
    tree = simulate(
        G, terminals, K, c["alpha"], 1.0, 0.0, c["epsilon"], c["sink_mode"], c["decay"], True, seed,
        lifetime=c["lifetime"], **extra,
    )  # fmt: skip
    return tree_cost(G, tree), time.process_time() - start


def evaluate(job):
    """Gap (%) of the best tree found by ``c`` on graph ``i`` in the time of EQUAL default simulations."""
    i, c, repeat = job
    run(i, c, 0)  # warm-up
    budget = EQUAL * np.median([run(i, DEFAULT, s)[1] for s in range(3)])
    best, spent, runs = np.inf, 0.0, 0
    while runs == 0 or spent + 0.5 * spent / runs < budget:
        cost, seconds = run(i, c, 1000 * (repeat + 1) + runs)
        best, spent, runs = min(best, cost), spent + seconds, runs + 1
    return min(100.0, 100 * (best / REFERENCES[i][2] - 1))


def pin(cores):
    os.sched_setaffinity(0, {cores.get()})


def make_pool():
    from multiprocessing import Queue

    cores = Queue()
    mine = sorted(os.sched_getaffinity(0))[:WORKERS]
    for core in mine:
        cores.put(core)
    return Pool(len(mine), pin, (cores,))


def suggest(trial):
    decay = trial.suggest_categorical("decay", ["ageing", "constant"])
    return dict(
        decay=decay,
        lifetime=trial.suggest_float("lifetime", 15, 400, log=True) if decay == "ageing" else 100.0,
        K=trial.suggest_int("K", 40, 600, log=True),
        growth=trial.suggest_float("growth", 0, 0.8),
        alpha=trial.suggest_float("alpha", 0.02, 0.8, log=True),
        epsilon=trial.suggest_float("epsilon", 1e-5, 0.1, log=True),
        sink_mode=trial.suggest_categorical("sink_mode", ["weighted", "uniform"]),
    )


def suggest_new(trial):
    """``suggest`` plus the options of ``NEW``. ``gamma`` = 1 is the linear law; the other laws lost clearly."""
    c = suggest(trial)
    c |= dict(reinforcement="power", gamma=trial.suggest_float("gamma", 0.9, 1.8))
    if trial.suggest_categorical("fading", [False, True]):
        c["current_life"] = trial.suggest_float("current_life", 20, 1000, log=True)
    if trial.suggest_categorical("wandering", [False, True]):
        c["terminal_share"] = trial.suggest_float("terminal_share", 0.7, 1)
    low = trial.suggest_float("low", 0.02, 5, log=True)
    c["width_range"] = (low, low * trial.suggest_float("spread", 1, 50, log=True))
    c["distinct_widths"] = trial.suggest_categorical("distinct_widths", [False, True])
    return c


def study(name="blob"):
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    return optuna.create_study(
        study_name=name,
        storage=STORAGE,
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(multivariate=True, group=True, n_startup_trials=30),
        pruner=optuna.pruners.HyperbandPruner(min_resource=1, max_resource=5, reduction_factor=2),
    )


def search(trials, minutes=30, name="blob", space=suggest, first=DEFAULT, csv="trials.csv", shift=0):
    import optuna

    s, end = study(name), time.time() + 60 * minutes
    order = np.random.default_rng(0).permutation(60)
    if not s.trials:
        s.enqueue_trial(dict(first))
    with make_pool() as pool:

        def objective(trial):
            c, gaps = space(trial), []
            for rung in range(60 // BATCH):
                batch = order[rung * BATCH : (rung + 1) * BATCH]
                gaps += pool.map(evaluate, [(int(i), c, r + shift) for i in batch for r in range(3)], chunksize=1)
                trial.report(float(np.mean(gaps)), rung + 1)
                if rung + 1 < 60 // BATCH and trial.should_prune():
                    raise optuna.TrialPruned
            trial.set_user_attr("config", c)
            return float(np.mean(gaps))

        s.optimize(objective, n_trials=trials, timeout=end - time.time())
    s.trials_dataframe().to_csv(HERE / csv, index=False)
    done = [t for t in s.trials if "config" in t.user_attrs]
    for t in sorted(done, key=lambda t: t.value)[:8]:
        print(f"{t.value:.3f} %", t.number, t.params)
    print(len(s.trials), "trials")


def search2(trials, minutes=60):
    start = DEFAULT | dict(gamma=1.2, fading=False, wandering=False, low=0.5, spread=2.0, distinct_widths=False)
    search(trials, minutes, "blob2", suggest_new, start, "trials2.csv", shift=50)


def validate(count, repeats=5):
    done = [t for t in study().trials if "config" in t.user_attrs]
    best = sorted(done, key=lambda t: t.value)[:count]
    configs = {"default": DEFAULT} | {f"trial {t.number}": t.user_attrs["config"] for t in best}
    rng, rows = np.random.default_rng(0), {}
    with make_pool() as pool:
        for name, c in configs.items():
            jobs = [(i, c, r) for i in range(60, 90) for r in range(repeats)]
            rows[name] = np.reshape(pool.map(evaluate, jobs, chunksize=1), (30, repeats)).mean(axis=1)
    out = {}
    for name, gaps in rows.items():
        gain = rows["default"] - gaps
        low, high = np.percentile(rng.choice(gain, (10000, 30)).mean(axis=1), [2.5, 97.5])
        print(f"{name:10} gap {gaps.mean():.3f} %  gain {gain.mean():+.3f} [{low:+.3f}, {high:+.3f}]  {configs[name]}")
        out[name] = dict(config=configs[name], gap=gaps.mean(), gain=[gain.mean(), low, high])
    (HERE / "validation.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    {"search": search, "search2": search2, "validate": validate}[sys.argv[1]](*map(int, sys.argv[2:]))
