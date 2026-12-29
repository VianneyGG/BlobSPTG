# BlobSPTG

**A slime mould that draws short networks: a flow model of *Physarum polycephalum* applied to the Steiner tree problem, playable in the browser and measured against classical algorithms.**

<p align="center"><img src="media/growth.gif" alt="Yellow tubes cover a graph, then all die except a tree that joins the seven orange terminals." width="560"></p>

Given a graph and a few *terminals*, the Steiner tree problem asks for the cheapest tree that joins them, through any other nodes. It is NP-hard. The mould approaches it with a simple physical rule: tubes that carry flow widen, the others die.

- **Play with it:** open [`index.html`](index.html) in a browser (no build step, no server). Draw a graph, let the mould grow, compare with the exact optimum.
- **See the measurements:** [`notebooks/analysis.ipynb`](notebooks/analysis.ipynb) draws every figure from the tables in `docs/data/`.

## Results

*Gap* is the extra cost over the published optimum, on the OR-Library graphs: series B (18 graphs, 50 to 100 nodes) and C (20 graphs, 500 nodes).

- **One simulation ends 4.0% above the optimum on series B, and 2.1% with the final step added here.** The best of 20 is at 0.5%.
- **Restarted for 2 seconds, the mould is at 0.04% on B and 2.9% on C.** The compiled solver fits several hundred simulations in that time on the small graphs.
- **Classical algorithms still do better for the time spent.** The shortest-path heuristic of 1980 is at 0.5% on B in 0.01 s, and at 1.6% on C in 0.2 s. A plain local search is at 0.0% and 0.4% in the same 2 seconds.
- **The mould is weakest on dense graphs with many terminals**: 10 to 14% above the optimum on C graphs with 12,500 edges and 83 terminals or more, best of 10 simulations.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/convergence_dark.svg">
    <img src="assets/convergence.svg" alt="Mean gap to the optimum against the number of simulations. The mould alone goes from 4.0% with one simulation to 0.8% with fifty; with the final step, from 2.1% to 0.3%." width="700">
  </picture>
</p>

## The algorithm

MS³-PO, *multiple sources, single sink Physarum optimisation*, comes from [Sun (2019)](https://arxiv.org/abs/1903.08926). Every edge is a tube of width `D` and length `c`. At each step:

1. draw one terminal as the sink; every other terminal injects one unit of flow;
2. solve Kirchhoff's law for the pressures `p`: one sparse linear system;
3. compute the flow `Q = D / c * |p_u - p_v|` and update `D <- α Q^γ + (what the tube keeps)`;
4. cut the tubes thinner than `ε`, and those that no longer reach the terminals.

After `K` steps the widest spanning tree is kept and its dead ends are pruned. The whole thing is repeated `M` times and the cheapest tree wins.

Four things differ from the paper:

- **Reinforcement** (`gamma=1.2`): the paper has `γ = 1`. A little more favours the wide tubes: one refined simulation goes from 3.0% to 2.1%.
- **Sink** (`sink_mode="uniform"`): every terminal is as likely to be the sink. `"weighted"` is the rule used before.
- **Final step** (`polish`): rebuild the cheapest tree on the nodes the mould kept. The mould picks good nodes, not always the cheapest edges between them.
- **Ageing** (`decay="ageing"`): tubes keep part of their width at first, and less and less with time. `decay="constant"` is the rule of the paper. For one simulation, ageing is better (2.1% against 7.1% refined); over 50 simulations, 0.3% against 0.7%.

The paper also reinforces the best tree from one round to the next. It is implemented (`rounds`, `delta`), but once the final step is on, it made no clear difference at 20 simulations.

## Comparison with other algorithms

Everything in this figure ran on the same machine, on one thread. The mould and the local search restart for 2 seconds per graph. The code of the rivals is in [`scripts/rivals.py`](scripts/rivals.py).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/compare_dark.svg">
    <img src="assets/compare.svg" alt="Mean gap on the B and C instances. Kou et al.: 3.4% and 6.0%. Shortest paths: 0.5% and 1.6%. Mould: 0.04% and 2.9%. Local search: 0% and 0.4%." width="820">
  </picture>
</p>

| Method | Gap on B | Time on B | Gap on C | Time on C |
|---|---:|---:|---:|---:|
| Kou, Markowsky, Berman (1981) | 3.4% | 0.004 s | 6.0% | 0.3 s |
| Shortest paths, Takahashi and Matsuyama (1980) | 0.5% | 0.01 s | 1.6% | 0.2 s |
| Mould, this project | 0.04% | 2 s | 2.9% | 2 s |
| Local search, restarted | 0.0% | 2 s | 0.4% | 2 s |
| Directed cuts, exact (Wong, 1984) | proven on 18 of 18 | 0.2 s | proven on 16 of 20 | 8 s |

The best programs of 2022-2023 are much further ahead. These are the authors' figures, on other machines; neither program was run here.

- **Heuristic:** [Pajor, Uchoa and Werneck](https://arxiv.org/abs/1412.2787) (2014, published in 2017) report the optimum on every B graph in 0.004 s on average, and on every C graph in 0.05 s (16 iterations, tables 8 and 9).
- **Exact:** SCIP-Jack with the reductions of [Rehfeldt and Koch](https://doi.org/10.1007/s10107-021-01757-5) (2021, in print 2023) is reported to beat the previous best solvers on many benchmark sets.

The paper behind MS³-PO reports 0.03% on series B, with up to a million evaluations per graph. The runs here use a few thousand steps, so the two numbers are not comparable.

## What was wrong in the first version

| Problem | Effect |
|---|---|
| Withering dead ends were pinned to the pressure of the sink | They drew flow and stayed alive: 16.9% above the optimum per simulation on B, 9.2% once fixed |
| Parallel simulations shared one random state (Linux, up to Python 3.13) | Eight runs gave eight times the same tree |
| The best tree was never passed to the next round | The evolution mode had no effect |
| `MS3_PO` ignored `M` | Only one simulation was run |

A step is now 69 to 184 times faster than in the first version, depending on the graph. Three things make most of the difference: edge lists instead of dense matrices, a step loop compiled with Numba that keeps the elimination order of the linear system from one step to the next, and conjugate gradient on dense graphs. The final trees are the same with and without the compiled loop on the 63 runs used to check it. The log of this work, with what failed, is in [`docs/night/JOURNAL.md`](docs/night/JOURNAL.md).

### How the defaults were chosen

Two changes to the model cut the gap by about half, for the same computing time: tubes widen with `Q^1.2` instead of `Q`, and the sink is drawn uniformly among the terminals. They were chosen on generated graphs, then tested on 120 new ones and on series D.

| Graphs | Before | `Q^1.2` | `Q^1.2` and uniform sink | Gain, 95% interval |
|---|---|---|---|---|
| 120 new generated graphs | 3.13% | 1.77% | 1.39% | 1.40 to 2.11 points |
| OR-Library D, 20 graphs, 1000 nodes | 5.60% | 4.90% | 4.61% | 0.54 to 1.49 points |

Five other ideas were tried and dropped: a current that fades with time, a sink outside the terminals, saturating and logarithmic laws, other bounds for the starting widths, and one random width per tube. So was the setting found by the first Bayesian search, which only helped on sparse graphs. The numbers are in the [journal](docs/night/JOURNAL.md).

To get the rule of the paper back: `MS3_PO(G, terminals, gamma=1, sink_mode="weighted", decay="constant")`.

## Use it

```bash
git clone https://github.com/VianneyGG/BlobSPTG.git
cd BlobSPTG
pip install -e .[fast]    # without [fast] it works too, more slowly: no Numba
```

```python
from blobstpg import MS3_PO, load_stein, tree_cost

G, terminals = load_stein("data/steinb1.txt")  # cost matrix, np.inf where there is no edge
tree = MS3_PO(G, terminals, M=20, workers=4, seed=0)
print(tree_cost(G, tree))  # 82.0, the optimum
```

The desktop version, in pygame:

```bash
pip install -e .[gui]
python -m blobstpg.gui_pygame
```

## Repo map

```
src/blobstpg/    solver.py (the algorithm), compiled.py (its fast loop), graph.py (graphs and files), gui_pygame.py
index.html       the playground and the story; assets/ holds its engine, styles and figures
notebooks/       analysis.ipynb, every figure
scripts/         run_experiments.py (writes docs/data/), rivals.py, build_instances.py, bench_engine.js
night/           measuring script and parameter search of the second pass
data/            78 graphs of the OR-Library (J. E. Beasley): series B, C, D, E
tests/           the solver, and the browser engine against the solver
```

## Reproduce

```bash
pip install -e .[analysis,dev]
pytest                                   # the browser tests need Node
python scripts/run_experiments.py        # rewrites docs/data/, a few minutes on 18 cores
jupyter nbconvert --to notebook --execute --inplace notebooks/analysis.ipynb
```
