# Night run journal, 22 to 23 December 2026

Goal: make the solver faster and tune its parameters. Everything runs on one PC.
This file is updated and pushed at the end of every round, so the work can resume from here.

## Setup

- Branch `optim/night`, based on `main` (0987675).
- Workspace `~/Projects/blob-optim`: `.venv` (all tools), `lead` (this branch), one worktree per agent.
- The JS tests need Node on the PATH.
- Start: 02:00 Paris time.

## Rules

- Speed: median of 5 runs on 6 graphs. Keep a change if the mean gain is at least 10 %, no graph is
  more than 5 % slower, pressures agree to 1e-8 and the tests pass.
- Agents cannot change the measuring script. The lead re-measures every claim.
- Tuning: 60 generated graphs for training, 30 others for validation. OR-Library series B and C are
  used once, at the very end.
- Never use a recursive forced delete. Keep each command under 2 minutes, or run it in the background.
- If a commit or push is refused with "repeat the identical call once", repeat it unchanged.

## Loop

1. One Haiku agent makes a small try on each track: system preparation, graph reduction,
   warm-started approximate solve, compiled loop (Numba).
2. Up to 4 Haiku agents, one per track still alive, 3 tries each.
3. The lead re-measures, fixes, tests, and merges what is confirmed.
4. Results and failures are written here and given to the next round.
5. Once speed is stable: Optuna (TPE + Hyperband), stored in SQLite, resumable.
6. Final measurement on B and C, figures, pull request.

Stop after 2 rounds in a row without a confirmed 10 % gain, after 5 rounds, or at 07:00.

## Rounds

### Bench (02:05)

`night/judge.py` alternates reference and candidate on 6 generated graphs. Reference against itself:
-0.0 to 0.8 % per graph, 63/63 identical trees, so a 10 % gain is well above the noise.
Reference: 91, 305, 541, 1297, 81 and 221 ms (200 steps).

The computer was found unplugged at 02:00 with 50 % of battery. Heavy runs come last and stop at 15 %.

### Round 1, simple explorations (02:06 to 02:14), one agent

Mean gain in quick mode, on 5 graphs. A and D re-measured by the lead, B and C as reported by the agent.

| Track | Mean | Worst | Outcome |
|---|---|---|---|
| A. Fixed sparsity pattern, alive nodes only | 3.7 % | -5.6 % | not enough alone: the factorisation dominates |
| B. Dead ends and chains removed, in Python | -67.8 % | -113.9 % | the Python loop costs more than the solve |
| C. Conjugate gradient, warm start | -254.7 % | -376.9 % | dropped |
| D. Dense Cholesky in Numba up to 150 nodes | 19.6 % | -9.2 % | +58 % on small graphs, nothing on large ones |

Lessons. After 100 steps a network of 500 nodes is close to a tree (100 to 170 independent cycles), so
a sparse elimination in a good order is almost linear: this does what B wanted, without its loop.
Fixing one node to zero for good, whatever the sink, only shifts the pressures and keeps the same matrix pattern.
Final widths drift between exact solvers (rounding), so the judge now compares the trees after 60
steps to 1e-6 and the mean final cost.

### Round 2, three agents in parallel (02:16 to 02:29)

All numbers re-measured by the lead with the full judge, except the sparse factorisation (agent's run).

| Track | Mean | Worst | Outcome |
|---|---|---|---|
| Numpy and scipy only: grounded node, dense Cholesky below 300 nodes | 23.5 % | 3.5 % | kept, used when Numba is missing |
| Whole loop in Numba, nodes of degree 5 or less eliminated, dense core | 70.0 % | 39.9 % | kept |
| Sparse LDL^T in Numba, order kept while edges disappear | 63.6 % | 53.7 % | not merged as is; better than the loop on large boards (81 ms against 135), goes to round 3 |

Kept state: 71 % mean, worst 39.5 %, 63/63 same trees, 27 tests. Times: 8, 107, 208, 326, 5 and 139 ms.

Lessons. Banded solvers, reverse Cuthill-McKee and other `splu` options bring nothing.
Numba's cache breaks when one source file is imported under two package names: the judge now runs each
version in its own process. Drawing the sinks in one call gives the same draws and saves 4 ms.
What is left: the n x n matrix scanned at every step, and the dense core of the first 30 steps.

### Round 3, three agents in parallel (02:28 to 02:38)

Python gains are over the state kept after round 2, re-measured by the lead for the kept version.

| Track | Mean | Worst | Outcome |
|---|---|---|---|
| Elimination plan (minimum degree) kept while edges disappear, dense core by Cholesky | 52.1 % | 36.4 % | kept |
| Low-degree elimination without a plan, Cholesky core, live nodes only | 22.9 % | -1.7 % | replaced by the line above |
| Browser engine: low-degree elimination, dense or sparse tables (agent's run) | 61.1 % | 45.2 % | not merged yet: two solvers in one file, the plan should be ported instead |

Kept state: 4, 36, 103, 202, 3 and 33 ms. 27 tests.

Lessons. On dense graphs nearly all the time is the Cholesky of the core (260 to 430 nodes) during the
first 50 steps. On the large board the plan itself costs 2 ms each time it is rebuilt.

### Round 4, three agents in parallel (02:40 to 02:50)

| Track | Mean | Worst | Outcome |
|---|---|---|---|
| Smaller core (denser stop rule), symmetric storage | 21 % | 8.4 % | kept |
| Conjugate gradient while the core is large | 18 % | -2.5 % | kept: 40 % on medium500, 53 % on dense500 |
| Browser engine: same plan as in Python | 82.0 % | 61.7 % | kept: 8, 63, 198, 4 and 67 ms instead of 22, 707, 1090, 19 and 1396 |

The two Python tracks together, re-measured: mean 22.5 %, worst -0.1 % over round 3. The agent's tolerance
of 1e-10 changed 4 final trees out of 63; 1e-12 changes none and costs nothing.
Numba's LAPACK is faster than scipy's here, so no direct call.

The ageing speed is now a parameter (`lifetime`, 100 by default), so that it can be tuned.

Total over the starting point, full judge: mean gain 90.9 %, worst 85.8 %, 63/63 same final trees.
93 -> 3.6 ms, 309 -> 44, 535 -> 58, 1215 -> 100, 90 -> 4.1, 223 -> 28.

### Hyperparameters (02:53 to 03:14)

`night/tune.py`: 300 trials (89 stopped early), 60 training graphs, 3 repeats, equal computing time.

- Training: 3.05 % with the defaults, 2.01 % for the best trial.
- Validation, 30 graphs, best five trials: gains of 0.36 to 0.51 points, but every interval includes 0.
- So one setting was fixed (the best of the validation, trial 268, rounded) and tried on 120 new graphs:
  3.58 % to 2.36 %, gain 1.22 [0.78, 1.70], better on 69, worse on 35.
- Final test, run once. Series B: 1.49 % to 0.94 %, gain 0.55 [0.13, 1.05].
  Series C: 5.86 % to 6.08 %, gain -0.21 [-1.75, 1.52], better on 5 graphs, worse on 15.

By kind, on the 120 new graphs: boards +1.80, 1.25 edges per node +1.36, 2 edges +1.21,
5 edges +0.21 (interval includes 0). Series C goes up to 25 edges per node, beyond the training graphs.

Decision: the defaults do not change. The setting is documented for sparse graphs.
Not done: tuning on dense graphs. It would need a new test set, since C has now been seen.

### Stop (03:15)

The computer stayed on battery: 17 % left, close to the 15 % limit set at the start. Round 5 was not run that night.

### Round 5, on mains (23 December), by the lead alone

On mains the starting point itself is about twice as fast, so times are not comparable with the rounds
above; gains are. Gains over the state kept after round 4, full judge.

| Step, cumulated | Mean | Worst | Outcome |
|---|---|---|---|
| Matrix stored in elimination order with the list of cells to update, connectivity check that stops early | 23.3 % | 20.0 % | kept |
| Conjugate gradient with a symmetric Gauss-Seidel preconditioner (Eisenstat's trick) | 26.9 % | 17.1 % | kept: iterations halved, but it was used too often on sparse500 |
| Switch between the two solvers re-tuned, less copying | 32.7 % | 21.0 % | kept: 1.4, 10.7, 18.9, 34.8, 1.2 and 8.8 ms |

63/63 same trees, early and final. Pressures agree with a dense solve to 2e-10 or better on 120 random cases.

Parallel runs. With such short simulations, `workers` no longer helped: 512 simulations of c1 took 2.1 s with
one process and 2.0 s with 16, spent copying matrices. Simulations now travel in batches that send back only
their best tree: 1.6 s with one process, 0.37 s with 16, same result.

All of `docs/data/`, the figures, the page and the notebook were then measured again, first version and rivals
included. The hyperparameter search was not run again; its equal-time comparison dates from round 4.

## Changes to the model, 25 December 2026

Six ideas from the to-do list, each an option of `MS3_PO`. The defaults give the same trees as before, bit for bit
(80 simulations compared). Measured on a two-core cloud machine, at equal computing time (8 default simulations),
with the method of `night/tune.py`.

| Idea | Option | Outcome |
|---|---|---|
| Current decreasing exponentially | `current_life` | no clear effect at 50 steps or more; at 25 the tubes fall under `epsilon` and no tree is left |
| Other reinforcement functions | `reinforcement`, `gamma` | **power law, exponent about 1.2: gap halved**; below 1, saturating and log: clearly worse |
| Sink in any node | `terminal_share=len(terminals) / len(G)` | much worse: 3.0 % to 10.8 % |
| Probability of a terminal sink | `terminal_share` | the closer to 1 the better; 0.9 still loses 0.8 points |
| Bounds of the random starting width | `width_range` | no gain from 0.05 to 10 |
| One random width per tube | `distinct_widths` | no gain; slightly worse with very wide bounds |

`night/variants.py` (60 training graphs, 3 repeats, 34 lines per setting in `variants.csv`). The control, same setting
and other draws, moves by 0.04 to 0.06 points; intervals are about 0.3 wide on each side. With the draws it was picked
on, the setting of 23 December scores 2.09 %; with new ones, 2.32 %. Every run here uses new draws.
Around that setting, no idea helps: its larger `alpha` and `epsilon` already cut thin tubes early.

A power law above 1 favours wide tubes: a tube that carries twice the flow gains 2^1.2 = 2.3 times as much.

`tune.py search2`: 400 trials with all options free. The best eight all have an exponent of 1.24 to 1.26, a constant
current, terminal sinks only and one width for all tubes. Training: 1.37 %.

Confirmation, run once (`night/confirm2.py`). `power` is the defaults with an exponent of 1.2; `joint` is a rounded
version of the best trial of the validation; `tuned` is the setting of 23 December.

| Graphs | Defaults | `tuned` | `power` | `joint` | Gain of `power`, 95 % interval |
|---|---|---|---|---|---|
| 120 new generated graphs | 3.57 % | 2.80 % | 1.74 % | 1.74 % | 1.50 to 2.20 points |
| Series D, 1000 nodes, never used for quality before | 5.70 % | 7.08 % | 4.90 % | 5.72 % | -0.14 to 1.88 |
| Series B (already seen) | 1.39 % | 1.26 % | 0.78 % | 0.81 % | 0.05 to 1.28 |
| Series C (already seen) | 6.04 % | 6.36 % | 4.81 % | 5.03 % | -0.01 to 2.37 |

By kind, on the new graphs, `power` gains 3.1 points on boards, 0.9, 1.3 and 1.4 with 1.25, 2 and 5 edges per node.

## What was kept, 27 to 29 December

The exponent stays as `gamma`, 1.2 by default. The other options are removed; the code and the scripts that measured
them (`night/variants.py`, the first `night/confirm2.py`, `search2`) are in commit 8aaffda.

With the exponent, drawing the sink uniformly became better than the weighted draw, which the joint search had
missed. At equal time, 5 repeats: 1.71 % to 1.18 % on graphs 0 to 89, 1.77 % to 1.48 % on graphs 210 to 329. K = 100
is worse, K = 400 brings nothing. With uniform sinks, on graphs 0 to 89: 1.62 % for an exponent of 1.1, 1.35 % for
1.15, 1.25 % for 1.2, 1.24 % for 1.25, 1.32 % for 1.3 and 1.58 % for 1.4. So 1.2 stays.

Final test (`night/confirm2.py`), run once, on 120 graphs no choice was made on and on series D. The exponent had
been measured on D before, the uniform sink had not.

| Graphs | Before | Exponent 1.2 | And uniform sink | Gain, 95 % interval |
|---|---|---|---|---|
| 330 to 449 | 3.13 % | 1.77 % | 1.39 % | 1.40 to 2.11, better on 98, worse on 9 |
| Series D | 5.60 % | 4.90 % | 4.61 % | 0.54 to 1.49, better on 15, worse on 1 |

Both are the new defaults, in Python and in the browser. With `gamma=1` and weighted sinks the trees are those of
the version of 23 December, bit for bit. The quality tables, figures, page and notebook were measured again on a
two-core cloud machine, rivals included; `speed`, `workers` and `original` date from 23 December on the laptop,
since a step does not cost more with the exponent.
Not done: every terminal as the sink within one step; dense graphs with many terminals, still 10 to 14 % above.
