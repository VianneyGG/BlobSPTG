from pathlib import Path

import numpy as np
import pytest

from blobstpg import MS3_PO, adjacency, load_stein, solver, tree_cost
from blobstpg.solver import pressures, reinforce, sink_probabilities

DATA = Path(__file__).parent.parent / "data"


def edges_of(tree):
    return {(int(a), int(b)) for a, b in zip(*np.nonzero(np.triu(np.isfinite(tree), 1)), strict=True)}


def assert_steiner_tree(G, terminals, tree):
    """Connected, acyclic, made of edges of G, spans the terminals, and has no useless leaf."""
    edges = edges_of(tree)
    assert edges and all(np.isfinite(G[e]) for e in edges)
    nodes = {x for e in edges for x in e}
    assert terminals <= nodes
    assert len(edges) == len(nodes) - 1
    reached, frontier = set(), {next(iter(terminals))}
    while frontier:
        reached |= frontier
        frontier = {b for e in edges for a, b in (e, e[::-1]) if a in reached} - reached
    assert reached == nodes
    degree = {x: sum(x in e for e in edges) for x in nodes}
    assert all(x in terminals for x, d in degree.items() if d == 1)


@pytest.mark.parametrize("polish", [False, True])
@pytest.mark.parametrize("decay", ["ageing", "constant"])
@pytest.mark.parametrize("name", ["steinb3", "steinb12"])
def test_result_is_a_steiner_tree(name, decay, polish):
    G, terminals = load_stein(DATA / f"{name}.txt")
    assert_steiner_tree(G, terminals, MS3_PO(G, terminals, K=150, decay=decay, polish=polish, seed=0))


def test_star_goes_through_the_steiner_point():
    # Terminals 0, 1, 2 on a triangle of cost 1.9, or all through node 3 at cost 1 each.
    G = adjacency(4, [(0, 1, 1.9), (1, 2, 1.9), (0, 2, 1.9), (0, 3, 1), (1, 3, 1), (2, 3, 1)])
    tree = MS3_PO(G, {0, 1, 2}, M=5, K=200, seed=0)
    assert edges_of(tree) == {(0, 3), (1, 3), (2, 3)}


def test_finds_the_known_optimum():
    G, terminals = load_stein(DATA / "steinb1.txt")
    assert tree_cost(G, MS3_PO(G, terminals, M=10, K=200, seed=0)) == 82


def test_pressures_match_a_dense_solve():
    rng = np.random.default_rng(0)
    G, terminals = load_stein(DATA / "steinb8.txt")
    n, t = len(G), np.array(sorted(terminals))
    u, v = np.nonzero(np.triu(np.isfinite(G), 1))
    g = rng.uniform(0.01, 1, len(u))
    L = np.zeros((n, n))
    for a, b, x in zip(u, v, g, strict=True):
        L[a, a] += x
        L[b, b] += x
        L[a, b] -= x
        L[b, a] -= x
    inflow = np.zeros(n)
    inflow[t] = 1
    rest = np.arange(n) != t[0]
    expected = np.zeros(n)
    expected[rest] = np.linalg.solve(L[np.ix_(rest, rest)], inflow[rest])
    np.testing.assert_allclose(pressures(n, u, v, g, t, t[0]), expected, rtol=1e-9)


def test_a_sink_that_is_no_terminal_collects_every_unit():
    G, terminals = load_stein(DATA / "steinb8.txt")
    t = np.array(sorted(terminals))
    u, v = np.nonzero(np.triu(np.isfinite(G), 1))
    g = np.random.default_rng(0).uniform(0.01, 1, len(u))
    sink = next(x for x in range(len(G)) if x not in terminals)
    p = pressures(len(G), u, v, g, t, sink)
    q = g * (p[u] - p[v])
    out = np.bincount(u, q, len(G)) - np.bincount(v, q, len(G))
    expected = np.zeros(len(G))
    expected[t] = 1
    expected[sink] = -len(t)
    np.testing.assert_allclose(out, expected, atol=1e-9)


def test_reinforcement_laws():
    q = np.array([0.0, 1.0, 4.0])
    np.testing.assert_allclose(reinforce(q, "linear", 2), q)
    np.testing.assert_allclose(reinforce(q, "power", 0.5), [0, 1, 2])
    np.testing.assert_allclose(reinforce(q, "saturating", 0.5), [0, 1 / 2, 2 / 3])
    np.testing.assert_allclose(reinforce(q, "log", 1), np.log([1, 2, 5]))


def test_weighted_sink_prefers_short_neighbourhoods():
    G = adjacency(4, [(0, 1, 1), (1, 2, 3), (2, 3, 6)])
    # Incident lengths of 0, 2 and 3 are 1, 9 and 6: the probabilities swap the extremes.
    np.testing.assert_allclose(sink_probabilities(G, np.array([0, 2, 3]), "weighted"), [9 / 16, 1 / 16, 6 / 16])


def test_parallel_runs_are_reproducible_and_distinct():
    G, terminals = load_stein(DATA / "steinb18.txt")
    kwargs = dict(K=60, polish=False, seed=3)
    one = MS3_PO(G, terminals, M=1, **kwargs)
    alone = MS3_PO(G, terminals, M=6, workers=1, **kwargs)
    spread = MS3_PO(G, terminals, M=6, workers=3, **kwargs)
    np.testing.assert_array_equal(alone, spread)
    # With one shared random state, as in the first version, six runs were worth one.
    assert tree_cost(G, alone) < tree_cost(G, one)


def test_more_rounds_never_cost_more():
    G, terminals = load_stein(DATA / "steinb6.txt")
    costs = [tree_cost(G, MS3_PO(G, terminals, K=100, rounds=r, seed=1)) for r in (1, 3, 6)]
    assert costs == sorted(costs, reverse=True)


def test_ignores_a_component_without_terminals_and_reports_split_terminals():
    G = adjacency(5, [(0, 1, 1), (1, 2, 1), (3, 4, 1)])
    assert edges_of(MS3_PO(G, {0, 2}, K=20, seed=0)) == {(0, 1), (1, 2)}
    assert tree_cost(G, MS3_PO(G, {0, 3}, K=20, seed=0)) == np.inf


def test_step_callback_follows_the_run_to_the_final_tree():
    G, terminals = load_stein(DATA / "steinb1.txt")
    steps = []
    tree = MS3_PO(G, terminals, K=30, seed=0, step_callback=lambda M, k: steps.append((k, len(edges_of(M)))))
    assert [k for k, _ in steps] == [0, 10, 20, 30, 31]
    assert steps[0][1] == 63 and steps[-1][1] == len(edges_of(tree))


@pytest.mark.parametrize("decay", ["ageing", "constant"])
@pytest.mark.parametrize("name", ["b1", "b18", "c5"])
def test_compiled_loop_matches_the_plain_one(name, decay, monkeypatch):
    pytest.importorskip("numba")
    G, terminals = load_stein(DATA / f"stein{name}.txt")
    options = dict(K=40, rounds=2, decay=decay, polish=False, mu=0.5, lifetime=50, seed=3)
    fast = MS3_PO(G, terminals, **options)
    monkeypatch.setattr(solver, "compiled", None)
    assert np.allclose(MS3_PO(G, terminals, **options), fast, rtol=1e-7)


VARIANTS = [
    dict(current_life=30),
    dict(reinforcement="power", gamma=0.7),
    dict(reinforcement="power", gamma=1.3),
    dict(reinforcement="saturating", gamma=1.5),
    dict(reinforcement="log"),
    dict(terminal_share=0.0),
    dict(terminal_share=0.5),
    dict(width_range=(0.1, 5)),
    dict(distinct_widths=True),
    dict(
        current_life=60,
        reinforcement="power",
        gamma=0.8,
        terminal_share=0.7,
        width_range=(0.2, 2),
        distinct_widths=True,
    ),
]


@pytest.mark.parametrize("variant", VARIANTS, ids=str)
def test_variants_give_steiner_trees_and_match_the_plain_loop(variant, monkeypatch):
    G, terminals = load_stein(DATA / "steinb12.txt")
    options = dict(K=40, polish=False, seed=3, **variant)
    tree = MS3_PO(G, terminals, **options)
    assert_steiner_tree(G, terminals, tree)
    assert not np.array_equal(tree, MS3_PO(G, terminals, K=40, polish=False, seed=3))  # the option does something
    np.testing.assert_array_equal(tree, MS3_PO(G, terminals, **options, step_callback=lambda M, k: None))
    pytest.importorskip("numba")
    monkeypatch.setattr(solver, "compiled", None)
    assert np.allclose(MS3_PO(G, terminals, **options), tree, rtol=1e-7)


def test_new_options_at_their_neutral_value_change_nothing():
    G, terminals = load_stein(DATA / "steinb12.txt")
    neutral = dict(reinforcement="power", gamma=1.0, terminal_share=1.0, current_life=1e18, width_range=(0.5, 1.0))
    a, b = (MS3_PO(G, terminals, M=3, K=100, seed=1, **o) for o in ({}, neutral))
    assert np.allclose(a, b, rtol=1e-9)


@pytest.mark.parametrize(
    "bad",
    [dict(reinforcement="x"), dict(terminal_share=1.5), dict(width_range=(2, 1)), dict(current_life=0)],
    ids=str,
)
def test_bad_options_are_refused(bad):
    G, terminals = load_stein(DATA / "steinb1.txt")
    with pytest.raises(ValueError):
        MS3_PO(G, terminals, K=5, seed=0, **bad)
