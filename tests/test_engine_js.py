"""The browser engine (assets/engine.js) against the Python solver and the published optima."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from blobstpg import load_stein
from blobstpg.solver import pressures, simulate, sink_probabilities

ROOT = Path(__file__).parent.parent
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")


def graph(name):
    G, terminals = load_stein(ROOT / "data" / f"{name}.txt")
    u, v = np.nonzero(np.triu(np.isfinite(G), 1))
    return G, np.array(sorted(terminals)), u, v


def run(js, name, **extra):
    G, t, u, v = graph(name)
    given = dict(n=len(G), u=u.tolist(), v=v.tolist(), cost=G[u, v].tolist(), t=t.tolist(), **extra)
    code = f"const B=require({json.dumps(str(ROOT / 'assets' / 'engine.js'))}),g={json.dumps(given)};{js}"
    out = subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True, timeout=60)
    return json.loads(out.stdout)


@pytest.mark.parametrize("name", ["steinb8", "steinb18"])
def test_same_physics_as_python(name):
    G, t, u, v = graph(name)
    width = np.random.default_rng(0).uniform(0.01, 1, len(u))
    conductance = width / G[u, v]
    got = run(
        "console.log(JSON.stringify([[...B.pressures(g.n,g.u,g.v,g.w,g.t,g.t[2])],B.sinkProbabilities(g,g.t,'weighted')]))",
        name,
        w=conductance.tolist(),
    )
    np.testing.assert_allclose(got[0], pressures(len(G), u, v, conductance, t, t[2]), rtol=1e-8)
    np.testing.assert_allclose(got[1], sink_probabilities(G, t, "weighted"))


@pytest.mark.parametrize("options", [{}, {"gamma": 1}])
def test_same_reinforcement_as_python(options):
    """With two terminals the sink does not matter, so the two engines must agree, up to the starting width."""
    G, _, u, v = graph("steinb8")
    t, seen = [0, 30], {}
    extra = dict(two=t, options=options | dict(decay="constant"))
    got = run(
        "const s=new B.Simulation(g,g.two,g.options);for(let k=0;k<10;k++)s.advance();"
        "console.log(JSON.stringify([...s.width]))",
        "steinb8",
        **extra,
    )
    simulate(G, t, 10, 0.15, 1.0, 0.0, 1e-3, "weighted", "constant", False, 0,
             on_step=lambda M, k: seen.setdefault(k, M[u, v]), **options)  # fmt: skip
    np.testing.assert_allclose(got, np.where(np.isfinite(seen[10]), seen[10], 0), rtol=1e-6, atol=1e-12)


@pytest.mark.parametrize("name, cost", [("steinb1", 82), ("steinb4", 59)])
def test_exact_solver_gives_the_published_optimum(name, cost):
    assert run("console.log(B.optimum(g,g.t))", name) == cost


def test_simulations_reach_the_optimum_and_never_beat_it():
    costs = run(
        """const costs=[];for(let s=0;s<30;s++){const r=new B.Simulation(g,g.t,{seed:s});
        for(let k=0;k<200;k++)r.advance();const raw=r.tree();
        costs.push([B.costOf(g,raw),B.costOf(g,B.refine(g,raw,g.t))])}console.log(JSON.stringify(costs))""",
        "steinb5",
    )
    assert all(raw >= refined >= 61 for raw, refined in costs)
    assert min(refined for _, refined in costs) == 61
