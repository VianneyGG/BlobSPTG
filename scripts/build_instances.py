"""Write ``assets/instances.js``: a few OR-Library graphs, laid out for the playground."""

import json
import sys
from pathlib import Path

import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from blobstpg import load_stein  # noqa: E402

CHOSEN = {"steinb1": 82, "steinb4": 59, "steinb10": 86, "steinb13": 165, "steinb18": 218}

out = {}
for name, optimum in CHOSEN.items():
    G, terminals = load_stein(ROOT / "data" / f"{name}.txt")
    graph = nx.from_numpy_array(np.where(np.isfinite(G), G, 0))
    xy = np.array([p for _, p in sorted(nx.kamada_kawai_layout(graph, weight=None).items())])
    xy = 0.05 + 0.9 * (xy - xy.min(axis=0)) / np.ptp(xy, axis=0)
    out[name] = dict(
        n=len(G),
        edges=[[u, v, int(G[u, v])] for u, v in graph.edges],
        terminals=sorted(terminals),
        spots=xy.round(3).tolist(),
        optimum=optimum,
    )
packed = json.dumps(out, separators=(",", ":"))
(ROOT / "assets" / "instances.js").write_text(
    f"// Written by scripts/build_instances.py from data/.\nconst INSTANCES = {packed};\n"
)
