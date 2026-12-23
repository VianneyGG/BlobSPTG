"""Best known cost of each tuning graph, by local search. Writes ``night/references.json``."""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path[:0] = [str(Path(__file__).parent.parent / p) for p in ("scripts", "src")]

from graphs import tuning_graph  # noqa: E402
from rivals import local_search  # noqa: E402


def reference(i):
    G, terminals = tuning_graph(i)
    return [len(G), len(terminals), min(local_search(G, terminals, 1.5, s)[0] for s in (0, 1))]


if __name__ == "__main__":
    with Pool(4) as pool:
        found = pool.map(reference, range(90), chunksize=1)
    (Path(__file__).parent / "references.json").write_text(json.dumps(found) + "\n")
