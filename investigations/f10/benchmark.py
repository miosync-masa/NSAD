"""Small paired benchmark; warm JIT, report median and Python allocation peak.
Not a deployment capacity benchmark. Native BLAS allocations are not included.
"""

import argparse, json, pickle, statistics, time, tracemalloc
from pathlib import Path
from .probe import run
from tests.gate2.experiments._v52_fixture import make_world

p = argparse.ArgumentParser()
p.add_argument("--cache", default="/tmp/nsad-f10-models.pkl")
p.add_argument("--output", required=True)
a = p.parse_args()
M = pickle.loads(Path(a.cache).read_bytes())
_, X, _ = make_world(521, d=12, n_train=2500, n_test=900)
variants = ["original", "row_both", "deterministic"]
times = {v: [] for v in variants}
memory = {}
for v in variants:
    run(M, X, 333, v)
for iteration in range(7):
    for v in variants[:: 1 if iteration % 2 == 0 else -1]:
        times[v].append(run(M, X, 333, v)[2])
for v in variants:
    tracemalloc.start()
    run(M, X, 333, v)
    memory[v] = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
Path(a.output).write_text(
    json.dumps(
        {
            v: {
                "median_seconds": statistics.median(times[v]),
                "min_seconds": min(times[v]),
                "max_seconds": max(times[v]),
                "python_peak_bytes_including_engine_creation": memory[v],
            }
            for v in variants
        },
        indent=2,
    )
)
