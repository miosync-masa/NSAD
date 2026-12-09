"""Repeat complete engine measurements on the same shared fitted reference."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter_ns as clock
import json
import os
import resource
import numpy as np
from context_conditioned_nsad.engine import build_frozen_unconditioned_engine
from tests.numerical_contract.test_canonical_row import data

for d in (12, 38):
    train, live, names = data(d)
    os.environ["NSAD_GATE1_PATH"] = "Standard"
    initial, meta = build_frozen_unconditioned_engine(train, K=2, feature_names=names)
    rng = np.random.default_rng(567)
    x = rng.normal(size=(64, d))
    for chunk, n in [(1, 1), (64, 1), (1, 4), (64, 4)]:
        for rep in range(3):
            order = ["Standard", "Optimized"]
            rng.shuffle(order)
            for name in order:
                os.environ["NSAD_GATE1_PATH"] = name
                engines = [meta["factory"]() for _ in range(n)]
                for e in engines:
                    assert e.execution_info["path"] == name
                    e.process_chunk(x)
                latency = []
                count = 96 if chunk == 1 else 12

                def process(i):
                    begin = clock()
                    engines[i].process_chunk(stream)
                    return (clock() - begin) / 1e6

                with ThreadPoolExecutor(n) as pool:
                    start = clock()
                    for j in range(count):
                        stream = x[j % 64 : j % 64 + 1] if chunk == 1 else x
                        latency.extend(
                            [process(0)] if n == 1 else pool.map(process, range(n))
                        )
                    fps = n * chunk * count * 1e9 / (clock() - start)
                print(
                    json.dumps(
                        dict(
                            d=d,
                            chunk=chunk,
                            engines=n,
                            rep=rep,
                            variant=name,
                            fps=fps,
                            process_peak_kib=resource.getrusage(
                                resource.RUSAGE_SELF
                            ).ru_maxrss,
                            p99_ms=float(np.percentile(latency, 99)),
                        )
                    ),
                    flush=True,
                )
