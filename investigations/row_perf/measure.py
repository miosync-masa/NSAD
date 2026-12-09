"""Repeat complete engine measurements on the same shared fitted reference."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter_ns as clock
import json
import timeit
import numpy as np
from context_conditioned_nsad.engine import build_frozen_unconditioned_engine
from tests.numerical_contract.test_canonical_row import data
from . import prototype as p, option_b

core = p.StatefulGate1Engine
kernel = core._eval_kernel_batch
variants = {
    "PR56": (p.reference, kernel),
    "preallocated": (p.evaluate, p.kernel),
    "native": (p.compiled, p.native_kernel),
    "B_kernel": (p.reference, option_b.evaluate),
}
for d in (12, 38):
    train, live, names = data(d)
    initial, meta = build_frozen_unconditioned_engine(train, K=2, feature_names=names)
    rng = np.random.default_rng(567)
    x = rng.normal(size=(64, d))
    row = x[:1]
    matrix = initial.gate1._k_M2
    dest = row.copy()
    parts = list(np.split(x[:, 0].copy(), 64))

    def noop():
        pass

    probes = dict(
        python_call=noop,
        allocation=lambda: np.empty_like(row),
        concatenate64=lambda: np.concatenate(parts),
        matmul_out=lambda: np.matmul(row, matrix, out=dest),
        cubic_matvec=lambda: initial.gate1._k_M3 @ row[0],
    )
    timings = {
        k: [t * 1e9 / 5000 for t in timeit.repeat(f, number=5000, repeat=5)]
        for k, f in probes.items()
    }
    raw = kernel(initial.gate1, x)
    b = option_b.evaluate(initial.gate1, x)
    print(
        json.dumps(
            dict(
                d=d,
                micro_ns=timings,
                B_kernel_different=int(np.sum(raw.view("u8") != b.view("u8"))),
            )
        ),
        flush=True,
    )
    for chunk, n in [(1, 1), (64, 1), (1, 4), (64, 4)]:
        for rep in range(3):
            order = list(variants)
            rng.shuffle(order)
            for name in order:
                core._eval_gmm_batch, core._eval_kernel_batch = variants[name]
                engines = [meta["factory"]() for _ in range(n)]
                for e in engines:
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
                            p99_ms=float(np.percentile(latency, 99)),
                        )
                    ),
                    flush=True,
                )
    core._eval_gmm_batch, core._eval_kernel_batch = variants["PR56"]
