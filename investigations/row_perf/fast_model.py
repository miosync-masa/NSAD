"""Separately compare a fitted model with the existing no-holdout setting."""

import json
from time import perf_counter
import numpy as np
from context_conditioned_nsad.engine import build_frozen_unconditioned_engine
from tests.numerical_contract.support import snapshot, random_schedule
from tests.numerical_contract.test_canonical_row import data
from . import prototype as p

for d in (12, 38):
    ref, live, names = data(d)
    engine, meta = build_frozen_unconditioned_engine(
        ref, K=2, feature_names=names, floor_holdout_fraction=None
    )
    assert engine.gate1._fast_gmm_ok
    truth = snapshot(engine, live, [1] * len(live))
    cases = [
        ("PR56", p.reference, p.kernel_ref),
        ("native", p.compiled, p.native_kernel),
        ("preallocated", p.evaluate, p.kernel),
    ]
    for rep in range(3):
        for name, gmm, kernel in cases[rep:] + cases[:rep]:
            p.StatefulGate1Engine._eval_gmm_batch = gmm
            p.StatefulGate1Engine._eval_kernel_batch = kernel
            assert (
                snapshot(meta["factory"](), live, random_schedule(len(live), rep))
                == truth
            )
            e = meta["factory"]()
            x = live[64:128]
            e.process_chunk(x)
            start = perf_counter()
            for _ in range(64):
                e.process_chunk(x)
            print(
                json.dumps(
                    dict(
                        d=d,
                        variant=name,
                        rep=rep,
                        frames_per_second=4096 / (perf_counter() - start),
                    )
                ),
                flush=True,
            )
    p.StatefulGate1Engine._eval_gmm_batch = p.reference
    p.StatefulGate1Engine._eval_kernel_batch = p.kernel_ref
