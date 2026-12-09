"""Time complete stage calls on the production builder's actual fallback model."""

from timeit import repeat
import json
import numpy as np
from tests.numerical_contract.test_canonical_row import data
from context_conditioned_nsad.engine import build_frozen_unconditioned_engine
from . import prototype as p

for d in (12, 38):
    train, _, names = data(d)
    initial, _ = build_frozen_unconditioned_engine(train, K=2, feature_names=names)
    g = initial.gate1
    x = np.random.default_rng(567).normal(size=(64, d))
    fun = {
        "kernel_pr56": p.kernel_ref,
        "kernel_preallocated": p.kernel,
        "kernel_native": p.native_kernel,
        "gmm_pr56": p.reference,
    }
    print(
        json.dumps(
            dict(
                d=d,
                fast_gmm=g._fast_gmm_ok,
                ms={
                    key: [
                        t * 1000 / 8
                        for t in repeat(lambda: f(g, x), number=8, repeat=5)
                    ]
                    for key, f in fun.items()
                },
            )
        )
    )
