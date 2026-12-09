"""Extra exact comparison of intermediates, including fast GMM with K>1."""

import json
import numpy as np
from . import prototype as p
from tests.numerical_contract.test_canonical_row import data
from context_conditioned_nsad.engine import build_frozen_unconditioned_engine
from copy import copy

for d in [12, 38]:
    train, _, names = data(d)
    fitted, _ = build_frozen_unconditioned_engine(train, K=2, feature_names=names)
    g = copy(fitted.gate1)
    rng = np.random.default_rng(942)
    # Force fast branch with both components regardless of fitted floor PCA.
    g._fast_gmm_ok = True
    g._gmm_prec_chol = rng.normal(size=(2, d, d))
    g._gmm_means = rng.normal(size=(2, d))
    g._gmm_const = np.array([-1.0, -2.0])
    for n in [1, 3, 64, 257]:
        x = rng.normal(size=(n, d))
        for name, kernel, gmm in [
            ("preallocated", p.kernel, p.evaluate),
            ("native", p.native_kernel, p.compiled),
        ]:
            a = p.kernel_ref(g, x)
            b = kernel(g, x)
            diffs = [
                int(np.sum(i.view(np.uint8) != j.view(np.uint8)))
                for i, j in zip(p.reference(g, x), gmm(g, x))
            ]
            print(
                json.dumps(
                    dict(
                        d=d,
                        n=n,
                        variant=name,
                        kernel_mismatched_rows=int(
                            np.sum(a.view("u8") != b.view("u8"))
                        ),
                        gmm_mismatched_bytes=diffs,
                    )
                )
            )
