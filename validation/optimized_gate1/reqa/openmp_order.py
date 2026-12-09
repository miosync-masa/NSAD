"""Exercise real Gate 1 selection on both sides of Numba's lazy OpenMP startup."""

import numpy as np
from numba import threading_layer
from threadpoolctl import threadpool_limits

from lambda3_detector.core.kernels_jit import compute_kernel_gram_matrix
from lambda3_detector.gate2.execution_path import numerical_identity
from tests.gate2.experiments._v52_fixture import fit_models, make_world, new_engine


def openmp_sizes(info):
    return [
        pool["num_threads"]
        for pool in info["environment"]["pools"]
        if pool["internal_api"] == "openmp"
    ]


def check_order():
    train, _, _ = make_world(521, d=8, n_test=128)
    models = fit_models(train)
    before = new_engine(models).execution_info
    assert before["path"] == "Optimized", before
    compute_kernel_gram_matrix(np.eye(4))
    assert threading_layer() == "omp"
    after = new_engine(models).execution_info
    print(
        "Before / after:",
        before["path"],
        openmp_sizes(before),
        "/",
        after["path"],
        openmp_sizes(after),
        flush=True,
    )
    assert max(openmp_sizes(after)) > max(openmp_sizes(before), default=1)
    assert after["path"] == "Optimized", after
    assert numerical_identity("Optimized", before["environment"]) == numerical_identity(
        "Optimized", after["environment"]
    )
    with threadpool_limits(limits=2, user_api="blas"):
        assert new_engine(models).execution_info["path"] == "Standard"


if __name__ == "__main__":
    check_order()
    from tests.gate2.test_v521_f10_f11_regressions import (
        test_f11_cross_process_hashseed_determinism_and_trust_boundary,
    )

    test_f11_cross_process_hashseed_determinism_and_trust_boundary()
