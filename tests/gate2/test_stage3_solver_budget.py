"""Stage 3: the shipped CPU solvers stop long before the iteration limit they set.

Both drivers -- `structure_tensor.solve_inverse_problem` and
`structure_tensor_sparse.solve_inverse_problem_sparse` -- call

    minimize(..., method='L-BFGS-B', options={'maxiter': 1000})

and never set `maxfun`. Because no `jac` is passed, L-BFGS-B finite-differences
the gradient, so one iteration costs about `n_vars + 1` function evaluations.
scipy's default `maxfun` is 15000, so the run is capped by evaluations, not
iterations, and `maxiter=1000` is unreachable at every size measured:

    n_events  n_paths  n_vars   nit     nfev   message
          80        3     240    54    15183   TOTAL NO. OF F,G EVALUATIONS EXCEEDS LIMIT
         150        4     600    17    15025   same
         300        5    1500     3    15010   same
         500        5    2500     1    15006   same

At 500 frames the solver performs **one** iteration and returns. The budget
collapses as the window grows, so the larger the window the closer the returned
Lambda is to its initialisation -- and `res.success` is discarded by both
drivers (§3.2), so nothing reports it.

Raising `maxfun` fixes it. Two fixtures, so neither set of numbers is
misattributed to the other:

  * the sweep's `synthetic()` data (three real regime shifts): nit 50 -> 484,
    objective -2.856616 -> -4.840133, an improvement of 1.983516;
  * this file's `_problem()` (a plain random walk, jump mask at the quarter
    points but no injected jumps): nit 63 -> 501, objective 0.994303 ->
    0.501189, an improvement of 0.493114.

Both report `CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH` once the
budget is raised. The improvement is not a tuning gain: it is the distance
between what the shipped driver returns and a minimiser of the objective it
claims to minimise.

These tests characterise the shipped behaviour. Nothing here changes a driver:
raising `maxfun` would move every number the inverse problem produces, which is
a Stage 5 comparison and not an in-place edit.
"""

import inspect

import numpy as np
import pytest
from scipy.optimize import minimize

from lambda3_detector.analysis import structure_tensor, structure_tensor_sparse
from lambda3_detector.analysis.structure_tensor import _initialize_with_jump_structure
from lambda3_detector.analysis.structure_tensor_sparse import compute_significant_pairs
from lambda3_detector.core.inverse_problem_sparse_jit import (
    inverse_problem_objective_sparse_jit,
)
from lambda3_detector.core.jumps_jit import compute_jump_consistency_term


def _problem(n_events, n_paths, n_dim=5):
    rng = np.random.default_rng(0)
    events = np.ascontiguousarray(np.cumsum(rng.standard_normal((n_events, n_dim)) * 0.05, axis=0))
    mask = np.zeros(n_events, np.int64)
    idx = [n_events // 4, n_events // 2, 3 * n_events // 4]
    mask[idx] = 1
    weights = np.zeros(n_events)
    weights[idx] = 1.0
    pairs, _ = compute_significant_pairs(
        events, {'integrated': {'unified_jumps': mask, 'jump_importance': weights}})
    L0 = _initialize_with_jump_structure(events, mask, weights, n_paths)

    def objective(flat):
        L = np.ascontiguousarray(flat.reshape(n_paths, n_events))
        return (inverse_problem_objective_sparse_jit(L, events, pairs, 0.01, 0.01, 0.0)
                + compute_jump_consistency_term(L, mask, weights))

    return objective, L0


def test_both_shipped_drivers_set_maxiter_and_not_maxfun():
    for module, name in ((structure_tensor, 'solve_inverse_problem'),
                         (structure_tensor_sparse, 'solve_inverse_problem_sparse')):
        src = inspect.getsource(getattr(module, name))
        assert "method='L-BFGS-B'" in src
        assert "'maxiter': 1000" in src
        assert 'maxfun' not in src, f'{name} now sets maxfun; update this test and §12'
        assert 'jac=' not in src, f'{name} now passes jac; update this test and §3.2'


def test_the_evaluation_budget_and_not_maxiter_ends_the_run():
    objective, L0 = _problem(80, 3)
    res = minimize(objective, L0.flatten(), method='L-BFGS-B', options={'maxiter': 1000})

    assert res.success is False
    assert res.status == 1
    assert 'EVALUATIONS EXCEEDS LIMIT' in str(res.message)
    assert res.nfev >= 15000                      # scipy's default maxfun
    assert res.nit < 100                           # nowhere near the maxiter that was asked for
    # one iteration costs about n_vars + 1 evaluations, which is why
    assert res.nfev / res.nit > 240


def test_raising_the_budget_converges_and_improves_the_objective():
    objective, L0 = _problem(80, 3)
    truncated = minimize(objective, L0.flatten(), method='L-BFGS-B', options={'maxiter': 1000})
    full = minimize(objective, L0.flatten(), method='L-BFGS-B',
                    options={'maxiter': 1000, 'maxfun': 300000})

    assert full.success is True
    assert 'RELATIVE REDUCTION OF F' in str(full.message)
    assert full.nit > 5 * truncated.nit           # measured 501 against 63
    # measured 0.994303 -> 0.501189 on this fixture; see the module docstring
    assert full.fun < truncated.fun - 0.4


@pytest.mark.parametrize('n_events,n_paths,max_nit', [(80, 3, 100), (150, 4, 40)])
def test_the_iteration_budget_shrinks_as_the_problem_grows(n_events, n_paths, max_nit):
    objective, L0 = _problem(n_events, n_paths)
    res = minimize(objective, L0.flatten(), method='L-BFGS-B', options={'maxiter': 1000})
    assert res.nit < max_nit
    assert res.status == 1


def test_a_larger_problem_gets_strictly_fewer_iterations():
    """The budget collapses with size, so a longer window is solved less, not more."""
    obj_small, L0_small = _problem(80, 3)
    obj_big, L0_big = _problem(150, 4)
    small = minimize(obj_small, L0_small.flatten(), method='L-BFGS-B',
                     options={'maxiter': 1000})
    big = minimize(obj_big, L0_big.flatten(), method='L-BFGS-B', options={'maxiter': 1000})
    assert big.nit < small.nit                     # measured 17 against 54
    assert small.nfev >= 15000 and big.nfev >= 15000
