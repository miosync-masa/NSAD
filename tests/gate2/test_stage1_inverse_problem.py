"""Stage 1: audit of the inverse problem -- objective, gradient, pair selection, composition.

Characterizing tests. Nothing here changes an implementation; each asserts what the shipped code
does, with the measured number, so that a correction has a regression test to pass.

Findings pinned here, in the order of the development instruction's correction list:

* `test_the_objective_is_discontinuous_in_lambda` -- the jump regularizer's threshold is a function
  of Lambda itself and the term is a hard-masked sum, so the objective has genuine jump
  discontinuities. Measured: a single step of 2.011 against a median step of 1.45e-3 on a 3e-4
  grid, a ratio of 1,387.
* `test_the_cpu_solver_has_no_analytic_gradient` -- `solve_inverse_problem_sparse` calls L-BFGS-B
  with no `jac`, so SciPy forms a finite-difference gradient of that discontinuous objective.
* `test_the_cpu_solver_discards_its_convergence_state` -- `success`, `nit`, `status` and `message`
  are never read, so a failed solve is indistinguishable from a converged one downstream.
* `test_jump_consistency_is_a_reward_not_a_penalty` -- at a masked frame the term is linear with a
  negative coefficient, so it is unbounded below in the step size.
* `test_a_diagonal_only_frame_has_full_rotational_freedom` -- the identifiability result. For a
  frame that appears in no off-diagonal pair, the sparse data fit is invariant under an arbitrary
  orthogonal rotation of that one column: measured change exactly 0.0 over 50 rotations.
* `test_smooth_sign_is_not_sign_at_small_arguments` -- 50 % error at |x| = 1e-8, 9 % at 1e-7.
* `test_cpu_and_gpu_phase_wrap_agree` -- a *positive* result: the branch form and the round form
  coincide exactly on the attainable range.
* `test_the_gpu_topo_gradient_denominator_is_not_the_true_derivative` -- the eps in a^2+b^2+eps
  makes the gradient that of a different function near the origin: 1.96 % of the true value at
  a = b = 1e-5.
* `test_abs_max_then_row_normalisation_discards_the_fit` -- the returned paths cannot reproduce the
  data fit they were optimised for.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from lambda3_detector.analysis import structure_tensor, structure_tensor_sparse
from lambda3_detector.core.inverse_problem_sparse_jit import (
    inverse_problem_objective_sparse_jit as F_sparse,
)
from lambda3_detector.core.jumps_jit import compute_jump_consistency_term


@pytest.fixture(scope='module')
def problem():
    """A small sparse problem: diagonal for every frame, a dense 5x5 block, nothing else."""
    rng = np.random.default_rng(0)
    k, n, dim = 4, 40, 6
    events = rng.standard_normal((n, dim))
    pairs = np.array(
        sorted({(i, i) for i in range(n)} | {(i, j) for i in range(5) for j in range(5)}),
        dtype=np.int64)
    return k, n, events, pairs, rng.standard_normal((k, n))


def test_the_objective_is_discontinuous_in_lambda(problem):
    k, n, events, pairs, L0 = problem
    ts = np.linspace(-3.0, 3.0, 20001)
    L = L0.copy()
    vals = np.empty_like(ts)
    for m, t in enumerate(ts):
        L[1, 21] = t
        vals[m] = F_sparse(np.ascontiguousarray(L), events, pairs, 0.01, 0.01, 0.5)
    steps = np.abs(np.diff(vals))
    biggest, median = steps.max(), np.median(steps)
    assert biggest > 1.0, biggest                      # measured 2.011
    assert biggest / median > 200.0, biggest / median  # measured 1,387
    # the discontinuity is the jump term's, not the data fit's: with jump_weight 0 it is gone
    L = L0.copy()
    vals0 = np.empty_like(ts)
    for m, t in enumerate(ts):
        L[1, 21] = t
        vals0[m] = F_sparse(np.ascontiguousarray(L), events, pairs, 0.01, 0.01, 0.0)
    assert np.abs(np.diff(vals0)).max() / np.median(np.abs(np.diff(vals0))) < 20.0


def test_the_cpu_solver_has_no_analytic_gradient():
    """SciPy is asked to differentiate the objective above by finite differences."""
    for mod in (structure_tensor_sparse, structure_tensor):
        src = inspect.getsource(mod)
        assert 'minimize(' in src
        assert 'jac=' not in src, f'{mod.__name__} now passes a jacobian; update this audit'


def test_the_cpu_solver_discards_its_convergence_state():
    """`res_no` / `res_to` are read only for `.x`, so a failed solve looks like a good one."""
    src = inspect.getsource(structure_tensor_sparse.solve_inverse_problem_sparse)
    for field in ('.success', '.nit', '.status', '.message'):
        assert field not in src, f'{field} is now read; update this audit'
    assert src.count('.x') >= 2


def test_jump_consistency_is_a_reward_not_a_penalty():
    k, n = 4, 40
    jump_mask = np.zeros(n, dtype=np.int32)
    jump_mask[[10, 20, 30]] = 1
    jump_weights = np.zeros(n)
    jump_weights[[10, 20, 30]] = 2.0
    prev = 0.0
    for c in (1.0, 10.0, 100.0, 1000.0):
        L = np.zeros((k, n))
        L[:, 10] = c
        val = compute_jump_consistency_term(np.ascontiguousarray(L), jump_mask, jump_weights)
        assert val < 0.0
        if prev:
            assert val == pytest.approx(prev * 10.0, rel=1e-9)   # exactly linear, so unbounded
        prev = val
    assert prev == pytest.approx(-7600.0, rel=1e-9)


def test_a_diagonal_only_frame_has_full_rotational_freedom(problem):
    """The identifiability finding. Measured change: exactly 0.0 over 50 rotations.

    Frame 37 appears in no off-diagonal pair, so the sparse data fit depends on its column only
    through ||Lambda[:, 37]||^2, which an orthogonal rotation preserves. Its direction is therefore
    fixed by TV and L1 alone -- a per-column O(k) freedom, strictly larger than the global
    orthogonal gauge of Addendum A3.1, which rotates all columns together. Any Gate 2 diagnostic
    read off such a column is reading the regulariser, not the data."""
    k, n, events, pairs, L0 = problem
    assert not any((a == 37) != (b == 37) for a, b in pairs)       # only (37, 37)
    rng = np.random.default_rng(7)

    def data_fit(L):
        return F_sparse(np.ascontiguousarray(L), events, pairs, 0.0, 0.0, 0.0)

    base = data_fit(L0)
    free, bound = [], []
    for _ in range(50):
        U, _ = np.linalg.qr(rng.standard_normal((k, k)))
        for col, sink in ((37, free), (3, bound)):
            L = L0.copy()
            L[:, col] = U @ L0[:, col]
            assert np.linalg.norm(L[:, col]) == pytest.approx(np.linalg.norm(L0[:, col]))
            sink.append(abs(data_fit(L) - base))
    assert max(free) == 0.0, max(free)
    assert max(bound) > 1.0, max(bound)


def test_smooth_sign_is_not_sign_at_small_arguments():
    def smooth_sign(x, eps=1e-8):
        return x / (abs(x) + eps)
    assert smooth_sign(1e-8) == pytest.approx(0.5, abs=1e-12)
    assert smooth_sign(1e-7) == pytest.approx(0.909091, abs=1e-6)
    assert smooth_sign(1e-9) == pytest.approx(0.090909, abs=1e-6)
    assert smooth_sign(1e-4) == pytest.approx(1.0, abs=1e-3)
    # the objective it accompanies uses the exact |.|, so gradient and objective disagree there
    assert abs(smooth_sign(1e-8) - np.sign(1e-8)) > 0.49


def test_cpu_and_gpu_phase_wrap_agree():
    """A positive result, recorded as one: both wrap, by different formulas that coincide.

    The CPU objectives wrap with two branches, the GPU with `raw - round(raw/2pi)*2pi`. `raw_q` is
    a difference of two atan2 values, so it lies in (-2pi, 2pi), and on that range the two forms
    are identical to the last bit. Neither calls `np.unwrap`; the wrapping is explicit in both."""
    raw = np.linspace(-2 * np.pi + 1e-9, 2 * np.pi - 1e-9, 200_001)
    cpu = raw.copy()
    cpu[cpu > np.pi] -= 2 * np.pi
    cpu[cpu < -np.pi] += 2 * np.pi
    gpu = raw - np.round(raw / (2 * np.pi)) * (2 * np.pi)
    assert np.max(np.abs(cpu - gpu)) == 0.0


def test_the_gpu_topo_gradient_denominator_is_not_the_true_derivative():
    """`D = a^2 + b^2 + eps` with eps = 1e-8: the gradient damps where the phase is ill-posed.

    That is a defensible choice, but it makes the gradient the gradient of a *different* function
    than the objective reported alongside it, and the discrepancy is not small where it matters:
    at a = b = 1e-5 the implemented derivative is 1.96 % of the true one."""
    eps = 1e-8
    for a, b, expected in ((1e-5, 1e-5, 0.0196), (1e-3, 1e-3, 0.995025), (1.0, 1.0, 1.0)):
        true = -b / (a * a + b * b)
        impl = -b / (a * a + b * b + eps)
        assert impl / true == pytest.approx(expected, rel=2e-3)


def test_abs_max_then_row_normalisation_discards_the_fit(problem):
    """The published paths cannot reproduce the objective they were optimised for.

    `solve_inverse_problem_sparse` ends with `max(|L_no|, |L_to|)` and then divides each row by its
    norm. The sign is gone and the scale is gone, so the Gram the paths reconstruct is not on the
    scale of the data's Gram at all. Addendum A3.3 measured the abs-MAX step alone as worse than
    both parents in 200/200 trials; row normalisation is a second, larger departure, and this test
    pins that the data fit of the returned object is not the data fit that was minimised."""
    k, n, events, pairs, L0 = problem
    rng = np.random.default_rng(11)
    L_no, L_to = L0, L0 + 0.1 * rng.standard_normal(L0.shape)

    def data_fit(L):
        return F_sparse(np.ascontiguousarray(L), events, pairs, 0.0, 0.0, 0.0)

    L_max = np.maximum(np.abs(L_no), np.abs(L_to))
    rows = np.vstack([p / (np.linalg.norm(p) + 1e-8) for p in L_max])
    f_parents = min(data_fit(L_no), data_fit(L_to))
    assert data_fit(L_max) > f_parents                    # A3.3, restated on this problem
    assert data_fit(rows) > data_fit(L_max)               # normalisation is a further departure
    assert data_fit(rows) / f_parents > 1.5
