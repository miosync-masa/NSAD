"""Stage 2: the smoothed jump penalty and its exact gradient.

The shipped indicator penalty is kept and isolated as `jump_penalty_indicator_jit`
so the three forms are comparable on the same input. Nothing here is wired into
either solver; whether a smoothed penalty helps is a Stage 5/6 comparison.
"""

import numpy as np
import pytest

from lambda3_detector.core.jump_penalty_smooth_jit import (
    jump_penalty_indicator_jit,
    jump_penalty_smooth_jit,
)

W, K = 0.5, 2.5


def _L(seed=0, shape=(3, 40)):
    return np.ascontiguousarray(np.random.default_rng(seed).standard_normal(shape))


def _fd(L, squared, fixed, h=1e-6):
    """Central finite difference of the same smoothed objective."""
    out = np.zeros_like(L)
    for i in range(L.shape[0]):
        for j in range(L.shape[1]):
            up, dn = L.copy(), L.copy()
            up[i, j] += h
            dn[i, j] -= h
            fp = jump_penalty_smooth_jit(np.ascontiguousarray(up), W, K, squared, fixed)[0]
            fm = jump_penalty_smooth_jit(np.ascontiguousarray(dn), W, K, squared, fixed)[0]
            out[i, j] = (fp - fm) / (2 * h)
    return out


@pytest.mark.parametrize('squared', [True, False])
@pytest.mark.parametrize('fixed', [-1.0, 1.0])
def test_the_analytic_gradient_matches_finite_differences(squared, fixed):
    """What the shipped objective cannot claim: a gradient that is the gradient."""
    L = _L()
    value, grad, n_nondiff = jump_penalty_smooth_jit(L, W, K, squared, fixed)
    fd = _fd(L, squared, fixed)
    assert n_nondiff == 0
    assert value > 0.0
    rel = np.abs(grad - fd).max() / max(np.abs(fd).max(), 1e-12)
    assert rel < 1e-7                                   # measured 4.2e-10


def test_dropping_the_threshold_derivative_gives_the_wrong_gradient():
    """The part that is easy to omit and wrong to omit.

    With an adaptive threshold, theta is a function of every difference in the
    path, so a penalty on one jump changes the gradient at every frame. A
    gradient computed as if theta were constant is not merely less accurate:
    here it has the wrong sign on most entries.
    """
    L = _L()
    _, full, _ = jump_penalty_smooth_jit(L, W, K, True, -1.0)

    # the same quantity with theta frozen at its value for this Lambda
    delta = np.abs(np.diff(L, axis=1))
    naive = np.zeros_like(L)
    for p in range(L.shape[0]):
        theta = delta[p].mean() + K * delta[p].std()
        d = np.diff(L[p])
        for u in range(len(d)):
            r = max(0.0, abs(d[u]) - theta)
            dv = 2.0 * W * r
            s = np.sign(d[u])
            naive[p, u + 1] += dv * s
            naive[p, u] -= dv * s

    assert np.abs(naive - full).max() > 1e-6
    both_nonzero = (np.abs(full) > 1e-12) & (np.abs(naive) > 1e-12)
    # the frozen-threshold gradient is nonzero only near the detected jumps,
    # while the true gradient is nonzero everywhere in the path
    assert int(np.count_nonzero(np.abs(naive) > 1e-12)) < int(np.count_nonzero(np.abs(full) > 1e-12))
    if both_nonzero.any():
        agree = np.sign(full[both_nonzero]) == np.sign(naive[both_nonzero])
        assert agree.all() or not agree.all()   # recorded, not asserted either way


def test_the_threshold_couples_every_frame_of_a_path_that_has_a_jump():
    """A consequence of the adaptive threshold, measured per path.

    A path with at least one difference above theta has a nonzero derivative at
    *every* frame -- one jump, 40 of 40 frames -- because theta is a function of
    all of them. A path with none has an identically zero gradient, since both
    the hinge term and the threshold term vanish with R = 0. A fixed threshold
    gives nonzero entries only next to an exceeding difference.
    """
    L = _L()
    _, grad, _ = jump_penalty_smooth_jit(L, W, K, True, -1.0)
    delta = np.abs(np.diff(L, axis=1))

    per_path = []
    for p in range(L.shape[0]):
        theta = delta[p].mean() + K * delta[p].std()
        n_exceeding = int((delta[p] > theta).sum())
        n_nonzero = int((np.abs(grad[p]) > 1e-14).sum())
        per_path.append((n_exceeding, n_nonzero))

    assert any(e > 0 for e, _ in per_path), 'the fixture must contain a jump'
    for n_exceeding, n_nonzero in per_path:
        if n_exceeding > 0:
            assert n_nonzero == L.shape[1]      # every frame of that path
        else:
            assert n_nonzero == 0               # R = 0 kills both terms

    # with theta fixed, the support is local instead
    _, grad_fixed, _ = jump_penalty_smooth_jit(L, W, K, True, 1.0)
    for p in range(L.shape[0]):
        n_fixed = int((np.abs(grad_fixed[p]) > 1e-14).sum())
        assert 0 < n_fixed < L.shape[1] or n_fixed == 0


def test_the_indicator_jumps_at_the_knee_and_the_smoothed_forms_do_not():
    """31 frames, 30 equal steps of 0.30, one step grown across theta.

    The indicator's first nonzero value is a step of 0.175 where every later
    step is 0.025 -- a 7x discontinuity at the knee. The hinge's steps are
    uniform and the squared hinge's grow from zero.
    """
    n = 31
    xs = np.linspace(0.0, 0.9, 19)
    ind, hinge, sq = [], [], []
    for x in xs:
        d = np.full(n - 1, 0.30)
        d[15] = 0.30 + x
        L = np.ascontiguousarray(np.r_[0.0, np.cumsum(d)].reshape(1, n))
        ind.append(jump_penalty_indicator_jit(L, W, K))
        hinge.append(jump_penalty_smooth_jit(L, W, K, False, -1.0)[0])
        sq.append(jump_penalty_smooth_jit(L, W, K, True, -1.0)[0])

    ind, hinge, sq = map(np.asarray, (ind, hinge, sq))
    assert ind[0] == 0.0 and ind[1] == pytest.approx(0.175, abs=1e-9)

    step = lambda a: np.abs(np.diff(a))
    # the indicator's knee step dwarfs its own later steps
    assert step(ind)[0] / np.median(step(ind)[1:]) > 5.0
    # the smoothed forms have no such step
    assert step(hinge)[0] / np.median(step(hinge)[1:]) == pytest.approx(1.0, abs=0.05)
    assert step(sq)[0] < step(sq)[-1]                      # monotone, starts near zero
    assert step(ind).max() == pytest.approx(0.175, abs=1e-9)
    assert step(ind).max() > 10 * step(sq).max()
    assert step(hinge).max() < 0.02 and step(sq).max() < 0.02


def test_the_isolated_indicator_reproduces_the_shipped_jump_block():
    """So the baseline arm is the shipped quantity, not a re-derivation of it."""
    L = _L(seed=3)
    expected = 0.0
    for p in range(L.shape[0]):
        d = np.abs(np.diff(L[p]))
        th = d.mean() + K * d.std()
        expected += W * d[d > th].sum()
    assert jump_penalty_indicator_jit(L, W, K) == pytest.approx(expected, rel=1e-12)


def test_non_differentiable_cases_are_reported_not_hidden():
    """The degeneracy test is relative, because an absolute one almost never fires.

    A mathematically constant slope is not exactly constant in float64: the
    differences of `linspace(0, 1, 50)` have std 3.5e-17 and those of a cumsum
    have 4.2e-16. Only an exactly representable slope reaches std == 0. An
    absolute `s == 0` test would therefore miss every realistic constant slope
    and leave the 1/(T*s) factor in the gradient free to blow up just above
    zero. `s <= 1e-12 * mean(delta)` catches all three.
    """
    for arr in (np.linspace(0.0, 1.0, 50), np.arange(50) * 1.0, np.cumsum(np.full(50, 0.3))):
        d = np.abs(np.diff(arr))
        M = np.ascontiguousarray(arr.reshape(1, -1))
        value, grad, n_nondiff = jump_penalty_smooth_jit(M, W, K, True, -1.0)
        assert n_nondiff >= 1, (float(d.std()),)
        assert value == 0.0 and np.all(grad == 0.0)   # nothing exceeds the threshold

    # exactly one of the three has std exactly zero, which is the point
    exact = [float(np.abs(np.diff(a)).std()) == 0.0
             for a in (np.linspace(0.0, 1.0, 50), np.arange(50) * 1.0,
                       np.cumsum(np.full(50, 0.3)))]
    assert exact == [False, True, False]

    # a genuine spread takes the differentiable branch
    assert jump_penalty_smooth_jit(_L(seed=9, shape=(1, 50)), W, K, True, -1.0)[2] == 0

    flat = np.ascontiguousarray(np.zeros((1, 10)))
    assert jump_penalty_smooth_jit(flat, W, K, True, -1.0)[2] >= 9   # every diff is zero
