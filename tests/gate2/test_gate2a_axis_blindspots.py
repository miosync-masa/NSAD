"""Gate 2a's axes have a different blind spot from Gate 1's, and it is measured.

Why this file exists. Section 18 recorded that Gate 2a called four of the five
episodes Gate 1 captured `CONSISTENT`. That result stands and is not revised.
What these tests fix is the *meaning* of that `CONSISTENT`: it says no
significant deviation was confirmed **on the axes Gate 2a measured**, and it
does not negate Gate 1's reason for firing.

The ground for that limit is measurable rather than rhetorical. Five of the
seven axes are invariant under a permutation of the window's frames, so they
cannot see time order at all; Gate 1's scorers are dynamic observers and can.
Two observers with different blind spots do not overrule each other.
"""

from __future__ import annotations

import numpy as np
import pytest

from lambda3_detector.gate2.direct_structural import _gram_axes

PERM_INVARIANT = ('gram_fro', 'sv_top_share', 'eff_rank', 'cos_mean', 'cos_std')
ORDER_DEPENDENT = ('step_mean', 'step_max')


def test_exactly_five_of_the_seven_axes_are_permutation_invariant():
    """Measured over 200 random permutations of a fixed window, not asserted."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((40, 6))
    base = _gram_axes(X)
    assert set(base) == set(PERM_INVARIANT) | set(ORDER_DEPENDENT)
    assert len(base) == 7

    worst = {k: 0.0 for k in base}
    for _ in range(200):
        a = _gram_axes(X[rng.permutation(40)])
        for k in base:
            worst[k] = max(worst[k], abs(a[k] - base[k]) / max(abs(base[k]), 1e-30))

    for k in PERM_INVARIANT:
        assert worst[k] < 1e-12, (k, worst[k])      # measured 1.3e-16 to 8.4e-16
    for k in ORDER_DEPENDENT:
        assert worst[k] > 1e-3, (k, worst[k])       # measured 8.6e-02 and 2.7e-01


def test_why_they_are_invariant_is_the_gram_and_not_a_coincidence():
    """A row permutation conjugates the Gram, so its spectrum and the multiset of
    its off-diagonal entries are untouched. Checked directly, so a later change
    that makes an axis depend on something else than the Gram is caught."""
    rng = np.random.default_rng(1)
    X = rng.standard_normal((30, 5))
    p = rng.permutation(30)
    G, Gp = X @ X.T, (X[p]) @ (X[p]).T
    assert np.allclose(np.linalg.eigvalsh(G), np.linalg.eigvalsh(Gp), atol=1e-10)
    off = lambda M: np.sort(M[~np.eye(M.shape[0], dtype=bool)])
    assert np.allclose(off(G), off(Gp), atol=1e-10)


def test_a_reordered_window_is_diagnosed_the_same_on_five_axes():
    """The operational consequence: shuffle a window's frames and five of seven
    axes report the identical value, so a fault visible only in ordering cannot
    reach them."""
    rng = np.random.default_rng(2)
    X = rng.standard_normal((48, 7))
    a = _gram_axes(X)
    b = _gram_axes(X[::-1])                  # time reversed
    for k in PERM_INVARIANT:
        assert b[k] == pytest.approx(a[k], rel=1e-12), k


def test_a_pure_reordering_fault_is_invisible_to_the_invariant_axes():
    """Constructed case: a monotone ramp against the identical frames shuffled.

    Measured: the five invariant axes agree to 1e-15 relative -- not bit for
    bit, because float summation order differs (gram_fro 25.053283342026802
    against ...806) -- while step_mean moves by 11.2x and step_max by 19.6x.
    Same frames, same Gram, two
    completely different trajectories. This is the shape of fault Gate 2a cannot
    see and a dynamic observer can -- the ground for not letting a CONSISTENT
    here overrule a Gate-1 alarm.

    An earlier version of this test sorted a 4-dimensional random window by one
    coordinate and asserted step_mean would halve. It does not: measured 0.817x.
    The assertion was a guess and is replaced by this measured construction.
    """
    rng = np.random.default_rng(3)
    t = np.linspace(0.0, 1.0, 40)
    X = np.column_stack([t, t * 0.5, np.full(40, 0.1), t * t])
    X = X + 0.01 * rng.standard_normal((40, 4))
    shuffled = X[rng.permutation(40)]

    a, b = _gram_axes(X), _gram_axes(shuffled)
    for k in PERM_INVARIANT:
        assert b[k] == pytest.approx(a[k], rel=1e-14), (k, a[k], b[k])
    assert b['step_mean'] / a['step_mean'] == pytest.approx(11.164, rel=1e-3)
    assert b['step_max'] / a['step_max'] == pytest.approx(19.615, rel=1e-3)


def test_consistent_is_documented_as_axis_limited_and_not_as_a_normal_verdict():
    """So the narrowing cannot quietly drift back out of the source."""
    import pathlib
    src = pathlib.Path('lambda3_detector/gate2/direct_structural.py').read_text()
    assert 'on the axes this diagnosis measured' in src
    assert 'does NOT negate' in src
    assert 'different-blind-spots' in src
