"""Stage 1: audit of the lagged synchronisation profile and the pulsation quantities.

Characterizing tests; no implementation is changed.

Findings pinned here:

* `test_an_all_negative_sync_profile_reports_a_value_it_never_attains` -- the defect.
  `max_sync` is initialised to 0.0 and only raised, so a pair whose whole profile is negative is
  reported as `max_sync = 0.0` at `optimal_lag = 0`. Measured on a perfectly anti-synchronised
  pair: profile maximum -0.500000, reported 0.000000, and the reported value occurs nowhere in the
  profile.
* `test_the_sync_statistic_is_an_unnormalised_cross_moment` -- `mean(a*b)`, so it scales with the
  amplitude of either series and is not a correlation; two pairs cannot be compared unless they
  are standardised first.
* `test_the_sync_profile_averages_fewer_terms_at_larger_lags` -- and the honest decomposition of
  what that costs: edge enrichment 1.95x for the shipped form, still 1.60x for an equal-n
  re-estimate, so the shrinking window accounts for only about a 1.2x factor and most of the
  enrichment is the generic effect of an argmax over 121 lags.
* `test_tie_breaking_is_not_the_mechanism` -- a hypothesis that was tested and **refuted**, kept
  so it is not proposed again: ties occur in 0.8 % of profiles and the sign split is 0.498/0.499.
* `test_a_constant_slope_ramp_has_zero_pulsation` -- the blind spot: a pure drift produces no
  pulsation at all, because the threshold is mean + 2 std of the path's own steps.
* `test_pulsation_power_is_not_length_normalised` -- it grows roughly linearly with the window
  length for an unchanged distribution (0.76 at n=100 to 21.5 at n=3200), so it is not comparable
  across windows.
* `test_pulsation_is_scale_equivariant_of_degree_one` -- a positive result.
* `test_two_pulsation_functions_compute_different_formulas` -- same name family, different formula.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from lambda3_detector.core import pulsation_jit as PJ
from lambda3_detector.core.jumps_jit import calculate_sync_profile_jit as sync_profile
from lambda3_detector.core.pulsation_jit import compute_pulsation_energy_from_path as pulsation


def test_an_all_negative_sync_profile_reports_a_value_it_never_attains():
    n = 2000
    t = np.arange(n)
    a = np.sin(2 * np.pi * t / 1000.0)
    b = -a                                  # period 1000, lag window 5: every product negative
    lags, vals, max_sync, optimal_lag = sync_profile(a, b, 5)
    assert (vals < 0).all()
    assert vals.max() == pytest.approx(-0.5, abs=1e-3)
    assert max_sync == 0.0                  # the initialiser, returned
    assert optimal_lag == 0                 # the default, returned
    assert not np.any(np.isclose(vals, max_sync, atol=1e-9))


def test_the_sync_statistic_is_an_unnormalised_cross_moment():
    n = 400
    t = np.arange(n)
    a = np.sin(2 * np.pi * t / 50.0)
    b = np.cos(2 * np.pi * t / 50.0)
    _, v1, _, _ = sync_profile(a, b, 20)
    _, v3, _, _ = sync_profile(a, 3.0 * b, 20)
    assert np.allclose(v3, 3.0 * v1, atol=1e-12)
    # a correlation would be unchanged; this is not one
    assert not np.allclose(v3, v1, atol=1e-6)


def test_the_sync_profile_averages_fewer_terms_at_larger_lags():
    """Both numbers are kept so that neither effect is overstated."""
    n, W, tot = 400, 60, 800
    rng = np.random.default_rng(1)
    band = W - 5
    uniform = (2 * 6) / (2 * W + 1)
    shipped = equal_n = 0
    m = n - W
    for _ in range(tot):
        x = (rng.random(n) < 0.05).astype(float)
        y = (rng.random(n) < 0.05).astype(float)
        lags, _, _, ol = sync_profile(x, y, W)
        if abs(ol) >= band:
            shipped += 1
        rv = np.array([
            float(np.mean((x[:-l] * y[l:])[:m])) if l > 0 else
            float(np.mean((x[-l:] * y[:l])[:m])) if l < 0 else
            float(np.mean((x * y)[:m])) for l in lags])
        if abs(lags[int(rv.argmax())]) >= band:
            equal_n += 1
    assert shipped / tot / uniform > 1.4          # measured 1.95 at tot = 2000
    assert equal_n / tot / uniform > 1.2          # measured 1.60 -- the window is not the whole of it
    assert shipped >= equal_n - 0.05 * tot        # the shipped form is the worse of the two


def test_tie_breaking_is_not_the_mechanism():
    """A refuted hypothesis, kept as a test so it is not raised again.

    The scan `if sync_values[i] > max_sync` over ascending i resolves a tie to the most negative
    lag, which looked like it would give the reported lag a sign preference. It does not: ties are
    rare and the sign split is even."""
    n, W, tot = 400, 60, 1000
    rng = np.random.default_rng(1)
    ties = neg = pos = 0
    for _ in range(tot):
        x = (rng.random(n) < 0.05).astype(float)
        y = (rng.random(n) < 0.05).astype(float)
        _, vals, _, ol = sync_profile(x, y, W)
        if int(np.sum(np.isclose(vals, vals.max()))) > 1:
            ties += 1
        neg += ol < 0
        pos += ol > 0
    assert ties / tot < 0.05                                    # measured 0.008
    assert abs(neg - pos) / tot < 0.06                          # measured 0.001


def test_pulsation_is_blind_to_a_constant_slope_by_specification():
    """Not a defect: an observational blind spot that follows from the specification.

    threshold = mean(|diff|) + 2*std(|diff|); a constant slope has std 0, so no
    difference exceeds it and all three outputs are exactly 0. Pulsation is an
    instrument for abrupt change, so being blind to a constant slope is its
    stated scope, not a fault to repair. It is recorded here so that a later
    change which makes a ramp register is caught as a change of meaning. What a
    two-stage gate must not do is rely on pulsation alone to see slow drift.
    """
    ji, asym, power = pulsation(np.linspace(0.0, 1.0, 200))
    assert (ji, asym, power) == (0.0, 0.0, 0.0)
    # a single step is detected, but its power is diluted by the window length
    ji2, asym2, power2 = pulsation(np.r_[np.zeros(100), np.ones(100)])
    assert ji2 == pytest.approx(1.0) and asym2 == pytest.approx(1.0, abs=1e-9)
    assert power2 == pytest.approx(0.005, abs=1e-9)


def test_pulsation_power_is_not_length_normalised():
    rng = np.random.default_rng(0)
    means = {}
    for n in (100, 400, 1600):
        means[n] = float(np.mean([pulsation(rng.standard_normal(n))[2] for _ in range(30)]))
    assert means[400] > 2.0 * means[100]
    assert means[1600] > 2.0 * means[400]
    # power = jump_intensity * n_jumps / n, and both factors grow with n, so the ratio does too


def test_pulsation_is_scale_equivariant_of_degree_one():
    """Intensity and power are homogeneous of degree 1; the jump mask is scale-invariant."""
    rng = np.random.default_rng(5)
    p = rng.standard_normal(200)
    ji0, _, pw0 = pulsation(p)
    for c in (1e-3, 1.0, 1e3):
        ji, _, pw = pulsation(c * p)
        assert ji / c == pytest.approx(ji0, rel=1e-9)
        assert pw / c == pytest.approx(pw0, rel=1e-9)


def test_the_asymmetry_guard_epsilon_breaks_scale_invariance():
    """A finding that only showed up when the invariance was asserted exactly.

    `asymmetry = (P - N) / (P + N + 1e-10)` is not scale-invariant: under `path -> c*path` both
    `P` and `N` scale by `c` but the guard does not, so

        asymmetry(c) = c(P - N) / (c(P + N) + 1e-10)

    which this test checks in closed form against the implementation. The deviation from the
    epsilon-free limit is -1.03e-07 at c = 1e-6 and -1.03e-10 at c = 1e-3, so it is negligible at
    the amplitudes these paths actually take (they are row-normalised to unit norm before any
    diagnostic reads them) -- but the quantity is *not* an invariant, and a Gate 2 that compared
    asymmetries across differently scaled references would be comparing the guard as well."""
    rng = np.random.default_rng(5)
    p = rng.standard_normal(200)
    d = np.diff(p)
    ad = np.abs(d)
    thr = ad.mean() + 2.0 * ad.std()
    P, N = d[d > thr].sum(), np.abs(d[d < -thr]).sum()
    exact = (P - N) / (P + N)
    for c in (1e-6, 1e-3, 1.0, 1e6):
        got = pulsation(c * p)[1]
        closed = c * (P - N) / (c * (P + N) + 1e-10)
        assert got == pytest.approx(closed, abs=1e-14)
        assert abs(got - exact) <= 1.1e-7
    assert abs(pulsation(1e-6 * p)[1] - exact) > 1e-8      # not invariant
    assert abs(pulsation(1e6 * p)[1] - exact) < 1e-12      # invariant only in the limit


def test_two_pulsation_functions_compute_different_formulas():
    s_jumps = inspect.getsource(PJ.compute_pulsation_energy_from_jumps.py_func)
    s_path = inspect.getsource(PJ.compute_pulsation_energy_from_path.py_func)
    assert '(1 + avg_tension)' in s_jumps
    assert '(1 + avg_tension)' not in s_path
    assert '2.0 * np.std' in s_path          # the path form sets its own threshold
    assert 'np.std' not in s_jumps           # the jump form is handed the mask
