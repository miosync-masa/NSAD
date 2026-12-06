"""Stage 2: the winding number's sampling condition, kept separate from its residual.

The correction this file fixes. `|Q - round(Q)|` near zero does NOT mean the
sampling saw the rotation. The closed cycle's raw phase differences telescope to
zero and wrapping only adds whole turns, so the residual is near zero for every
input -- including one whose continuous winding number is nine times what is
reported. Observability is a question about the band limit and the sampling
interval, which are not in the data, so it gets its own function and its own
tests.
"""

from __future__ import annotations

import numpy as np
import pytest

from lambda3_detector.core.topology_jit import (
    compute_topological_charge_closed_jit as closed_charge,
    compute_winding_quality_jit as quality,
    winding_sampling_condition as condition,
)


# --------------------------------------------------- the counterexample itself

def test_two_signals_with_nine_fold_different_winding_give_the_same_samples():
    """n = 8, delay one sample: cos(2*pi*t) and cos(18*pi*t) sample to one vector.

    9 = 1 (mod 8), so the two differ only by float64 argument reduction --
    measured max|a - b| = 3.2e-15, which is below any tolerance a diagnostic
    could use. Not bit-identical: an earlier version of this test asserted
    that and it was wrong. The point is unaffected and is the strongest form
    of it: it is not that the diagnostic is weak, it is that there is
    essentially nothing to diagnose -- one sampled path, two continuous
    trajectories nine turns apart.
    """
    n = 8
    t = np.arange(n) / n
    slow = np.cos(2 * np.pi * 1.0 * t)
    fast = np.cos(2 * np.pi * 9.0 * t)
    assert np.max(np.abs(slow - fast)) < 1e-14              # the same vector, to float64

    for x in (slow, fast):
        Q, residual = closed_charge(x)
        assert Q == pytest.approx(-1.0, abs=1e-12)          # both report -1
        assert residual < 1e-15                             # both look clean


def test_no_path_side_quality_measure_separates_them():
    n = 8
    t = np.arange(n) / n
    a = quality(np.cos(2 * np.pi * 1.0 * t))
    b = quality(np.cos(2 * np.pi * 9.0 * t))
    for x, y in zip(a, b):
        assert x == pytest.approx(y, abs=1e-12)             # the same three numbers
    assert a[2] == pytest.approx(0.5, abs=1e-12)            # max|dphi|/pi, well under 1


def test_the_sampling_condition_does_separate_them():
    """Because it is given the band limit, which the samples do not carry."""
    dt = 1.0 / 8.0
    slow = condition(f_max=1.0, dt=dt, n_samples=8)
    fast = condition(f_max=9.0, dt=dt, n_samples=8)
    assert slow['certified'] is True
    assert fast['certified'] is False
    assert slow['samples_per_period'] == pytest.approx(8.0)
    assert fast['samples_per_period'] == pytest.approx(8.0 / 9.0)
    assert 'fold' in fast['reason']


# --------------------------------------- what the path-side guard does and does not do

def test_the_path_side_guard_fires_near_the_fold_and_is_silent_at_its_multiples():
    """Measured, and the reason it is reported but never read as certification."""
    n = 64
    t = np.arange(n) / n
    def mx(f):
        return quality(np.cos(2 * np.pi * f * t))[2]

    # near the fold it does warn
    assert mx(31) > 0.99
    assert mx(32) == pytest.approx(1.0, abs=1e-9)
    assert mx(40) > 0.85
    # at integer multiples of the fold it reads exactly what f = 1 reads
    assert mx(63) == pytest.approx(mx(1), abs=1e-12)
    assert mx(65) == pytest.approx(mx(1), abs=1e-12)
    assert mx(1) == pytest.approx(0.5, abs=1e-12)


def test_the_charge_is_wrong_wherever_the_condition_is_not_certified():
    """Pins the measured aliasing table, so a change of embedding is caught."""
    n = 64
    t = np.arange(n) / n
    measured = {}
    for f in (1, 5, 15, 31, 32, 33, 40, 63, 65):
        Q, residual = closed_charge(np.cos(2 * np.pi * f * t))
        measured[f] = Q
        assert residual < 1e-14                     # the residual is clean throughout
    # below the fold, Q is the true winding number
    for f in (1, 5, 15, 31):
        assert measured[f] == pytest.approx(-float(f), abs=1e-9)
        assert condition(f, 1.0 / n, n)['certified'] is (2.0 * f / n < 0.8)
    # at and above it, Q is wrong while the residual stays clean
    assert measured[32] == pytest.approx(0.0, abs=1e-9)        # the rotation vanishes
    assert measured[33] == pytest.approx(-31.0, abs=1e-9)
    assert measured[40] == pytest.approx(-24.0, abs=1e-9)
    assert measured[63] == pytest.approx(-1.0, abs=1e-9)
    assert measured[65] == pytest.approx(-1.0, abs=1e-9)
    for f in (32, 33, 40, 63, 65):
        assert condition(f, 1.0 / n, n)['certified'] is False


def test_the_residual_never_distinguishes_a_certified_case_from_an_aliased_one():
    n = 64
    t = np.arange(n) / n
    clean = closed_charge(np.cos(2 * np.pi * 5 * t))[1]
    aliased = closed_charge(np.cos(2 * np.pi * 40 * t))[1]
    assert clean < 1e-14 and aliased < 1e-14
    # and the aliased one is the *smaller* of the two, so no threshold can order them
    assert aliased <= clean


# ------------------------------------------------------- the condition's own contract

def test_the_fold_itself_is_not_certified():
    c = condition(f_max=0.5, dt=1.0, n_samples=64)
    assert c['phase_advance_over_pi'] == pytest.approx(1.0)
    assert c['certified'] is False


def test_a_margin_at_or_above_the_fold_is_refused():
    for bad in (1.0, 1.5, 0.0, -0.2):
        with pytest.raises(ValueError):
            condition(f_max=0.1, dt=1.0, margin=bad)


def test_non_finite_or_non_positive_inputs_are_not_certified_and_say_why():
    for f, d in ((np.nan, 1.0), (1.0, np.inf), (0.0, 1.0), (1.0, -1.0)):
        c = condition(f_max=f, dt=d)
        assert c['certified'] is False
        assert c['reason']


def test_too_few_samples_to_close_a_cycle_is_not_certified():
    c = condition(f_max=0.01, dt=1.0, n_samples=3)
    assert c['phase_advance_over_pi'] < 0.1          # the band limit is fine
    assert c['certified'] is False                   # the cycle is not
    assert 'cycle' in c['reason']


def test_the_condition_is_a_pure_function_of_its_declared_inputs():
    """It must not be tempted into reading a path: there is no path argument."""
    import inspect
    sig = inspect.signature(condition)
    assert list(sig.parameters) == ['f_max', 'dt', 'n_samples', 'margin']
