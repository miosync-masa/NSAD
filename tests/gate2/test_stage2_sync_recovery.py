"""Stage 2: the repaired lagged synchronisation observer.

The shipped `calculate_sync_profile_jit` is left in place and still tested by
`test_stage1_sync_and_pulsation.py`; these tests are the contract of the
siblings that repair its three recorded defects, together with the
applicability conditions they enforce.
"""

import numpy as np
import pytest

from lambda3_detector.core.jumps_jit import (
    calculate_sync_profile_jit,
    sync_profile_channels_jit,
    sync_profile_reduce_jit,
)


def _anti_pair(n=500, seed=1):
    rng = np.random.default_rng(seed)
    return -np.abs(rng.standard_normal(n)) - 0.2, np.abs(rng.standard_normal(n)) + 0.2


# -------------------------------------------------------------------- defect 1

def test_an_all_negative_profile_no_longer_reports_an_unattained_value():
    a, b = _anti_pair()
    _, _, max_sync_old, lag_old = calculate_sync_profile_jit(a, b, 20)
    lags, cross, _, _, overlap = sync_profile_channels_jit(a, b, 20)
    signed_max, signed_lag, abs_max, abs_lag, sign, n_at = sync_profile_reduce_jit(
        lags, cross, overlap)

    assert (max_sync_old, lag_old) == (0.0, 0)          # the shipped behaviour
    assert not np.any(np.isclose(cross, 0.0, atol=1e-6))
    assert signed_max < 0.0                              # the real maximum is negative
    assert np.any(np.isclose(cross, signed_max))         # and it occurs in the profile
    assert sign == -1.0


# -------------------------------------------------------------------- defect 2

def test_the_five_quantities_are_reported_separately():
    a, b = _anti_pair()
    lags, cross, _, _, overlap = sync_profile_channels_jit(a, b, 20)
    signed_max, signed_lag, abs_max, abs_lag, sign, n_at = sync_profile_reduce_jit(
        lags, cross, overlap)

    assert signed_lag != abs_lag                         # they need not coincide
    assert signed_max == pytest.approx(cross[list(lags).index(signed_lag)])
    assert abs_max == pytest.approx(abs(cross[list(lags).index(abs_lag)]))
    assert abs_max > abs(signed_max)
    assert n_at == len(a) - abs(abs_lag)                 # the overlap is its own field
    assert sign in (-1.0, 0.0, 1.0)


def test_an_entirely_unusable_profile_reports_nan_not_zero():
    a = np.zeros(20)
    b = np.zeros(20)
    lags, cross, corr, stud, overlap = sync_profile_channels_jit(a, b, 18, min_overlap=8)
    # every lag either has too little overlap or zero variance
    assert np.all(np.isnan(corr))
    signed_max, signed_lag, abs_max, abs_lag, sign, n_at = sync_profile_reduce_jit(
        lags, corr, overlap)
    assert np.isnan(signed_max) and np.isnan(abs_max)
    assert (signed_lag, abs_lag, sign, n_at) == (0, 0, 0.0, 0)


# -------------------------------------------------------------------- defect 3

def test_the_studentised_channel_removes_the_endpoint_concentration():
    """The channel an argmax may be taken over, because its null does not move."""
    rng = np.random.default_rng(13)
    W, N, trials = 40, 200, 300
    raw = np.zeros(2 * W + 1)
    stu = np.zeros(2 * W + 1)
    for _ in range(trials):
        u, v = rng.standard_normal(N), rng.standard_normal(N)
        lags, cross, _, stud, _ = sync_profile_channels_jit(u, v, W)
        raw[int(np.nanargmax(cross))] += 1
        stu[int(np.nanargmax(stud))] += 1

    edge = np.r_[0:8, 2 * W - 7:2 * W + 1]
    mid = np.arange(W - 7, W + 8)
    raw_ratio = (raw[edge].sum() / len(edge)) / (raw[mid].sum() / len(mid))
    stu_ratio = (stu[edge].sum() / len(edge)) / (stu[mid].sum() / len(mid))
    assert raw_ratio > 1.3
    assert stu_ratio < raw_ratio
    assert stu_ratio < 1.3


# ------------------------------------------------- two observables, not a rescaling

def test_the_cross_moment_scales_and_the_correlation_does_not():
    rng = np.random.default_rng(2)
    x, y = rng.standard_normal(400), rng.standard_normal(400)
    _, c0, r0, s0, _ = sync_profile_channels_jit(x, y, 10)
    _, c1, r1, s1, _ = sync_profile_channels_jit(10.0 * x, y, 10)

    assert np.allclose(c1, 10.0 * c0, rtol=1e-10)        # degree one in amplitude
    assert np.allclose(r1, r0, rtol=1e-10)               # scale invariant
    assert np.allclose(s1, s0, rtol=1e-10)               # so is the studentised channel
    assert not np.allclose(c0, r0)                        # and they are different numbers


def test_the_cross_moment_channel_reproduces_the_shipped_statistic():
    """The repair must not quietly redefine the quantity it replaces."""
    rng = np.random.default_rng(4)
    a, b = rng.standard_normal(300), rng.standard_normal(300)
    _, old = calculate_sync_profile_jit(a, b, 12)[:2]
    _, new, _, _, overlap = sync_profile_channels_jit(a, b, 12, min_overlap=1)
    assert np.allclose(old, new, rtol=1e-12, atol=1e-15)
    assert np.all(overlap == 300 - np.abs(np.arange(-12, 13)))


def test_the_correlation_matches_numpy_on_a_known_lag():
    rng = np.random.default_rng(5)
    a, b = rng.standard_normal(200), rng.standard_normal(200)
    lags, _, corr, _, _ = sync_profile_channels_jit(a, b, 6)
    for lag in (-4, 0, 3):
        a0 = -lag if lag < 0 else 0
        a1 = len(a) - (lag if lag > 0 else 0)
        b0 = lag if lag > 0 else 0
        b1 = len(b) - (-lag if lag < 0 else 0)
        expected = np.corrcoef(a[a0:a1], b[b0:b1])[0, 1]
        assert corr[list(lags).index(lag)] == pytest.approx(expected, rel=1e-9)
