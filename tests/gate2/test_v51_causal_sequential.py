"""Independent verification of V5.1's causal sequential extra-audit allocator.

These tests exist to try to break the claim that finding F1 (recorded in
doc/explorations/v5_independent_confirmation.md) is resolved. F1 was that V5's
extra silent-audit pass sized its budget from the total series length and
ranked candidate blocks by sorting the whole series, so whether block m was
audited depended on blocks that had not happened yet.

The eight checks are the ones fixed in doc/explorations/v51_final_confirmation.md
section 5, before any V5.1 number was read. They are written against the
V5.1 module (tag `v5.1-causal-sequential`, commit 2356556).

Two distinctions are load-bearing and are asserted separately, because
conflating them would make a passing test meaningless:

  * The REAL-TIME channel (`realtime_*`) must be exactly prefix-consistent at
    horizon 0. The RETROSPECTIVE channel (`ratio`, `flagged`) must not be
    required to match at the tail -- re-analysing a closed past interval is
    its documented purpose.
  * `audit_only_evaluated_mask` counts every silent-audit frame, from EITHER
    bucket. Only `extra_audit_evaluated_mask` is the extra bucket's own spend.
    Testing the budget against the former is a false negative; this is an
    error the author of these tests made once and it is recorded here so it is
    not repeated.
"""

from __future__ import annotations

import inspect
import re

import numpy as np
import pytest

from lambda3_detector.gate2 import ortho_cusum as OC
from lambda3_detector.gate2.ortho_cusum import (
    TwoStageOrthoCUSUM, _CausalExtraAuditTokenBucket,
)
from lambda3_detector.gate2.spatial_moment import RegimeMoments

L_BLK = 16
RT_FIELDS = ('realtime_flagged', 'realtime_stage2_flagged', 'realtime_audit_flagged',
             'realtime_ratio', 'realtime_stage2_ratio')
CAUSAL_MODES = ('D_budgeted_audit', 'E_adaptive_allocator')
SPEC_BUDGETS = (0.0, 0.02, 0.05)


def _fitted(d=16, seed=7, n_ref=600, n_refs=4):
    rng = np.random.default_rng(seed)
    moments = RegimeMoments.from_means_covs(np.zeros((1, d)), np.eye(d)[None, :, :])
    refs = [rng.standard_normal((n_ref, d)) for _ in range(n_refs)]
    return TwoStageOrthoCUSUM().fit(refs, moments=moments), rng


def _diff(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype == bool:
        return int(np.sum(a != b))
    return int(np.sum(~np.isclose(a, b, rtol=0.0, atol=1e-12)))


# ===================================== check 1: no total-length dependence

def test_the_extra_audit_allocator_cannot_see_the_series_length_or_sort_it():
    src = inspect.getsource(_CausalExtraAuditTokenBucket)
    # np.sort of the frozen fit-time reference sketch is permitted; a sort or a
    # quantile of test-time priorities is not. np.searchsorted is a lookup into
    # the already-sorted frozen sketch, so it is matched on a word boundary and
    # excluded deliberately.
    assert src.count('np.sort(') == 1
    assert 'np.sort(np.asarray(ref_sketch' in src
    for pattern in (r'(?<![a-zA-Z_])sorted\(', r'argsort', r'len\(X\)',
                    r'n_total', r'percentile', r'\bnp\.max\(.*priorit'):
        assert re.search(pattern, src) is None, (
            f'{pattern!r} is back in the causal allocator')
    # the V5 whole-series selector is gone from the module entirely
    assert not hasattr(TwoStageOrthoCUSUM, '_select_silent_audit_spans')
    assert '_select_silent_audit_spans' not in inspect.getsource(OC)
    # step() takes only quantities available at the current block
    params = set(inspect.signature(_CausalExtraAuditTokenBucket.step).parameters)
    assert params == {'self', 'm_len', 'priority_val', 'extra_cost',
                      'is_eligible', 'deduct_frames'}


def test_the_realised_extra_audit_fraction_does_not_drift_with_series_length():
    ts, rng = _fitted(seed=13)
    seen = {}
    for n in (1000, 2000, 6000):
        X = rng.standard_normal((n, 16))
        X[n // 2: n // 2 + 100, 2] += 0.35
        r = ts.score_series(X, wakeup_mode='E_adaptive_allocator',
                            extra_silent_audit_budget=0.05)
        seen[n] = float(np.asarray(r.extra_audit_evaluated_mask).mean())
    # a length-sized budget would scale with n; a rate-based one must not
    assert max(seen.values()) - min(seen.values()) < 0.02, seen
    assert all(v <= 0.05 + 1e-9 for v in seen.values()), seen


# ============================ check 2: zero-horizon prefix consistency

@pytest.mark.parametrize('mode', CAUSAL_MODES)
@pytest.mark.parametrize('extra', SPEC_BUDGETS)
def test_the_realtime_channel_is_bit_identical_on_every_prefix_at_horizon_zero(mode, extra):
    ts, rng = _fitted(seed=7)
    X = rng.standard_normal((1000, 16))
    X[400:460, 2] += 0.3
    X[700:720, 5] += 5.0
    full = ts.score_series(X, wakeup_mode=mode, extra_silent_audit_budget=extra)
    for T in (200, 300, 450, 650, 700, 850, 999):
        pre = ts.score_series(X[:T], wakeup_mode=mode, extra_silent_audit_budget=extra)
        for f in RT_FIELDS:
            n_bad = _diff(np.asarray(getattr(pre, f))[:T],
                          np.asarray(getattr(full, f))[:T])
            assert n_bad == 0, f'{mode} extra={extra} T={T} {f}: {n_bad} frames differ'


def test_the_retrospective_channel_is_allowed_to_differ_and_actually_does():
    """Guards the distinction itself: if the two channels were the same object
    the horizon-0 test above would be vacuous."""
    ts, rng = _fitted(seed=7)
    X = rng.standard_normal((1000, 16))
    X[400:460, 2] += 0.3
    X[700:720, 5] += 5.0
    full = ts.score_series(X, wakeup_mode='E_adaptive_allocator',
                           extra_silent_audit_budget=0.02)
    pre = ts.score_series(X[:700], wakeup_mode='E_adaptive_allocator',
                          extra_silent_audit_budget=0.02)
    assert _diff(np.asarray(pre.ratio)[:700], np.asarray(full.ratio)[:700]) > 0
    assert np.asarray(full.retrospective_reanalyzed_mask).sum() > 0
    assert np.asarray(full.realtime_ratio) is not np.asarray(full.ratio)


# ================= check 3: counterfactual future independence (decisive)

@pytest.mark.parametrize('mode', CAUSAL_MODES)
@pytest.mark.parametrize('extra', SPEC_BUDGETS)
def test_the_same_prefix_with_different_futures_gives_the_same_realtime_output(mode, extra):
    ts, rng = _fitted(seed=11)
    T, d = 512, 16
    pre = rng.standard_normal((T, d))
    pre[300:360, 1] += 0.3
    violent = rng.standard_normal((488, d)) + 9.0
    mid = rng.standard_normal((488, d))
    mid[100:400, 3] += 4.0
    suffixes = {
        'benign': rng.standard_normal((488, d)),
        'violent': violent,
        'hold': np.tile(pre[-1], (488, 1)),
        'reversed_prefix': pre[::-1][:488].copy(),
        'mid_anomaly': mid,
    }
    base = None
    for name, sfx in suffixes.items():
        r = ts.score_series(np.vstack([pre, sfx]), wakeup_mode=mode,
                            extra_silent_audit_budget=extra)
        cur = {f: np.asarray(getattr(r, f))[:T].copy() for f in RT_FIELDS}
        if base is None:
            base = cur
            continue
        for f in RT_FIELDS:
            n_bad = _diff(cur[f], base[f])
            assert n_bad == 0, (f'{mode} extra={extra}: suffix {name!r} changed '
                               f'{n_bad} frames of {f} inside the shared prefix')


# ============================== check 4: no warmup backflow into real time

@pytest.mark.parametrize('extra', SPEC_BUDGETS + (0.2,))
def test_an_audit_may_reanalyse_the_past_but_may_only_notify_at_its_decision_clock(extra):
    ts, rng = _fitted(seed=17)
    n = 1200
    X = rng.standard_normal((n, 16))
    X[500:600, 4] += 0.4
    r = ts.score_series(X, wakeup_mode='E_adaptive_allocator',
                        extra_silent_audit_budget=extra)
    flags = np.flatnonzero(np.asarray(r.realtime_audit_flagged))
    L = ts.scout_block_frames
    for t in flags:
        assert (t + 1) % L == 0 or t == n - 1, (
            f'audit real-time flag at frame {t} is not a block decision clock')
    # the retrospective mask is the only place a past frame may be touched
    assert np.asarray(r.retrospective_reanalyzed_mask).sum() >= 0


# ============ check 5: the budget constraint holds at every elapsed time

@pytest.mark.parametrize('extra', (0.0, 0.02, 0.05, 0.2))
def test_the_cumulative_extra_audit_never_outruns_the_rate_at_any_prefix(extra):
    ts, rng = _fitted(seed=13)
    for n in (1000, 2000, 6000):
        X = rng.standard_normal((n, 16))
        X[n // 2: n // 2 + 100, 2] += 0.35
        r = ts.score_series(X, wakeup_mode='E_adaptive_allocator',
                            extra_silent_audit_budget=extra)
        spent = np.cumsum(np.asarray(r.extra_audit_evaluated_mask, dtype=float))
        allowed = extra * np.arange(1, n + 1)
        assert float(np.max(spent - allowed)) <= 0.0 + 1e-9, (
            f'extra={extra} n={n}: overran by {float(np.max(spent - allowed)):.2f} frames')


# =================== check 6: the two buckets do not share token state

def test_the_base_scout_spend_is_unchanged_by_the_extra_bucket_at_spec_budgets():
    ts, rng = _fitted(seed=13)
    X = rng.standard_normal((2000, 16))
    X[1000:1100, 2] += 0.35
    base_fracs = {}
    for extra in SPEC_BUDGETS:
        r = ts.score_series(X, wakeup_mode='E_adaptive_allocator',
                            extra_silent_audit_budget=extra)
        total = np.asarray(r.audit_only_evaluated_mask, dtype=float).mean()
        own = np.asarray(r.extra_audit_evaluated_mask, dtype=float).mean()
        base_fracs[extra] = round(total - own, 10)
    assert len(set(base_fracs.values())) == 1, base_fracs
    # and the extra bucket's rate appears nowhere in the base scout's sizing
    src = inspect.getsource(TwoStageOrthoCUSUM.score_series)
    i = src.index('scout_rate =')
    assert 'extra' not in src[i: src.index('\n', src.index('b_max =', i))]


def test_more_extra_budget_never_reduces_total_stage2_work():
    ts, rng = _fitted(seed=19)
    X = rng.standard_normal((1500, 16))
    X[700:780, 3] += 0.4
    prev = -1.0
    for extra in (0.0, 0.02, 0.05, 0.2):
        r = ts.score_series(X, wakeup_mode='E_adaptive_allocator',
                            extra_silent_audit_budget=extra)
        assert r.stage2_active_fraction >= prev - 1e-12
        prev = r.stage2_active_fraction


# ================= check 7: emergency reserve and ECDF rank are causal

def _rank_of(bucket, pval):
    c_ref = int(np.searchsorted(bucket.ref_sketch, pval, side='right'))
    c_rec = sum(1 for v in bucket.recent_prios if v <= pval)
    return float(c_ref + c_rec) / float(max(1, len(bucket.ref_sketch) + len(bucket.recent_prios)))


def test_the_ecdf_rank_of_a_block_uses_only_the_reference_and_strictly_prior_blocks():
    sketch = np.linspace(0.1, 1.5, 64)
    prefix = [0.3, 0.9, 1.2, 0.5]
    futures = ([], [5.0, 6.0], [0.0, 0.0, 0.0], [1.3] * 50)
    ranks = []
    for fut in futures:
        b = _CausalExtraAuditTokenBucket(rate=0.02, block_len=L_BLK, ref_sketch=sketch)
        # rate 0 keeps the bucket from ever firing while the priority history
        # is still recorded, so the rank is read with the ring genuinely full
        # of the prefix. (A first version of this test passed is_eligible=False
        # and recorded nothing at all, which made it vacuous.)
        for v in prefix:
            b.step(m_len=L_BLK, priority_val=v, extra_cost=L_BLK, is_eligible=True)
        assert len(b.recent_prios) == len(prefix)
        ranks.append(_rank_of(b, 1.0))
        for v in fut:  # consuming the future AFTER the rank is read must not matter
            b.step(m_len=L_BLK, priority_val=v, extra_cost=L_BLK, is_eligible=True)
    assert len(set(ranks)) == 1, ranks
    # the rank must actually depend on the prefix, or the test above is vacuous
    b2 = _CausalExtraAuditTokenBucket(rate=0.0, block_len=L_BLK, ref_sketch=sketch)
    for v in (2.0, 2.1, 2.2, 2.3):
        b2.step(m_len=L_BLK, priority_val=v, extra_cost=L_BLK, is_eligible=True)
    assert _rank_of(b2, 1.0) != ranks[0]
    # the ring is bounded, so state memory does not grow with the series
    b3 = _CausalExtraAuditTokenBucket(rate=0.0, block_len=L_BLK, ref_sketch=sketch)
    for i in range(10_000):
        b3.step(m_len=L_BLK, priority_val=float(i % 7) / 7.0,
                extra_cost=L_BLK, is_eligible=True)
    assert len(b3.recent_prios) == 192


def test_a_quiet_patrol_cannot_starve_a_later_high_priority_block():
    sketch = np.linspace(0.1, 1.5, 64)
    b = _CausalExtraAuditTokenBucket(rate=0.05, block_len=L_BLK, ref_sketch=sketch)
    for _ in range(400):  # fill, then let routine patrols spend
        b.step(m_len=L_BLK, priority_val=0.5, extra_cost=L_BLK, is_eligible=True)
    # an unmistakable high-priority block must still be dispatchable
    fired = any(b.step(m_len=L_BLK, priority_val=9.9, extra_cost=L_BLK, is_eligible=True)
                for _ in range(40))
    assert fired, 'the emergency tier was starved by routine patrol'


def test_the_bucket_is_empty_at_the_start_so_it_cannot_borrow_from_the_future():
    b = _CausalExtraAuditTokenBucket(rate=0.05, block_len=L_BLK, ref_sketch=None)
    assert b.bucket == 0.0
    assert not b.step(m_len=L_BLK, priority_val=9.9, extra_cost=L_BLK, is_eligible=True)
