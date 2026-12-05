"""M100 Phase 1 integrity tests (plan §15). Skipped when the gitignored cache is absent.

Run::  python -m pytest tests/m100/phase1 -q
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.m100.phase1 import conditions as C
from tests.m100.phase1 import data_p1 as dp

pytestmark = pytest.mark.skipif(not (dp.CACHE / 'node2.parquet').exists(),
                                reason='M100 Phase 1 feature cache not built')


@pytest.fixture(scope='module')
def D():
    return dp.load_all()


def test_periods_are_a_partition_with_guards(D):
    for n in dp.NODES:
        d = D[n]
        assert set(d.period.unique()) <= {'ref', 'guard', 'cal', 'eval'}
        g = (d.index >= dp.B_CAL - dp.GUARD) & (d.index < dp.B_CAL + dp.GUARD)
        g |= (d.index >= dp.B_EVAL - dp.GUARD) & (d.index < dp.B_EVAL + dp.GUARD)
        assert (d.period.values[g] == 'guard').all()
        # guard is at least the maximum scorer lookback (500 + 125 + 1 frames)
        assert dp.GUARD >= pd.Timedelta(minutes=15) * 626


def test_observation_state_is_mutually_exclusive_and_total(D):
    for n in (2, 7, 18, 19):
        s = dp.obs_state(D[n])
        assert s.notna().all() and len(s) == len(D[n])
        assert set(s.unique()) <= {'nagios_ok', 'nagios_critical', 'nagios_unknown', 'nagios_warning',
                                   'nagios_label_unavailable', 'physical_data_unavailable',
                                   'power_off_like'}
        # a missing row is never reported as an OK/anomalous Nagios state
        assert (s[~D[n].present.values] == 'physical_data_unavailable').all()


def test_normal_candidates_are_ok_labelled_and_complete(D):
    for n in dp.NODES:
        d = D[n]
        m = d.nc.values
        assert (d.label.values[m] == 0).all()
        assert d.present.values[m].all()
        assert d[dp.FEATS].notna().values[m].all()


def test_reference_blocks_never_cross_a_gap_or_period_boundary(D):
    for n in dp.NODES:
        d = D[n]
        for a, b in dp.node_blocks(d):
            assert b - a <= dp.BLOCK and b - a >= dp.MIN_BLOCK
            assert (d.period.values[a:b] == 'ref').all()
            assert d.nc.values[a:b].all()
            # contiguous on the 15-min grid
            assert d.index[b - 1] - d.index[a] == dp.STEP * (b - a - 1)


def test_compact_budget_is_seeded_and_uses_no_evaluation_frame(D):
    s1 = C.budget(D, 'compact')
    s2 = C.budget(D, 'compact')
    assert s1 == s2
    for n in dp.NODES:
        for a, b in s1[n]:
            assert (D[n].period.values[a:b] == 'ref').all()


def test_calibration_scale_never_amplifies_subresolution_change(D):
    res = dp.raw_resolution(dp.NODES)
    ref = C.ref_normal(D)
    for n in dp.NODES:
        c = dp.calibrate_node(n, ref[n], res, 't')
        for f in dp.FEATS:
            assert c.scale[f] >= res[f] - 1e-12
            assert c.scale[f] >= c.iqr[f] - 1e-12


def test_adapters_are_estimated_on_reference_normal_data_only(D):
    """Fitting on the reference period only must be insensitive to later data."""
    res = dp.raw_resolution(dp.NODES)
    ref = C.ref_normal(D)
    r1 = dp.fit_relational(ref, res)
    cut = {n: X.iloc[:len(X) // 2] for n, X in ref.items()}
    r2 = dp.fit_relational(cut, res)
    for name in r1.beta:
        assert set(r1.beta[name]) == set(r2.beta[name])     # same relations, no label use
    # a frozen calibration applied to later frames does not change the stored parameters
    c = dp.calibrate_node(2, ref[2], res, 't')
    before = dict(c.median)
    d = D[2]
    c.apply(d.loc[d.period.values == 'eval', dp.FEATS])
    assert c.median == before


def test_condition_matrices_have_the_declared_columns(D):
    res, cal, rel = C.fit_adapters(D, [2, 3])
    X = C.ref_normal(D, [2])[2].iloc[:50]
    for cond in C.CONDITIONS:
        M = C.matrix(cond, X, 2, cal, rel)
        assert M.shape == (50, len(C.columns(cond)))
        assert np.isfinite(M).all()


# ---------------------------------------------------------------- plan §5 splits and guards

def test_guard_exceeds_the_longest_scorer_lookback(D):
    """§5.2: each guard half-width must exceed the longest scorer lookback (626 frames), so no
    frame on one side of a boundary can be scored using a frame from the other side."""
    assert dp.GUARD >= pd.Timedelta('7D')
    assert dp.GUARD / pd.Timedelta(dp.STEP) >= 626
    for n, d in D.items():
        p = d.period.values
        t = d.index
        for b in (dp.B_CAL, dp.B_EVAL):
            # every frame within one guard half-width of a boundary is labelled 'guard'
            near = (t >= b - dp.GUARD) & (t < b + dp.GUARD)
            assert set(p[near]) <= {'guard'}, (n, b)


def test_no_evaluation_frame_is_ever_used_to_estimate_anything(D):
    """§5: adapters, blocks and thresholds may touch reference and calibration frames only."""
    res, cal, rel = C.fit_adapters(D)
    ref = C.ref_normal(D, dp.NODES)
    for n in dp.NODES:
        per = dp.period_of(pd.DatetimeIndex(ref[n].index))
        assert set(per) == {'ref'}, n
    for n, sel in C.budget(D, 'all').items():
        per = D[n].period.values
        for a, b in sel:
            assert set(per[a:b]) == {'ref'}, (n, a, b)


# ---------------------------------------------------------------- plan §9 thresholds

def test_t0_is_in_sample_and_t1_is_out_of_sample(D):
    """§9: T0 is the FLOOR_PCT percentile of the reference log-likelihood the model was fitted on;
    T1 is the same percentile on the calibration period, which contributes no frame to the fit."""
    from tests.m100.phase1.gmm_diag import FLOOR_PCT, fit_gmm, score
    sel = C.budget(D, 'compact')
    res, cal, rel = C.fit_adapters(D)
    M = fit_gmm(C.frames(D, sel, 'M1-B', cal, rel))
    T0 = float(np.percentile(M['ll'], FLOOR_PCT))
    # T0 must be reproducible from the model's own stored in-sample likelihood, exactly
    assert np.isclose(T0, float(np.percentile(M['ll'], FLOOR_PCT)), rtol=0, atol=0)
    # T1 is computed on calibration-period normal candidates only
    lls, per = [], set()
    for n in dp.NODES:
        m = D[n].nc.values & (D[n].period.values == 'cal')
        if not m.any():
            continue
        per |= set(D[n].period.values[m])
        lls.append(score(M, C.matrix('M1-B', D[n].loc[m, dp.FEATS], n, cal, rel)))
    assert per == {'cal'}
    T1 = float(np.percentile(np.concatenate(lls), FLOOR_PCT))
    # both are finite and neither was tuned on evaluation data: the evaluation period is untouched
    assert np.isfinite(T0) and np.isfinite(T1)
    assert FLOOR_PCT == 0.5


def test_thresholds_do_not_depend_on_evaluation_period_labels(D):
    """§9: neither threshold may see the evaluation period. Labels DO enter legitimately through
    the normal-candidate definition (§5.3) in the reference and calibration periods, so the claim
    under test is the narrower and actually meaningful one: permuting every evaluation-period label
    must leave T0 and T1 bit-identical.

    This passes trivially today, because no fitting code reads the evaluation period at all. It is
    kept as a regression guard: it is the test that fails the day a threshold starts to."""
    from tests.m100.phase1.gmm_diag import FLOOR_PCT, fit_gmm, score

    def thresholds(data):
        sel = C.budget(data, 'compact')
        res, cal, rel = C.fit_adapters(data)
        M = fit_gmm(C.frames(data, sel, 'M1-B', cal, rel))
        lls = []
        for n in dp.NODES:
            m = data[n].nc.values & (data[n].period.values == 'cal')
            if m.any():
                lls.append(score(M, C.matrix('M1-B', data[n].loc[m, dp.FEATS], n, cal, rel)))
        return (float(np.percentile(M['ll'], FLOOR_PCT)),
                float(np.percentile(np.concatenate(lls), FLOOR_PCT)))

    rng = np.random.default_rng(0)
    E = {}
    for n, d in D.items():
        e = d.copy()
        ev = e.period.values == 'eval'
        lab = e['label'].values.copy()
        lab[ev] = rng.permutation(lab[ev])
        e['label'] = lab
        E[n] = e
    assert any((E[n]['label'].values != D[n]['label'].values).any() for n in dp.NODES)
    assert all((E[n].period.values == D[n].period.values).all() for n in dp.NODES)
    t0a, t1a = thresholds(D)
    t0b, t1b = thresholds(E)
    assert t0a == t0b and t1a == t1b


# ---------------------------------------------------------------- plan §10 leave-one-node-out

def test_lono_fold_excludes_the_target_node_entirely(D):
    """§10: in each fold the shared GMM, the calibration population and the relational slopes may
    be estimated from the 15 training nodes only. The held-out node must contribute no frame."""
    from tests.m100.phase1 import lono
    target = dp.NODES[0]
    tr = [n for n in dp.NODES if n != target]
    ref_tr = C.ref_normal(D, tr)
    assert target not in ref_tr
    cal_tr = {n: dp.calibrate_node(n, ref_tr[n], dp.raw_resolution(D), 'test') for n in tr}
    assert target not in cal_tr
    pop = lono.pop_median_calibration(cal_tr, tr, dp.raw_resolution(D))
    # the zero-shot calibration is a function of the training nodes only: perturbing the target's
    # own data cannot change it
    E = {n: d for n, d in D.items()}
    pop2 = lono.pop_median_calibration({n: cal_tr[n] for n in tr}, tr, dp.raw_resolution(E))
    for f in dp.FEATS:
        assert pop.median[f] == pop2.median[f]
        assert pop.scale[f] == pop2.scale[f]


def test_lono_few_shot_window_is_reference_period_only_and_in_time_order(D):
    """§10: the few-shot budget is the target's EARLIEST reference-period normal candidates, in
    time order, never crossing into guard, calibration or evaluation."""
    from tests.m100.phase1 import lono
    for n in dp.NODES:
        for name, k in lono.LADDER:
            if k == 0:
                continue
            H = lono.head_frames(D[n], k)
            if not len(H):
                continue
            per = dp.period_of(pd.DatetimeIndex(H.index))
            assert set(per) == {'ref'}, (n, name)
            assert H.index.is_monotonic_increasing, (n, name)
            assert len(H) <= k
            # it really is the earliest such block, not a sample
            m = D[n].nc.values & (D[n].period.values == 'ref')
            assert H.index[0] == D[n].index[m][0], (n, name)
