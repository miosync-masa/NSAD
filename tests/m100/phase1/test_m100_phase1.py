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
