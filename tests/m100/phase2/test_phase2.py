"""M100 Phase 2 (Rack 30) — integrity tests for the plan's §10.

These assert the properties the plan claims, not that any number is good. Tests that need the
gitignored feature cache or a scored run skip when it is absent.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from tests.m100.phase0 import audit_m100 as A0
from tests.m100.phase1 import data_p1 as d1
from tests.m100.phase2 import conditions_p2 as C
from tests.m100.phase2 import data_p2 as dp
from tests.m100.phase2 import retention_firing as RF
from tests.m100.phase2.nsad_rack30 import MIN_RUN, eval_runs

CACHED = all((dp.CACHE / f'node{n}.parquet').exists() for n in dp.NODES)
cache_only = pytest.mark.skipif(not CACHED, reason='phase-2 feature cache absent')


def test_the_feature_and_relation_definitions_are_the_phase1_objects():
    """§4.1: Phase 2 imports the Phase 1 definitions; it does not keep a second copy that could
    drift. Identity, not equality."""
    assert dp.FEATS is d1.FEATS
    assert dp.DIRECT is d1.DIRECT and dp.DERIVED is d1.DERIVED
    assert dp.RELATIONS is d1.RELATIONS
    assert dp.calibrate_node is d1.calibrate_node and dp.fit_relational is d1.fit_relational
    assert dp.BLOCK == 384 and dp.MIN_BLOCK == 96 and len(dp.FEATS) == 20


def test_normal_candidate_buffer_and_minimum_length_are_the_phase0_constants():
    """§4.2: the rule is Phase 0's, re-applied to rack 30; the constants are not re-chosen."""
    assert dp.NORMAL_BUFFER == A0.NORMAL_BUFFER
    assert dp.NORMAL_MIN_LEN == A0.NORMAL_MIN_LEN


def test_guard_exceeds_the_longest_scorer_lookback():
    """§5.1: 500 + 125 + 1 frames at 15 min = 6.51 d, and the guard is 7 d on each side."""
    assert dp.GUARD >= (500 + 125 + 1) * dp.STEP
    assert dp.B_CAL < dp.B_EVAL


def test_the_rack30_split_is_its_own_and_not_the_rack0_split():
    """§5.1: the coincidence of the two racks' boundaries is an observation, not a copy."""
    assert dp.B_CAL != d1.B_CAL and dp.B_EVAL != d1.B_EVAL
    assert dp.NODES != d1.NODES and set(dp.NODES).isdisjoint(d1.NODES)


def test_no_phase2_module_reads_a_rack0_phase1_result():
    """§0: no Phase 1 *result* may select anything here. Importing Phase 1 *definitions* is the
    point of §4.1; reading `results/m100_phase1` or the rack-0 split constants is not."""
    src = {p.name: p.read_text() for p in (dp.REPO_ROOT / 'tests' / 'm100' / 'phase2').glob('*.py')
           if p.name != 'test_phase2.py'}
    for name, txt in src.items():
        assert 'm100_phase1' not in txt, name
        assert not re.search(r'd1\.B_(CAL|EVAL)|data_p1\.B_(CAL|EVAL)', txt), name
        for bad in ('B_CAL,', 'B_EVAL,'):
            assert f'import {bad}' not in txt, name


@cache_only
def test_no_evaluation_frame_enters_any_estimated_quantity():
    """§5.2: every frame the adapters see is reference-period and a normal candidate."""
    D = dp.load_all()
    ref = C.ref_normal(D)
    for n, X in ref.items():
        per = D[n].loc[X.index, 'period'].to_numpy()
        assert set(per) == {'ref'}
        assert D[n].loc[X.index, 'nc'].all()
        assert X.index.max() < dp.B_CAL - dp.GUARD


@cache_only
def test_every_reference_block_lies_inside_one_contiguous_normal_candidate_run():
    """§7: a block never crosses a gap, a non-candidate frame or a period boundary."""
    D = dp.load_all()
    for kind in ('all', 'compact'):
        sel = C.budget(D, kind)
        for n, blocks in sel.items():
            d = D[n]
            for a, b in blocks:
                assert b - a >= dp.MIN_BLOCK and b - a <= dp.BLOCK
                assert d.nc.values[a:b].all()
                assert set(d.period.values[a:b]) == {'ref'}
                # contiguous on the 15-min grid
                assert d.index[b - 1] - d.index[a] == (b - a - 1) * dp.STEP


@cache_only
def test_evaluation_runs_are_contiguous_scorable_and_inside_the_evaluation_period():
    """§8: each scored series is a maximal run of contiguous core_ok evaluation frames."""
    D = dp.load_all()
    for n in dp.NODES[:4]:
        d = D[n]
        for a, b in eval_runs(d):
            assert b - a >= MIN_RUN
            assert d.core_ok.values[a:b].all()
            assert set(d.period.values[a:b]) == {'eval'}
            assert d.index[b - 1] - d.index[a] == (b - a - 1) * dp.STEP
            # maximal: the frame on each side is not an extension of this run
            for k in (a - 1, b):
                if 0 <= k < len(d):
                    assert not (d.core_ok.values[k] and d.period.values[k] == 'eval')


def test_retention_r_is_reciprocal_and_the_reversal_window_is_what_it_claims():
    """§9: r(a,b) = 1/r(b,a), and a direction can flip only inside the stated window.

    Pure logic on a synthetic retention table -- no data, no model."""
    R = pd.DataFrame([
        dict(node=1, lag_frames=1, lag='15min', view='v', state=0, occ=1000, tot=900),
        dict(node=1, lag_frames=1, lag='15min', view='v', state=1, occ=1000, tot=990),
    ])
    R['retention'] = R.tot / R.occ
    P = RF.pair_bias(R, min_occ=1)
    assert len(P) == 1
    r = float(P.r.iloc[0])
    assert r == pytest.approx((1000 / 900) / (1000 / 990))
    assert float(P.reversal_window.iloc[0]) == pytest.approx(abs(r - 1) / max(r, 1.0))
    # the reversal condition of D12: (C_ab - C_ba)(r C_ab - C_ba) < 0 holds only for C_ba
    # strictly between C_ab and r*C_ab, i.e. inside the stated window
    c_ab = 1000.0
    lo, hi = sorted((c_ab, r * c_ab))
    for c_ba in (lo - 1, lo + 1e-9, (lo + hi) / 2, hi - 1e-9, hi + 1):
        flips = (c_ab - c_ba) * (r * c_ab - c_ba) < 0
        assert flips == (lo < c_ba < hi)


def test_a_frame_dropped_for_a_short_run_is_a_hole_and_not_an_absence():
    """§9: `core_ok_but_run_too_short` is its own hole cause; such a frame has no scorer state
    even though its row is present and complete."""
    idx = pd.date_range('2022-06-01', periods=20, freq=dp.STEP, tz='UTC')
    d = pd.DataFrame(index=idx)
    d['present'] = True
    d['core_ok'] = True
    d.loc[idx[3], 'core_ok'] = False          # cuts a 3-frame head off, shorter than MIN_RUN
    d['period'] = 'eval'
    got = eval_runs(d)
    assert got == [(4, 20)]
    scored = np.zeros(len(d), bool)
    for a, b in got:
        scored[a:b] = True
    assert int((d.core_ok.values & ~scored).sum()) == 3          # the short head
    assert int((d.present.values & ~d.core_ok.values).sum()) == 1
    assert int((~d.present.values).sum()) == 0


def test_the_published_state_is_ternary_and_is_not_a_bit_mask():
    """The frozen core emits `state = where(unknown, 2, binary)`: 0 normal, 1 alarm, 2 unknown.

    This is the error the first version of `retention_firing` made -- it read `state` as the
    128-state bit mask and so reported three states and no co-firing on Rack 30. The test is kept
    so that the misreading cannot come back: the firing pattern must be rebuilt from the scorer
    ratios, never masked out of `state`."""
    src = (dp.REPO_ROOT / 'tests' / 'smd' / 'nsad_wrapper.py').read_text()
    assert 'state = np.where(unknown, 2, binary)' in src
    assert 'state' not in RF.VIEWS and 'published_state' in RF.VIEWS
    # the module builds the pattern from the ratios; the only place `state & 63` may still
    # appear is the preserved note that records the error
    body = (dp.REPO_ROOT / 'tests' / 'm100' / 'phase2' / 'retention_firing.py').read_text()
    assert 'state & 63' not in body.split('"""', 2)[2]
    assert 'A correction, kept rather than deleted' in body


@pytest.mark.skipif(not (dp.CACHE / 'nsad_scorers_P2-A.parquet').exists(),
                    reason='P2-A not scored yet')
def test_the_firing_pattern_is_the_six_scorer_ratios_in_the_frozen_bit_order():
    """§9: bit i is set iff scorer i's ratio to its own regime threshold reached 1, in Phase 1's
    bit order; the 128-state view adds bit 6 = unknown and nothing else."""
    from tests.m100.phase1.cofire import BITS
    S = pd.read_parquet(dp.CACHE / 'nsad_scorers_P2-A.parquet').sort_values(
        ['node', 'timestamp'], kind='mergesort').reset_index(drop=True)
    F = RF.load_scored('P2-A')
    assert [b[0] for b in BITS] == ['jump', 'gradual', 'drift', 'recon', 'kernel', 'struct']
    pat = F.firing_pattern.to_numpy()
    assert (pat <= 63).all()
    for i, (_, cls) in enumerate(BITS):
        assert ((pat >> i & 1).astype(bool) == (S[f'ratio_{cls}'].to_numpy() >= 1.0)).all()
    assert (F.firing_pattern_unknown.to_numpy()
            == pat + 64 * F.unknown.to_numpy()).all()
    # a frame with at least two bits up is exactly a co-firing frame
    assert (((pat[:, None] >> np.arange(6) & 1).sum(1) >= 2)
            == (F.n_scorers_over_1.to_numpy() >= 2)).all()

@pytest.mark.skipif(not dp.ANOM.exists(), reason='rack-30 raw files absent')
def test_the_split_is_reproduced_by_the_frozen_rule_from_labels_and_availability_alone():
    """§5.1: re-derive B_CAL/B_EVAL from the rack-30 files and assert the literals.

    This is the pre-registration check: if the rule, the node set or the data changed, the frozen
    constants would no longer be what the rule produces, and the split would silently stop being
    the declared one. Reads labels and availability only -- no model, no rack-0 value. Slow
    (it rebuilds the 20 features for 18 nodes)."""
    f = dp.freeze_split()
    assert f['B_CAL'] == dp.B_CAL
    assert f['B_EVAL'] == dp.B_EVAL
    assert f['n_frames'] == 1_151_318 and len(f['per_node']) == 18


@pytest.mark.skipif(not dp.ANOM.exists(), reason='rack-30 raw files absent')
def test_node_615_reference_deficit_is_a_data_fact_not_a_fit_outcome():
    """§5.2 of the results document rests on node 615's availability, so pin it.

    343 of P2-I's 406 co-firing frames are on node 615, and the explanation offered is that its own
    reference is a third the size of its peers because half its grid is absent *before* B_CAL. That
    is a property of the raw files, true before any model is fitted. If it ever stops being true,
    the reading in §5.2 stops being supported, and this test is what says so. Node 619 stands for
    the peers: one comparison is enough to pin the ratio without rebuilding all 18 nodes."""
    d615, d619 = dp.build_node(615), dp.build_node(619)
    p = dp.period_of(d615.index)
    nc615, nc619 = dp.normal_candidate(d615), dp.normal_candidate(d619)
    # half the grid is absent, and the labels with it
    assert int(d615.present.sum()) == 49_291 and len(d615) == 89_610
    assert d615.present.mean() < 0.60 < 0.85 < d619.present.mean()
    assert int(d615.label.isna().sum()) == 44_506
    # the deficit is NOT in the calibration window -- there node 615 is ordinary
    assert int((nc615 & (p == 'cal')).sum()) == 11_403
    assert abs(int((nc615 & (p == 'cal')).sum())
               - int((nc619 & (dp.period_of(d619.index) == 'cal')).sum())) < 200
    # it is in the reference period, and that is what shrinks the fit's input
    r615 = int((nc615 & (p == 'ref')).sum())
    r619 = int((nc619 & (dp.period_of(d619.index) == 'ref')).sum())
    assert (r615, r619) == (14_187, 35_454) and r615 * 2 < r619
    # D4: the candidate count and the count the fit consumes are different numbers, and the
    # difference is the block builder dropping any remainder shorter than MIN_BLOCK. Both are
    # pinned, because conflating them was the error D4 records.
    D = {615: d615.assign(nc=nc615, period=p),
         619: d619.assign(nc=nc619, period=dp.period_of(d619.index))}
    bl = C.blocks_per_node(D, [615, 619])
    used = {n: sum(b - a for a, b in bl[n]) for n in (615, 619)}
    assert (used[615], used[619]) == (14_062, 34_926)
    assert r615 - used[615] == 125 and r619 - used[619] == 528
    assert all(b - a >= dp.MIN_BLOCK for n in (615, 619) for a, b in bl[n])
