"""Phase 2A integrity tests (plan §9).

Run::  python -m pytest tests/smd/phase2a/test_phase2a_integrity.py -q
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.smd import smd_datasets as sd
from tests.smd.nsad_wrapper import FrozenNSAD
from tests.smd.phase2a import blocks as bk
from tests.smd.phase2a.block_nsad import BlockNSAD, block_calibrate, block_scores
from lambda3_detector.streaming import StreamingJumpScorer, StreamingStructuralScorer

pytestmark = pytest.mark.skipif(not (sd.SMD_ROOT / 'train').exists(),
                                reason='SMD data not present')
CONDS = ('A0', 'A1', 'A2', 'L10', 'L25', 'L50', 'L75', 'L100')


@pytest.fixture(scope='module')
def splits():
    return bk.all_splits()


def _frames(pieces, src):
    out = set()
    for s, a, b in pieces:
        if s == src:
            out.update(range(a, b))
    return out


def test_no_train_eval_overlap_and_no_anomaly(splits):
    for m, sp in splits.items():
        y = sd.load_labels(m).astype(bool)
        ev = np.flatnonzero(bk.eval_mask(sp))
        an = np.flatnonzero(y)
        for c in CONDS:
            ref = np.array(sorted(_frames(bk.select(sp, c), 'test')), dtype=int)
            assert len(np.intersect1d(ref, ev)) == 0, (m, c)
            assert len(np.intersect1d(ref, an)) == 0, (m, c)
            tr = _frames(bk.select(sp, c), 'train')
            assert all(0 <= t < sp['n_train'] for t in tr)


def test_margin_and_guard_kept(splits):
    for m, sp in splits.items():
        y = sd.load_labels(m).astype(bool)
        an = np.flatnonzero(y)
        evaluated = np.flatnonzero(bk.eval_mask(sp))
        ref = np.array(sorted(_frames(bk.select(sp, 'A1'), 'test')), dtype=int)
        if len(ref) and len(an):
            d = np.min(np.abs(ref[:, None] - an[None, :]), axis=1)
            assert d.min() > bk.MARGIN + bk.GUARD - 1, m
        if len(ref) and len(evaluated):
            j = np.searchsorted(evaluated, ref)
            l = evaluated[np.clip(j - 1, 0, len(evaluated) - 1)]
            r = evaluated[np.clip(j, 0, len(evaluated) - 1)]
            assert np.minimum(np.abs(ref - l), np.abs(r - ref)).min() > bk.GUARD, m


def test_eval_set_identical_across_conditions(splits):
    for m, sp in splits.items():
        base = bk.eval_mask(sp)
        for c in CONDS:
            bk.select(sp, c)
            assert np.array_equal(bk.eval_mask(sp), base)
        y = sd.load_labels(m).astype(bool)
        assert bk.eval_mask(sp)[y].all()          # every anomaly frame evaluated


def test_sizes_and_nesting(splits):
    for m, sp in splits.items():
        a1 = _frames(bk.select(sp, 'A1'), 'test') | {-1 - t for t in _frames(bk.select(sp, 'A1'), 'train')}
        a2p = bk.select(sp, 'A2')
        assert sum(b - a for _, a, b in a2p) == sp['n_train']
        prev = set()
        for c in ('L10', 'L25', 'L50', 'L75', 'L100'):
            p = bk.select(sp, c)
            cur = _frames(p, 'test') | {-1 - t for t in _frames(p, 'train')}
            assert prev <= cur <= a1
            prev = cur
        assert prev == a1                           # L100 ≡ A1
        a2 = _frames(a2p, 'test') | {-1 - t for t in _frames(a2p, 'train')}
        assert a2 <= a1


def test_pieces_are_contiguous_measured_blocks(splits):
    for m, sp in splits.items():
        for c in CONDS:
            p = bk.select(sp, c)
            for i in range(1, len(p)):
                if p[i][0] == p[i - 1][0]:
                    assert p[i][1] > p[i - 1][2]     # merged => gap between pieces


def test_block_boundary_creates_no_artificial_transition():
    rng = np.random.default_rng(0)
    B1 = rng.normal(size=(1500, 4))
    B2 = rng.normal(size=(1500, 4))
    a, b = StreamingJumpScorer(), StreamingJumpScorer()
    block_calibrate(a, [B1, B2])
    block_calibrate(b, [B1, B2 + 100.0])            # huge level step between blocks
    for w in a._thresholds:                        # equal up to float rounding of +100
        assert a._thresholds[w] == pytest.approx(b._thresholds[w], rel=1e-9)
    sa, sb = StreamingStructuralScorer(), StreamingStructuralScorer()
    block_calibrate(sa, [B1, B2])
    block_calibrate(sb, [B1, B2 + 100.0])
    assert sa.threshold == pytest.approx(sb.threshold, rel=1e-9)
    s1 = block_scores(a, [B1, B2 + 100.0])
    sep = np.concatenate([block_scores(a, [B1]), block_scores(a, [B2 + 100.0])])
    assert np.array_equal(s1, sep)
    # naive concatenation WOULD see an artificial jump at the boundary
    cat = np.vstack([B1, B2 + 100.0]).mean(axis=1)
    assert a.score(cat, 1500) > 50 * a.score(sep_series(B2 + 100.0), 0) + 50


def sep_series(B):
    return B.mean(axis=1)


@pytest.fixture(scope='module')
def small():
    m = 'machine-1-1'
    return sd.load_train(m)[:3000], sd.load_test(m)[:1500]


def test_single_block_equals_phase1(small):
    tr, te = small
    a = FrozenNSAD().fit(tr)
    b = BlockNSAD().fit_blocks([tr], tr)
    assert a.fitted_summary() == b.fitted_summary()
    pa, pb = a.predict(te), b.predict(te)
    for k in ('score', 'binary', 'log_likelihood', 'state', 'severity_margin', 'regimes'):
        assert np.array_equal(pa[k], pb[k]), k


def test_eval_frames_do_not_influence_fit_and_predict_is_read_only(small):
    tr, te = small
    ref = [tr[:2000], te[500:1000]]                 # pretend reference = two blocks
    m1 = BlockNSAD().fit_blocks(ref, tr)
    te2 = te.copy()
    te2[:500] = 0.5                                 # change only non-reference frames
    te2[1000:] = 0.9
    m2 = BlockNSAD().fit_blocks([tr[:2000], te2[500:1000]], tr)
    assert m1.fitted_summary() == m2.fitted_summary()
    s = m1.fitted_summary()
    m1.predict(te)
    m1.predict(te2)
    assert m1.fitted_summary() == s
