"""Phase 2B integrity tests (plan §9).

Run::  python -m pytest tests/smd/phase2b -q
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.smd.paths import REPO_ROOT
from tests.smd.phase2a import blocks as bk
from tests.smd.phase2a.block_nsad import BlockNSAD
from tests.smd.phase2b import groups as gr
from tests.smd.phase2b.group_nsad import (GroupNSAD, _delay_rows, dumps, model_artifact,
                                          predict_machine, sha256, fingerprint)
from tests.smd.smd_datasets import load_labels, load_test, load_train, machine_ids

P2A = REPO_ROOT / 'results' / 'smd_phase2a'
OUT = REPO_ROOT / 'results' / 'smd_phase2b'


@pytest.fixture(scope='module')
def splits():
    return bk.all_splits()


def test_evaluation_set_identical_to_phase2a(splits):
    a = pd.read_csv(P2A / 'split_audit.csv').set_index('machine')
    tot_n, tot_a = 0, 0
    for m, sp in splits.items():
        r = sp['role']
        assert int((r == 'eval_normal').sum()) == a.loc[m, 'test_eval_normal']
        assert int((r == 'anomaly').sum()) == a.loc[m, 'test_anomaly']
        assert int((r == 'guard').sum()) == a.loc[m, 'test_guard']
        tot_n += int((r == 'eval_normal').sum())
        tot_a += int((r == 'anomaly').sum())
    assert (tot_n, tot_a) == (149696, 29444)
    assert sum(len(sp['events']) for sp in splits.values()) == 327


@pytest.mark.parametrize('cond', gr.CONDITIONS)
def test_reference_pieces_clean(splits, cond):
    for g in gr.GROUPS:
        for m, s, a, b in gr.group_pieces(g, cond, splits):
            assert gr.group_of(m) == g                        # no cross-group data
            assert 0 <= a < b
            if s == 'train':
                assert b <= splits[m]['n_train']
            else:
                role = splits[m]['role'][a:b]
                assert (role == 'test_ref').all()             # never eval / anomaly / guard
                assert load_labels(m)[a:b].sum() == 0         # no anomaly frame


def test_b1_is_union_of_a1(splits):
    for g in gr.GROUPS:
        p = gr.group_pieces(g, 'B1', splits)
        for m in gr.group_machines(g):
            own = [(s, a, b) for mm, s, a, b in p if mm == m]
            assert own == bk.select(splits[m], 'A1')


def test_b2_budget_and_balance(splits):
    for g in gr.GROUPS:
        p = gr.group_pieces(g, 'B2', splits)
        per = {m: sum(b - a for mm, _, a, b in p if mm == m) for m in gr.group_machines(g)}
        assert sum(per.values()) == gr.b2_budget(g, splits)
        assert max(per.values()) - min(per.values()) <= 1
        assert gr.b2_budget(g, splits) == int(np.median(
            [splits[m]['n_train'] for m in gr.group_machines(g)]))


def test_no_artificial_transitions(splits):
    """One block per piece; delay windows never cross a block."""
    p = gr.group_pieces(3, 'B2', splits)
    blocks = gr.load_blocks(p)
    assert len(blocks) == len(p)
    assert [len(b) for b in blocks] == [b - a for _, _, a, b in p]
    W = 20
    rows = sum(len(_delay_rows(B, W)) for B in blocks)
    assert rows == sum(max(0, len(B) - W + 1) for B in blocks)
    # pieces of different machines are never merged
    for i in range(1, len(p)):
        if p[i][0] != p[i - 1][0]:
            assert True
        else:
            assert not (p[i][1] == p[i - 1][1] and p[i][2] == p[i - 1][3])


@pytest.fixture(scope='module')
def small_models():
    a, b = load_train('machine-1-1'), load_train('machine-1-2')
    blocks = [a[0:1500], a[5000:6200], b[100:1600], b[9000:10300]]
    m0 = BlockNSAD().fit_blocks(blocks, lookback_train=np.zeros((0, 38)))
    m1 = GroupNSAD().fit_group(blocks)
    return m0, m1


def test_b1_reformulation_equivalent(small_models):
    m0, m1 = small_models
    s0, s1 = m0.fitted_summary(), m1.fitted_summary()
    assert s0['K_eff'] == s1['K_eff'] and s0['ll_floor'] == s1['ll_floor']
    for k, d in s0['thresholds_per_regime'].items():
        for n, v in d.items():
            assert s1['thresholds_per_regime'][k][n] == pytest.approx(v, rel=1e-9)
    for k, v in s0['combined_tau'].items():
        assert s1['combined_tau'][k] == pytest.approx(v, rel=1e-9)
    te = load_test('machine-1-1')[:1200]
    o0 = predict_machine(m0, load_train('machine-1-1'), te)
    o1 = predict_machine(m1, load_train('machine-1-1'), te)
    np.testing.assert_allclose(o1['score'], o0['score'], rtol=1e-9)
    assert (o0['state'] == o1['state']).all()


def test_shared_inference_independent_and_read_only(small_models):
    _, m1 = small_models
    art = model_artifact(m1)
    h0 = fingerprint(art)
    model = pickle.loads(dumps(art))
    assert fingerprint(model) == h0
    tr1, te1 = load_train('machine-1-1'), load_test('machine-1-1')[:800]
    tr2, te2 = load_train('machine-1-2'), load_test('machine-1-2')[:800]
    a = predict_machine(model, tr1, te1)
    predict_machine(model, tr2, te2)               # another stream in between
    c = predict_machine(model, tr1, te1)
    for k in ('score', 'log_likelihood', 'state'):
        np.testing.assert_array_equal(a[k], c[k])
    assert fingerprint(model) == h0                # no parameter update


def test_no_label_access_in_fit_or_inference():
    for f in ('group_nsad.py', 'run_phase2b.py', 'groups.py'):
        src = (Path(__file__).parent / f).read_text()
        assert 'load_labels' not in src and 'label_events' not in src


def test_group_models_identical_across_machines():
    """Post-run check: every machine of a group used the same artifact,
    unchanged by inference (skips before the run)."""
    per = OUT / 'per_machine'
    if not per.exists() or not any(per.glob('*_nsad.json')):
        pytest.skip('no Phase 2B predictions yet')
    for cond in gr.CONDITIONS:
        for g in gr.GROUPS:
            mf = OUT / 'per_group' / f'g{g}_{cond}.json'
            if not mf.exists():
                continue
            h = json.loads(mf.read_text())['model_sha256']
            for m in gr.group_machines(g):
                f = per / f'{m}_{cond}_nsad.json'
                if f.exists():
                    js = json.loads(f.read_text())
                    assert js['model_sha256'] == h and js['model_unchanged']
