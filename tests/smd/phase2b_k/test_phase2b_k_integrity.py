"""Phase 2B-K integrity tests (plan §8).

Run::  python -m pytest tests/smd/phase2b_k -q
Pre-run tests run at freeze; post-run tests skip until the fits/evaluation exist.
"""

from __future__ import annotations

import ast
import json
import pickle

import numpy as np
import pytest

from tests.smd.paths import REPO_ROOT
from tests.smd.phase2b import groups as gr
from tests.smd.phase2b_k import fit_k
from tests.smd.phase2b_k.fit_k import K_GRID, make_gmm, reference

OUT = REPO_ROOT / 'results' / 'smd_phase2b_k'
B2 = REPO_ROOT / 'results' / 'smd_phase2b'


@pytest.mark.parametrize('g', gr.GROUPS)
def test_reference_identical_to_b2(g):
    clean, mu, sd, mi, pieces = reference(g)
    js = json.loads((B2 / 'per_group' / f'g{g}_B2.json').read_text())
    assert len(clean) == js['n_ref_frames']
    assert [list(p) for p in pieces] == [list(p) for p in js['pieces']]
    assert len(mi) == len(clean)
    assert np.all(sd > 0)


def test_gmm_settings_match_detector():
    from inspect import getsource
    from lambda3_detector.regime.regime_detector import RegimeAwareDetector   # read-only inspection
    src = getsource(RegimeAwareDetector._fit_gmm_adaptive)
    g = make_gmm(7)
    flat = src.replace(' ', '').replace('"', "'")
    assert "covariance_type='full'" in flat and g.covariance_type == 'full'
    assert 'reg_covar=1e-6' in flat and g.reg_covar == 1e-6
    assert 'max_iter=200' in flat and g.max_iter == 200
    assert g.random_state == 0 and g.n_init == 1


def test_fit_and_eval_code_label_free_fit():
    tree = ast.parse((REPO_ROOT / 'tests/smd/phase2b_k/fit_k.py').read_text())
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | \
            {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {'load_labels', 'label_events', 'load_test'}
    assert tuple(fit_k.K_GRID) == tuple(range(1, 61))


@pytest.mark.parametrize('g', gr.GROUPS)
def test_k5_refit_reproduces_b2_gmm(g):
    """Re-fitting K=5 on the identical reference reproduces B2's GMM likelihoods."""
    clean, *_ = reference(g)
    gmm = make_gmm(5).fit(clean)
    ref = np.load(B2 / 'per_group' / f'g{g}_B2_ref.npz')
    assert np.max(np.abs(gmm.score_samples(clean) - ref['ref_log_likelihood'])) < 1e-6
    js = json.loads((B2 / 'per_group' / f'g{g}_B2.json').read_text())
    assert abs(float(gmm.bic(clean)) - float(js['bic_per_K']['5'])) < 1e-6 * abs(float(gmm.bic(clean)))


# ---------------------------------------------------------------- post-run
post = pytest.mark.skipif(not (OUT / 'logs' / 'fit_k.jsonl').exists(), reason='fits not run yet')


@post
def test_exactly_one_fit_per_group_K():
    rows = [json.loads(x) for x in (OUT / 'logs' / 'fit_k.jsonl').read_text().splitlines()]
    ok = [(r['group'], r['K']) for r in rows if r['status'] == 'ok']
    assert sorted(ok) == sorted((g, K) for g in gr.GROUPS for K in K_GRID)
    assert len(ok) == len(set(ok))
    for g, K in ok:
        assert (OUT / 'gmm' / f'g{g}_K{K}.pkl').exists()


@post
def test_saved_fit_matches_logged_bic():
    rows = {(r['group'], r['K']): r for r in map(json.loads, (OUT / 'logs' / 'fit_k.jsonl').read_text().splitlines())
            if r['status'] == 'ok'}
    for g in gr.GROUPS:
        clean, *_ = reference(g)
        for K in (1, 5, 30, 60):
            gm = pickle.loads((OUT / 'gmm' / f'g{g}_K{K}.pkl').read_bytes())
            assert gm.n_components == K
            assert abs(gm.bic(clean) - rows[(g, K)]['bic']) < 1e-6 * abs(rows[(g, K)]['bic'])


@pytest.mark.skipif(not (OUT / 'integrity_k5_vs_b2.csv').exists(), reason='evaluation not run yet')
def test_kmax5_reproduces_b2_channel_b():
    import pandas as pd
    ig = pd.read_csv(OUT / 'integrity_k5_vs_b2.csv')
    assert len(ig) == 28
    assert ig.unknown_mask_identical.all()
    assert (ig.max_abs_ll_diff < 1e-6).all()
    sel = pd.read_csv(OUT / 'selected_K.csv')
    assert (sel[sel.K_max == 5].selected_K == 5).all()
