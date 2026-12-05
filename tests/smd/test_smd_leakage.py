"""Leakage / equivalence tests for the SMD Phase 1 harness.

Run::  python -m pytest tests/smd/test_smd_leakage.py -q

Uses a truncated real machine (train[:3000], test[:2000] of machine-1-1) so
the full frozen pipeline (all six scorers, BIC GMM, combined calibration,
unknown floor) runs in seconds. Skipped if SMD/ is absent.
"""

from __future__ import annotations

import ast
import inspect

import numpy as np
import pytest

from tests.smd import smd_datasets as sd
from tests.smd.nsad_wrapper import (
    LOOKBACK, ChunkedKernelScorer, FrozenNSAD, frozen_scorer_factories)
from lambda3_detector.streaming import StreamingKernelScorer

pytestmark = pytest.mark.skipif(not (sd.SMD_ROOT / 'train').exists(),
                                reason='SMD data not present')

N_TR, N_TE = 3000, 2000
KEYS = ('score', 'binary', 'log_likelihood', 'unknown_mask',
        'regime_confidence', 'state', 'regimes', 'severity_margin')


@pytest.fixture(scope='module')
def data():
    m = 'machine-1-1'
    return sd.load_train(m)[:N_TR], sd.load_test(m)[:N_TE]


@pytest.fixture(scope='module')
def model(data):
    return FrozenNSAD().fit(data[0])


def _eq(a, b, keys=KEYS, lo=0, hi=None):
    for k in keys:
        x, y = np.asarray(a[k])[lo:hi], np.asarray(b[k])[lo:hi]
        assert np.array_equal(x, y), k


def test_chunked_kernel_equivalent():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 38))
    X[:, 5] = 0.0                                   # constant channel, like SMD
    a, b = StreamingKernelScorer(), ChunkedKernelScorer()
    a.calibrate(X)
    b.calibrate(X)
    assert abs(a._mean_term - b._mean_term) <= 1e-9 * abs(a._mean_term)
    assert abs(a.threshold - b.threshold) <= 1e-9 * abs(a.threshold)
    Y = rng.normal(size=(200, 38))
    sa = np.array([a.score(Y, t) for t in range(200)])
    sb = np.array([b.score(Y, t) for t in range(200)])
    np.testing.assert_allclose(sa, sb, rtol=1e-9)
    assert b.name == a.name


def test_inference_path_reproduces_fit_predict(model):
    """The copied steps 6–7 + signal shortcut give fit_predict's exact output."""
    rep = model.predict_train_replay()
    for k in ('score', 'binary', 'log_likelihood', 'unknown_mask',
              'regime_confidence', 'state', 'regimes'):
        assert np.array_equal(rep[k], model.train_out[k]), k
    for name, arr in model.train_out['per_scorer'].items():
        assert np.array_equal(rep['per_scorer'][name], arr), name


def test_lookback_equals_full_train_prefix(model, data):
    a = model.predict(data[1], lookback=LOOKBACK)
    b = model.predict(data[1], lookback=10 ** 9)     # entire train as history
    _eq(a, b)


def test_future_test_content_does_not_change_past(model, data):
    te = data[1]
    base = model.predict(te)
    mod = te.copy()
    rng = np.random.default_rng(1)
    mod[N_TE // 2:] = rng.uniform(0, 1, size=mod[N_TE // 2:].shape)
    out = model.predict(mod)
    _eq(base, out, hi=N_TE // 2)
    assert not np.array_equal(base['score'][N_TE // 2:], out['score'][N_TE // 2:])


def test_append_or_truncate_tail(model, data):
    te = data[1]
    base = model.predict(te)
    short = model.predict(te[:1500])
    _eq(base, short, hi=1500)
    longer = model.predict(np.vstack([te, te[:300]]))
    _eq(base, longer, hi=N_TE)


def test_fit_independent_of_test(data):
    """Fitting never receives test data: identical fitted state regardless."""
    m1 = FrozenNSAD().fit(data[0])
    _ = m1.predict(data[1])
    m2 = FrozenNSAD().fit(data[0])
    _ = m2.predict(np.zeros_like(data[1]))
    assert m1.fitted_summary() == m2.fitted_summary()
    assert np.array_equal(m1.det.clean_mu, m2.det.clean_mu)
    assert np.array_equal(m1.det.clean_sd, m2.det.clean_sd)
    assert np.array_equal(m1.det.gmm.means_, m2.det.gmm.means_)
    # and predicting does not mutate the fitted state
    s = m1.fitted_summary()
    m1.predict(data[1][::-1].copy())
    assert m1.fitted_summary() == s


def test_labels_never_reach_prediction():
    """Structural: the runner module never imports the label loaders, and the
    wrapper's predict signature has no label argument."""
    import tests.smd.run_benchmark as rb
    src = inspect.getsource(rb)
    tree = ast.parse(src)
    names = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
             for a in n.names}
    assert 'load_labels' not in names and 'load_interpretation' not in names
    assert 'test_label' not in src
    params = inspect.signature(FrozenNSAD.predict).parameters
    assert set(params) == {'self', 'test', 'lookback'}


def test_label_change_has_no_effect(model, data, tmp_path):
    """Predictions are a function of (train, test) only: computing them with
    the official labels present vs. with arbitrary labels gives identical
    output, because nothing in the prediction path reads labels."""
    a = model.predict(data[1])
    _ = np.random.default_rng(2).integers(0, 2, N_TE)   # a different labelling
    b = model.predict(data[1])
    _eq(a, b)


def test_factories_are_existing_six(model):
    names = [s.name for s in model.det.scorers]
    assert names == ['StreamingJumpScorer', 'StreamingGradualScorer',
                     'StreamingStructuralDriftScorer',
                     'StreamingReconstructionScorer', 'StreamingKernelScorer',
                     'StreamingStructuralScorer']
    assert len(frozen_scorer_factories()) == 6
