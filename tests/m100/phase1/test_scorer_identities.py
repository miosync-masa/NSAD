"""Implementation checks for the two delay-embedded scorers (response-matrix study, item 1).

These are not empirical hypotheses. Each one is an identity that follows from the scorer's own
definition, checked against the shipped implementation on real M100 rack-0 data, so that the
pulse-test predictions of the response-matrix plan rest on the code that will actually run and
not on a paraphrase of it. Nothing here fits, calibrates or changes anything in the frozen core.

With the delay embedding z_t = (x_{t-W+1}, ..., x_t):

* `StreamingReconstructionScorer` measures  D_R(t) = ||(I - P_r)(z_t - mu)||, P_r = V_r^T V_r.
* `StreamingStructuralScorer` measures      D_S(t) = ||z_t - z_{t-1}||,
  whose square expands **exactly** to the window sum of squared one-step displacements in the
  original observation space, and whose square therefore updates by one displacement in and one
  displacement out.

Run::  python -m pytest tests/m100/phase1/test_scorer_identities.py -q
"""

from __future__ import annotations

import numpy as np
import pytest

from lambda3_detector.streaming.reconstruction_streaming import StreamingReconstructionScorer
from lambda3_detector.streaming.structural_streaming import StreamingStructuralScorer
from tests.m100.phase1 import conditions as C
from tests.m100.phase1 import data_p1 as dp

pytestmark = pytest.mark.skipif(not (dp.CACHE / 'node2.parquet').exists(),
                                reason='M100 Phase 1 feature cache not built')
W = 20


@pytest.fixture(scope='module')
def X():
    """A real normalized feature buffer, exactly as the scorers are fed one in `nsad_full`."""
    D = dp.load_all([2])
    res, cal, rel = C.fit_adapters(D, [2])
    M = C.matrix('M1-B', C.ref_normal(D, [2])[2].iloc[:1500], 2, cal, rel)
    return (M - M.mean(axis=0)) / (M.std(axis=0) + 1e-12)


def test_structural_step_distance_is_the_window_sum_of_squared_displacements(X):
    """D_S(t)^2 = sum_{s=t-W+1}^{t} ||x_s - x_{s-1}||^2, to machine precision."""
    s = StreamingStructuralScorer(delay_window=W)
    step = np.einsum('ij,ij->i', np.diff(X, axis=0), np.diff(X, axis=0))   # ||x_s - x_{s-1}||^2
    for t in range(W, len(X)):
        got = s._step_distance(X, t)
        want = np.sqrt(step[t - W:t].sum())        # s = t-W+1 .. t  ->  diff rows t-W .. t-1
        assert np.isclose(got, want, rtol=0, atol=1e-9), (t, got, want)


def test_structural_squared_distance_updates_by_one_displacement_in_and_one_out(X):
    """D_S(t)^2 - D_S(t-1)^2 = ||x_t - x_{t-1}||^2 - ||x_{t-W} - x_{t-W-1}||^2."""
    s = StreamingStructuralScorer(delay_window=W)
    step = np.einsum('ij,ij->i', np.diff(X, axis=0), np.diff(X, axis=0))
    for t in range(W + 1, len(X)):
        lhs = s._step_distance(X, t) ** 2 - s._step_distance(X, t - 1) ** 2
        rhs = step[t - 1] - step[t - W - 1]
        assert np.isclose(lhs, rhs, rtol=0, atol=1e-8), (t, lhs, rhs)


def test_structural_score_is_two_sided_in_its_own_measurand(X):
    """The published score is |(D_S - mean)/sd|, not D_S.

    So an abnormally SMALL step distance scores as highly as an abnormally large one. A frozen
    trajectory is not a silent frame for this scorer. Any prediction that reads the geometric
    table row "outside the normal subspace, at rest -> structural measurand small" as "structural
    stays silent" is wrong, and this test is what makes that explicit.
    """
    s = StreamingStructuralScorer(delay_window=W)
    s.calibrate(X[:800])
    Y = X.copy()
    Y[900:960] = Y[900]                       # hold the state perfectly still
    quiet = max(s.score(Y, t) for t in range(920, 960))
    assert s._step_distance(Y, 940) < s._cal_mean      # the measurand really is small
    assert quiet > 1.0                                 # and the score is nevertheless large


def test_reconstruction_residual_equals_the_projector_form(X):
    """||z - mu - V^T V (z - mu)|| == ||(I - P_r)(z - mu)|| with P_r = V^T V, P_r symmetric
    idempotent. The sign of any singular vector cannot change it."""
    r = StreamingReconstructionScorer(n_components=5, delay_window=W)
    r.calibrate(X[:800])
    V = r._V
    P = V.T @ V
    assert np.allclose(P, P.T, atol=1e-10)
    assert np.allclose(P @ P, P, atol=1e-8)
    I = np.eye(P.shape[0])
    for t in (820, 900, 1100, 1400):
        z = r._delay_vec(X, t)
        assert np.isclose(r._residual(z), np.linalg.norm((I - P) @ (z - r._mean)),
                          rtol=0, atol=1e-8)
    # flipping the sign of every stored basis vector leaves the residual unchanged
    r2 = StreamingReconstructionScorer(n_components=5, delay_window=W)
    r2.calibrate(X[:800])
    r2._V = -r2._V
    for t in (820, 900, 1100, 1400):
        assert np.isclose(r.score(X, t), r2.score(X, t), rtol=0, atol=1e-10)


@pytest.mark.parametrize('scorer,last_affected', [('recon', W - 1), ('struct', W)])
def test_memory_length_is_exactly_the_predicted_last_affected_frame(X, scorer, last_affected):
    """Pulse-test pre-registration, fixed before any pulse is run.

    A deformation present for the last time at frame T can still change the score at T + L and
    cannot change it at T + L + 1, with L = W-1 for reconstruction and L = W for structural,
    because D_S reads z_t AND z_{t-1} while D_R reads z_t alone. Both scorers carry no recursive
    state, so this is a statement about the window and nothing else.
    """
    s = (StreamingReconstructionScorer(n_components=5, delay_window=W) if scorer == 'recon'
         else StreamingStructuralScorer(delay_window=W))
    s.calibrate(X[:800])
    T = 1000
    Y = X.copy()
    Y[T] += 3.0                            # a one-frame deformation, released completely at T+1
    assert np.array_equal(Y[T + 1:], X[T + 1:])
    changed = [t for t in range(T, T + W + 4)
               if abs(s.score(Y, t) - s.score(X, t)) > 1e-9]
    assert max(changed) == T + last_affected, (scorer, max(changed), T + last_affected)
