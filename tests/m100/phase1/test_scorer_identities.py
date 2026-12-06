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


# --------------------------------------------------------------------------------------------
# Q4-A: the amplitude quadratics. Permanent tests, same status as the memory-bound identity
# above: checks of code against derivation, producing no empirical claim.
# --------------------------------------------------------------------------------------------

def _deform(X, T, L, amp, u):
    g = np.zeros(len(X))
    g[T:T + L] = 1.0
    return amp * np.outer(g, u)


def test_both_measurands_are_exactly_quadratic_in_the_deformation_amplitude(X):
    """D_S(t;a)^2 = A a^2 + 2B a + C and D_R(t;a)^2 = P a^2 + 2Q a + R, to machine precision.

    This is what makes the amplitude axis enumerable instead of searchable (Q4-A): the firing
    boundaries are the roots of two quadratics per frame and not the output of a sweep.
    """
    s = StreamingStructuralScorer(delay_window=W)
    r = StreamingReconstructionScorer(n_components=5, delay_window=W)
    s.calibrate(X[:800])
    r.calibrate(X[:800])
    rng = np.random.default_rng(20261206)
    u = rng.normal(size=X.shape[1])
    u /= np.linalg.norm(u)
    T, L = 1000, 7
    H = _deform(X, T, L, 1.0, u)
    V, mu = r._V, r._mean
    for t in (T + 3, T + L - 1, T + W - 1, T + W, T + W + 5):
        d, e = np.diff(X, axis=0), np.diff(H, axis=0)
        sl = slice(t - W, t)
        A = float(np.einsum('ij,ij->i', e, e)[sl].sum())
        B = float(np.einsum('ij,ij->i', d, e)[sl].sum())
        C = float(np.einsum('ij,ij->i', d, d)[sl].sum())
        z = X[t - W + 1:t + 1].reshape(-1) - mu
        eta = H[t - W + 1:t + 1].reshape(-1)
        w = z - (z @ V.T) @ V
        g = eta - (eta @ V.T) @ V
        P, Q, R = float(g @ g), float(w @ g), float(w @ w)
        for a in (-11.0, -1.0, 0.0, 0.5, 23.0):
            Y = X + a * H
            assert np.isclose(s._step_distance(Y, t) ** 2, A * a * a + 2 * B * a + C,
                              rtol=1e-12, atol=1e-9), (t, a, 'struct')
            assert np.isclose(r._residual(r._delay_vec(Y, t)) ** 2, P * a * a + 2 * Q * a + R,
                              rtol=1e-12, atol=1e-9), (t, a, 'recon')


def test_structural_leading_coefficient_is_direction_free_and_reconstruction_is_not(X):
    """A_t = ||u||^2 sum_s (g_s - g_{s-1})^2 for a unit direction, so it cannot depend on u.

    P_t = ||(I-P) eta_t||^2 can and does. This is why direction and amplitude are separate knobs:
    turning the direction moves the reconstruction boundary and leaves the structural one alone.
    """
    r = StreamingReconstructionScorer(n_components=5, delay_window=W)
    r.calibrate(X[:800])
    V = r._V.reshape(r._V.shape[0], W, X.shape[1])
    S = V.sum(axis=1)
    M = S.T @ S
    w, U = np.linalg.eigh(M)
    T, L, t = 1000, 20, 1015
    A, P = [], []
    for u in (U[:, -1], U[:, 0]):                       # most and least in-subspace energy
        H = _deform(X, T, L, 1.0, u)
        e = np.diff(H, axis=0)
        A.append(float(np.einsum('ij,ij->i', e, e)[t - W:t].sum()))
        eta = H[t - W + 1:t + 1].reshape(-1)
        g = eta - (eta @ r._V.T) @ r._V
        P.append(float(g @ g))
    assert np.isclose(A[0], A[1], rtol=0, atol=1e-12), A    # identical
    assert P[1] > 2.0 * P[0]                                # and the other one is not


def test_the_structural_lower_branch_is_empty_exactly_when_m_over_s_is_below_the_threshold(X):
    """`m - s*thr < 0`  <=>  `m/s < thr`  =>  no amplitude, shape or direction can fire below
    the calibration mean.

    §A3.1 observed that all 88 structural tails lay above the calibration mean. For a calibration
    with `m/s < thr` that is not an observation but a consequence: the lower firing branch
    `D_S <= m - s*thr` asks for a negative distance, and `D_S >= 0`.
    """
    s = StreamingStructuralScorer(delay_window=W)
    s.calibrate(X[:800])
    m, sd, thr = float(s._cal_mean), float(s._cal_std), float(s.threshold)
    assert (m - sd * thr < 0.0) == (m / sd < thr)
    if m - sd * thr >= 0.0:
        pytest.skip('this calibration can reach the lower branch; the implication is vacuous here')
    rng = np.random.default_rng(7)
    u = rng.normal(size=X.shape[1])
    u /= np.linalg.norm(u)
    for a in (-512.0, -37.0, -1.0, 0.25, 9.0, 512.0):
        Y = X + _deform(X, 1000, 11, a, u)
        for t in range(1000, 1000 + 2 * W):
            if s.score(Y, t) >= thr:
                assert s._step_distance(Y, t) > m, (a, t)   # firing implies above the mean


def test_amplitude_symmetrization_splits_the_quadratic_into_a_direction_free_and_a_direction_part(X):
    """[D_S(a)^2 + D_S(-a)^2]/2 = A a^2 + C   and   D_S(a)^2 - D_S(-a)^2 = 4 a B(u).

    The symmetrized part carries only A and C and cannot see the direction; the antisymmetrized
    part is exactly 4aB(u) and is *all* of the direction dependence and all of the dependence on
    the sign of the amplitude (§A4.4). Preserved as an identity so the response-characteristic
    study does not have to rediscover it.
    """
    s = StreamingStructuralScorer(delay_window=W)
    s.calibrate(X[:800])
    rng = np.random.default_rng(20261206)
    T, L = 1000, 9
    for _ in range(3):
        u = rng.normal(size=X.shape[1])
        u /= np.linalg.norm(u)
        H = _deform(X, T, L, 1.0, u)
        d, e = np.diff(X, axis=0), np.diff(H, axis=0)
        for t in (T + 2, T + W - 1, T + W, T + W + 4):
            sl = slice(t - W, t)
            A = float(np.einsum('ij,ij->i', e, e)[sl].sum())
            B = float(np.einsum('ij,ij->i', d, e)[sl].sum())
            C = float(np.einsum('ij,ij->i', d, d)[sl].sum())
            for a in (0.7, 4.0, 37.0):
                dp = s._step_distance(X + a * H, t) ** 2
                dm = s._step_distance(X - a * H, t) ** 2
                assert np.isclose(0.5 * (dp + dm), A * a * a + C, rtol=1e-12, atol=1e-8)
                assert np.isclose(dp - dm, 4 * a * B, rtol=1e-9, atol=1e-8)


def test_the_structural_firing_boundary_is_not_direction_free_even_though_its_leading_term_is(X):
    """A_t cannot depend on u, but the critical amplitudes do, through B_t(u) (§A4.4).

    This is the test that would have caught the claim §A4.3 first made and §A4.4 corrects.
    """
    s = StreamingStructuralScorer(delay_window=W)
    r = StreamingReconstructionScorer(n_components=5, delay_window=W)
    s.calibrate(X[:800])
    r.calibrate(X[:800])
    U = float(s._cal_mean) + float(s._cal_std) * float(s.threshold)
    V = r._V.reshape(r._V.shape[0], W, X.shape[1])
    Sm = V.sum(axis=1)
    w, Uv = np.linalg.eigh(Sm.T @ Sm)
    T, L, t = 1000, W, 1015
    got = []
    for u in (Uv[:, -1], Uv[:, 0]):
        H = _deform(X, T, L, 1.0, u)
        d, e = np.diff(X, axis=0), np.diff(H, axis=0)
        sl = slice(t - W, t)
        A = float(np.einsum('ij,ij->i', e, e)[sl].sum())
        B = float(np.einsum('ij,ij->i', d, e)[sl].sum())
        C = float(np.einsum('ij,ij->i', d, d)[sl].sum())
        disc = B * B - A * (C - U * U)
        assert disc > 0 and A > 0
        got.append((A, B, (-B + np.sqrt(disc)) / A))
    assert np.isclose(got[0][0], got[1][0], rtol=0, atol=1e-12)        # A is direction-free
    assert not np.isclose(got[0][1], got[1][1], rtol=0, atol=1e-6)     # B is not
    assert not np.isclose(got[0][2], got[1][2], rtol=0, atol=1e-6)     # nor is the boundary


def test_kappa_decides_which_structural_branches_exist(X):
    """kappa = m / (s * thr_S).  kappa < 1 <=> the lower branch is empty; kappa == 1 <=> D_S == 0.

    One dimensionless calibration number, to be recorded per calibration (§A4.4 item 2).
    """
    s = StreamingStructuralScorer(delay_window=W)
    s.calibrate(X[:800])
    m, sd, thr = float(s._cal_mean), float(s._cal_std), float(s.threshold)
    kappa = m / (sd * thr)
    L_ = m - sd * thr
    assert (kappa < 1.0) == (L_ < 0.0)
    assert (kappa > 1.0) == (L_ > 0.0)
    assert np.isclose(L_, sd * thr * (kappa - 1.0), rtol=1e-12, atol=1e-9)
    assert kappa > 0.0
