"""Stage 1 corrections: the claims that survived re-derivation, fixed as tests.

Each test here records one of the five corrections made to the Stage 1 audit
after review. They are separated by kind, following the taxonomy the audit
now uses: an *arithmetic identity* (what a quantity must equal regardless of
input), an *observational blind spot* (a limit of the instrument's scope), a
*numerical defect* (an implementation that departs from its own definition),
and an *identifiability* statement (what the data cannot determine).
"""

import numpy as np
import pytest
from scipy.stats import special_ortho_group

from lambda3_detector.core.jumps_jit import (
    calculate_sync_profile_jit,
    compute_jump_consistency_term,
)
from lambda3_detector.core.topology_jit import (
    compute_topological_charge_closed_jit as Q_closed,
    compute_winding_quality_jit as quality,
)


# --------------------------------------------------------------------------
# 1. The integrality residual is an arithmetic identity, not a quality channel
# --------------------------------------------------------------------------

def _adversarial_paths():
    rng = np.random.default_rng(0)
    return {
        'pure noise n=50':      rng.standard_normal(50),
        'pure noise n=3':       rng.standard_normal(3),
        'coarse circle n=5':    np.cos(2 * np.pi * np.arange(5) / 5),
        'near-origin 1e-12':    rng.standard_normal(40) * 1e-12,
        'span 1e-14..1e3':      rng.standard_normal(40) * np.logspace(-14, 3, 40),
        'aliased f=33 of 64':   np.cos(2 * np.pi * 33 * np.arange(64) / 64 + 0.3),
        'aliased f=63 of 64':   np.cos(2 * np.pi * 63 * np.arange(64) / 64 + 0.3),
    }


@pytest.mark.parametrize('label', sorted(_adversarial_paths()))
def test_closed_cycle_winding_is_an_integer_for_every_input(label):
    """Telescoping: the raw differences sum to 0, and wrapping adds 2*pi*Z.

    So Q is an integer whatever the phase resolution. The residual measures
    float64 cancellation and nothing else. This is why it cannot be a quality
    channel, which is the correction to the audit's earlier claim.
    """
    Q, residual = Q_closed(_adversarial_paths()[label])
    assert residual < 1e-14
    assert Q == pytest.approx(round(Q), abs=1e-14)


def test_the_residual_does_not_detect_aliasing():
    """Both frequencies alias; the residual is ~0 for each, so it sees neither."""
    n = 64
    folded = {f: Q_closed(np.cos(2 * np.pi * f * np.arange(n) / n + 0.3)) for f in (33, 40, 63)}
    assert folded[33][0] == pytest.approx(-31.0, abs=1e-12)   # true winding 33
    assert folded[40][0] == pytest.approx(-24.0, abs=1e-12)   # true winding 40
    assert folded[63][0] == pytest.approx(-1.0, abs=1e-12)    # true winding 63
    assert max(r for _, r in folded.values()) < 1e-14
    # |Q| can never exceed n/2, which is the reason: the sampled winding is bounded
    for f in range(1, n):
        Q, _ = Q_closed(np.cos(2 * np.pi * f * np.arange(n) / n + 0.3))
        assert abs(Q) <= n / 2 + 1e-9


# --------------------------------------------------------------------------
# 2. What the geometric quality channel does and does not certify
# --------------------------------------------------------------------------

def test_the_phase_step_channel_flags_only_the_fold_not_aliasing():
    """max|dphi|/pi -> 1 right at the fold, then falls again past it."""
    n = 64
    at = {f: quality(np.cos(2 * np.pi * f * np.arange(n) / n + 0.3))[2] for f in (1, 30, 31, 40, 63)}
    assert at[30] > 0.99 and at[31] > 0.99               # immediately below the fold
    assert at[40] == pytest.approx(0.8824, abs=5e-3)     # already folded, reads lower
    assert at[63] == pytest.approx(0.4980, abs=5e-3)     # folded to Q=-1, reads low
    assert at[1] == pytest.approx(at[63], abs=5e-3)      # indistinguishable from f=1
    # so a low value carries no information about aliasing
    assert at[63] < at[30]


def test_the_segment_distance_marks_a_winding_about_to_collapse():
    """As the orbit stops enclosing the origin the winding drops 1 -> 0.

    The segment distance is the quantity that goes small first, before the
    point distance and before Q changes.
    """
    circle = np.cos(2 * np.pi * np.arange(64) / 64)
    q_in, _ = Q_closed(circle + 0.98)
    q_out, _ = Q_closed(circle + 1.02)
    assert (round(q_in), round(q_out)) == (-1, 0)        # the winding does collapse
    pt_in, seg_in, _ = quality(circle + 0.98)
    assert seg_in < pt_in                                 # 0.0091 < 0.0109
    assert seg_in < 0.02
    # far from the origin the channel is large again, and Q = 0 is then correct
    _, seg_far, _ = quality(circle + 5.0)
    assert seg_far > 0.5 and round(Q_closed(circle + 5.0)[0]) == 0


def test_the_quality_channel_is_scale_free():
    rng = np.random.default_rng(3)
    p = rng.standard_normal(80)
    base = np.array(quality(p))
    for c in (1e-6, 0.5, 7.0, 1e6):
        assert np.allclose(np.array(quality(c * p)), base, rtol=1e-10, atol=1e-12)


# --------------------------------------------------------------------------
# 3. The anchor identity for a sparse Gram
# --------------------------------------------------------------------------

@pytest.mark.parametrize('n,r', [(200, 4), (600, 6), (120, 2)])
def test_anchor_identity_reconstructs_the_whole_gram_exactly(n, r):
    """G_ij = g_i^T K^-1 g_j when the Gram has exact rank r and K is regular.

    Consequence: a pair set of the n*r anchor inner products plus the r^2
    anchor Gram determines every entry of G, so the per-column rotation
    freedom a diagonal-only column has is removed, at O(n*r) pairs.
    """
    rng = np.random.default_rng(n)
    L = rng.standard_normal((r, n))
    G = L.T @ L
    A = rng.choice(n, size=r, replace=False)
    K = G[np.ix_(A, A)]
    g = G[A]                                   # g[:, i] = <anchors, column i>
    assert np.linalg.matrix_rank(K) == r
    G_hat = g.T @ np.linalg.solve(K, g)
    assert np.abs(G - G_hat).max() / np.abs(G).max() < 1e-10
    assert n * r + r * r < n * n               # cheaper than the full Gram


def test_anchor_reconstruction_degrades_with_departure_from_exact_rank():
    """The identity is exact only at exact rank; off it, the error is reported."""
    rng = np.random.default_rng(7)
    n, r = 400, 5
    L = rng.standard_normal((r, n))
    A = rng.choice(n, size=r, replace=False)
    errs = []
    for eps in (0.0, 1e-6, 1e-3, 1e-1):
        E = rng.standard_normal((n, n))
        G = L.T @ L + eps * (E + E.T) / 2
        K, g = G[np.ix_(A, A)], G[A]
        G_hat = g.T @ np.linalg.solve(K, g)
        errs.append(np.abs(G - G_hat).max() / np.abs(G).max())
    assert errs[0] < 1e-10
    assert errs == sorted(errs)                # monotone in the perturbation
    assert errs[-1] > 0.1                      # and not usable at eps = 0.1


# --------------------------------------------------------------------------
# 4. Objective: the jump penalty's knee, and what is actually unbounded
# --------------------------------------------------------------------------

def test_the_indicator_jump_penalty_is_the_only_discontinuous_form():
    w, th = 0.5, 1.0
    forms = {
        'indicator': lambda d: w * d * (d > th),
        'hinge': lambda d: w * max(0.0, d - th),
        'squared_hinge': lambda d: w * max(0.0, d - th) ** 2,
    }
    gaps = {k: f(th + 1e-9) - f(th - 1e-9) for k, f in forms.items()}
    assert gaps['indicator'] == pytest.approx(w * th, abs=1e-6)   # a step of 0.5
    assert gaps['hinge'] < 1e-8
    assert gaps['squared_hinge'] < 1e-12
    # one-sided slopes at the knee: hinge is C0, squared hinge is C1
    h = 1e-6
    assert (forms['hinge'](th + h) - forms['hinge'](th)) / h == pytest.approx(w, rel=1e-3)
    assert (forms['squared_hinge'](th + h) - forms['squared_hinge'](th)) / h < 1e-5


def test_the_adaptive_threshold_itself_depends_on_lambda():
    """So a hinge on an adaptive threshold still has a Lambda-dependent knee.

    Any smoothing of the penalty has to carry d(theta)/d(Lambda) as well, or
    the smoothed gradient is not the gradient of the smoothed objective.
    """
    rng = np.random.default_rng(11)
    d = np.abs(rng.standard_normal(60))
    th0 = d.mean() + 2.5 * d.std()
    d2 = d.copy()
    d2[0] += 1.0
    th1 = d2.mean() + 2.5 * d2.std()
    assert abs(th1 - th0) > 1e-3               # measured +0.062 from one delta


def test_jump_consistency_is_unbounded_below_but_the_objective_is_not():
    """The reward is linear in Lambda; the diagonal Gram fit is quartic.

    The audit's earlier wording left these two facts fused. They are separate:
    the term alone has no lower bound, the objective that contains it does.
    """
    rng = np.random.default_rng(5)
    r, n = 3, 40
    L0 = rng.standard_normal((r, n))
    mask = np.zeros(n, np.int64)
    mask[[7, 19, 31]] = 1
    weights = np.full(n, 2.0)
    G = L0.T @ L0
    jc, total = [], []
    for c in (1.0, 10.0, 100.0, 1000.0):
        L = np.ascontiguousarray(c * L0)
        jc.append(compute_jump_consistency_term(L, mask, weights))
        diag_fit = float(np.sum((np.diag(G) - np.sum(L * L, axis=0)) ** 2))
        total.append(diag_fit + jc[-1])
    assert jc == sorted(jc, reverse=True)                        # diverges downward
    assert jc[-1] / jc[0] == pytest.approx(1000.0, rel=1e-9)     # exactly degree one
    assert total == sorted(total) and total[-1] > 1e13           # the sum diverges upward
    assert total[-1] / total[-2] == pytest.approx(1e4, rel=1e-3)  # degree four dominates


def test_the_regularisers_and_not_the_data_select_the_gauge():
    """The identifiability statement, stated as a measurement.

    The data-fit term is invariant under Lambda -> U Lambda. Every penalty
    varies over the same orbit, so which minimiser the solver lands on inside
    the unidentified directions is a property of the penalty, not of the
    series. This is the finding the audit should lead with for Stage 3.
    """
    rng = np.random.default_rng(5)
    r, n = 3, 40
    L0 = rng.standard_normal((r, n))
    G = L0.T @ L0
    mask = np.zeros(n, np.int64)
    mask[[7, 19, 31]] = 1
    weights = np.full(n, 2.0)

    def terms(L):
        data_fit = float(((G - L.T @ L) ** 2).sum())
        tv = float(np.abs(np.diff(L, axis=0)).sum() + np.abs(np.diff(L, axis=1)).sum())
        l1 = float(np.abs(L).sum())
        jr = 0.0
        for p in range(L.shape[0]):
            d = np.abs(np.diff(L[p]))
            jr += 0.5 * d[d > d.mean() + 2.5 * d.std()].sum()
        jc = compute_jump_consistency_term(np.ascontiguousarray(L), mask, weights)
        ph = np.arctan2(L[:, 1:], L[:, :-1])
        q = (np.diff(ph, axis=1) + np.pi) % (2 * np.pi) - np.pi
        return dict(data_fit=data_fit, tv=tv, l1=l1, jump=jr, jc=jc, topo=float((q ** 2).sum()))

    rows = [terms(special_ortho_group.rvs(r, random_state=s) @ L0) for s in range(60)]
    spread = {k: max(x[k] for x in rows) - min(x[k] for x in rows) for k in rows[0]}
    scale = np.abs(G).max() ** 2
    assert spread['data_fit'] < 1e-18 * scale          # invariant to machine precision
    for k in ('tv', 'l1', 'jump', 'jc', 'topo'):
        assert spread[k] > 1.0, (k, spread[k])         # every penalty breaks the gauge


# --------------------------------------------------------------------------
# 5. Sync profile: five quantities, and the real source of the lag bias
# --------------------------------------------------------------------------

def test_the_sync_return_conflates_five_separate_quantities():
    """signed max, max absolute, sign, lag and overlap count are all different.

    On this profile the signed maximum and the largest absolute value sit at
    different lags, so a single (value, lag) pair cannot carry both.
    """
    rng = np.random.default_rng(1)
    a = -np.abs(rng.standard_normal(500)) - 0.2
    b = np.abs(rng.standard_normal(500)) + 0.2
    lags, vals, max_sync, optimal_lag = calculate_sync_profile_jit(a, b, 20)

    assert max_sync == 0.0 and optimal_lag == 0
    assert not np.any(vals == 0.0)                      # 0.0 occurs nowhere in the profile
    signed_lag = int(lags[int(np.argmax(vals))])
    abs_lag = int(lags[int(np.argmax(np.abs(vals)))])
    assert signed_lag != abs_lag                        # measured +17 vs +6
    assert vals.max() < 0.0 < np.abs(vals).max()
    assert np.sign(vals[int(np.argmax(np.abs(vals)))]) == -1
    assert len(a) - abs(abs_lag) == 494                 # the overlap count is a fifth quantity


def test_the_cross_moment_and_a_correlation_are_different_observables():
    rng = np.random.default_rng(2)
    x, y = rng.standard_normal(400), rng.standard_normal(400)
    base = calculate_sync_profile_jit(x, y, 10)[1]
    for c in (10.0, 0.1):
        scaled = calculate_sync_profile_jit(c * x, y, 10)[1]
        assert np.allclose(scaled, c * base, rtol=1e-10)       # degree-one in amplitude
    r0 = np.corrcoef(x[:390], y[10:])[0, 1]
    r1 = np.corrcoef((10.0 * x)[:390], y[10:])[0, 1]
    assert r0 == pytest.approx(r1, rel=1e-12)                  # the normalised one is invariant


def test_the_lag_argmax_bias_comes_from_overlap_heteroscedasticity():
    """The mechanism, replacing the tie-breaking hypothesis the audit refuted.

    sync_rate_at_lag averages n - |lag| products, so its sampling variance
    grows with |lag| and the argmax is drawn to the ends of the window.
    Dividing each lag by its own standard error removes almost all of it.
    """
    rng = np.random.default_rng(13)
    W, N, trials = 40, 200, 600
    se = 1.0 / np.sqrt(N - np.abs(np.arange(-W, W + 1)))
    raw = np.zeros(2 * W + 1)
    std = np.zeros(2 * W + 1)
    for _ in range(trials):
        u, v = rng.standard_normal(N), rng.standard_normal(N)
        s = calculate_sync_profile_jit(u, v, W)[1]
        raw[int(np.argmax(s))] += 1
        std[int(np.argmax(s / se))] += 1
    edge = np.r_[0:8, 2 * W - 7:2 * W + 1]
    mid = np.arange(W - 7, W + 8)

    assert se[-1] / se[W] == pytest.approx(np.sqrt(N / (N - W)), rel=1e-12)
    raw_ratio = (raw[edge].sum() / len(edge)) / (raw[mid].sum() / len(mid))
    std_ratio = (std[edge].sum() / len(edge)) / (std[mid].sum() / len(mid))
    assert raw_ratio > 1.4                       # measured 1.69 at 4000 trials
    assert std_ratio < raw_ratio                 # standardising per lag removes most of it
    assert std_ratio < 1.25
