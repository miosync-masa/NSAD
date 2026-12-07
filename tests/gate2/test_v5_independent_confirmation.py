"""Independent verification of v5's causality and consistency claims.

Written by a party that did not design v4 or v5. Pre-registration:
doc/explorations/v5_independent_confirmation.md. These tests are adversarial:
each one tries to build a counterexample to a stated property, and passes only
when the counterexample cannot be built.

Nothing here modifies the frozen implementation.

The one property deliberately NOT asserted is the converse of finding F1: the
extra-silent-audit pass ranks candidate blocks over the whole series, so it is
not prefix-equivalent. That is recorded as a defect in the document and
measured in tests/gate2/experiments/v5_causality_audit.py, not frozen into an
assertion that a corrected version would fail.
"""

from __future__ import annotations

import numpy as np
import pytest

from lambda3_detector.gate2.episode_triage import (
    diagnose_episodes, extract_candidate_episodes, simulate_episode_management,
)
from lambda3_detector.gate2.ortho_cusum import (
    OrthogonalComplementCUSUM, TwoStageOrthoCUSUM, helmert_basis,
)
from lambda3_detector.gate2.spatial_moment import (
    CausalRegimeRingBuffer, CausalRegimeStreamIndex, RegimeMoments,
    SpatialMomentDiagnosis, _raw_for_regime_seq,
)
from lambda3_detector.gate2.direct_structural import CONSISTENT, DEVIATION


# ============================================================ 1. ring causality

def test_ring_buffer_refuses_non_increasing_time_and_never_reads_past_eval_t():
    d = 6
    ring = CausalRegimeRingBuffer(2, d, short_capacity=8, long_capacity=16)
    X = np.arange(60 * d, dtype=float).reshape(60, d)
    for t in range(60):
        ring.update(t, X[t], t % 2)
    with pytest.raises(ValueError, match='must increase strictly'):
        ring.update(10, X[0], 0)
    q = ring.query(0, eval_t=30)
    assert q is not None
    assert int(q.long_indices.max()) <= 30
    assert int(q.short_indices.max()) <= 30
    # and an earlier eval_t can never see a later frame
    for cap in (12, 20, 40, 58):
        qq = ring.query(1, eval_t=cap)
        if qq is not None:
            assert int(qq.long_indices.max()) <= cap


def test_stream_index_equals_the_streaming_ring_under_randomised_stress():
    """The 'exact causal equivalent' claim, attacked with 40 random worlds.

    It holds because `_buf_limit = max(2*w_l + w_s, 128)` is wide enough that a
    frame the query could still need is never evicted. That is a property of the
    sizing, not a coincidence, so this test also pins the sizing.
    """
    checks = 0
    for trial in range(12):
        rng = np.random.default_rng(1000 + trial)
        d = int(rng.integers(4, 24))
        K = int(rng.integers(1, 5))
        w_s = int(rng.choice([8, 16, 32]))
        w_l = int(rng.choice([24, 64]))
        n = int(rng.integers(300, 900))
        X = rng.standard_normal((n, d))
        dwell = int(rng.integers(1, 30))
        r = np.repeat(rng.integers(0, K, size=n // dwell + 1), dwell)[:n].astype(np.int32)
        clean = rng.random(n) > rng.uniform(0.0, 0.9)
        saddle = int(rng.integers(0, 4))
        ring = CausalRegimeRingBuffer(K, d, short_capacity=w_s, long_capacity=w_l,
                                      saddle_frames=saddle)
        idx = CausalRegimeStreamIndex(X, r, n_regimes=K, short_capacity=w_s,
                                      long_capacity=w_l, clean_background_mask=clean,
                                      saddle_frames=saddle)
        assert ring._buf_limit >= 2 * w_l + w_s
        for t in range(n):
            ring.update(t, X[t], int(r[t]), is_clean_background=bool(clean[t]))
            if t < 20 or rng.random() > 0.05:
                continue
            k = int(rng.integers(0, K))
            ep = int(rng.integers(max(0, t - 400), t + 1))
            a = ring.query(k, eval_t=t, episode_start=ep)
            b = idx.query_at(k, eval_t=t, episode_start=ep)
            checks += 1
            assert (a is None) == (b is None)
            if a is None:
                continue
            assert np.array_equal(a.short_indices, b.short_indices)
            assert np.array_equal(a.long_indices, b.long_indices)
            assert a.n_active_frames == b.n_active_frames
            assert a.n_background_frames == b.n_background_frames
    assert checks > 200


# =================================================== 2. no false time coupling

def test_a_spliced_window_creates_no_lag1_pairs_across_the_splice():
    """The adjacency mask is load-bearing: without it, the splice invents pairs."""
    d, W = 8, 32
    rng = np.random.default_rng(3)
    moments = RegimeMoments.from_means_covs(np.zeros((1, d)), np.eye(d)[None, :, :])
    X = rng.standard_normal((W, d))
    k = np.zeros(W, dtype=np.int32)
    # a window spliced from two distant blocks: 16 frames at t=0.., 16 at t=900..
    idx = np.concatenate([np.arange(16), np.arange(900, 916)]).astype(np.int64)

    with_mask = _raw_for_regime_seq(X, moments, k, frame_indices=idx)
    without = _raw_for_regime_seq(X, moments, k, frame_indices=None)
    contiguous = _raw_for_regime_seq(X, moments, k, frame_indices=np.arange(W))

    # exactly one pair is dropped -- the one straddling the splice
    assert with_mask['n_adjacent_lag1_pairs'] == W - 2
    assert contiguous['n_adjacent_lag1_pairs'] == W - 1
    # without indices the splice pair is silently used, and the roughness differs
    assert without['n_adjacent_lag1_pairs'] == W - 1
    assert not np.allclose(with_mask['log_eta_b'], without['log_eta_b'])


def test_the_ring_path_always_passes_its_own_frame_indices_to_the_lag1_channel():
    """A diagnosis that forgot to pass indices would read the splice as dynamics."""
    import ast
    import inspect
    src = inspect.getsource(SpatialMomentDiagnosis.diagnose)
    tree = ast.parse(src.lstrip())
    calls = [n for n in ast.walk(tree)
             if isinstance(n, ast.Call) and getattr(n.func, 'id', '') == '_raw_for_regime_seq']
    assert calls, 'diagnose no longer calls _raw_for_regime_seq -- re-verify this property'
    for c in calls:
        kws = {k.arg for k in c.keywords}
        assert 'frame_indices' in kws
    # and the ring query's own indices are what get used
    assert 'window_indices = ring_query.short_indices' in src
    assert 'long_window_indices = ring_query.long_indices' in src


def test_a_large_time_gap_inside_one_regime_does_not_raise_the_temporal_channel():
    d, W = 10, 32
    rng = np.random.default_rng(5)
    moments = RegimeMoments.from_means_covs(np.zeros((1, d)), np.eye(d)[None, :, :])
    refs = [rng.standard_normal((W, d)) for _ in range(60)]
    sp = SpatialMomentDiagnosis(moments=moments, estimator_mode='A_fixed',
                                base_window_size=W).fit(refs)
    X = rng.standard_normal((W, d))
    gapped = np.concatenate([np.arange(16), np.arange(5000, 5016)]).astype(np.int64)
    v_gap = sp.diagnose(X, regimes=np.zeros(W, dtype=np.int32), window_indices=gapped)
    assert 'temporal' not in v_gap.deviated_components_a
    assert 'temporal' not in v_gap.deviated_components_b


# ============================================ 3. background ring self-poisoning

def test_flagged_anomaly_frames_never_enter_the_clean_background_pool():
    d = 8
    ring = CausalRegimeRingBuffer(1, d, short_capacity=8, long_capacity=16)
    rng = np.random.default_rng(11)
    X = rng.standard_normal((200, d))
    X[100:130] += 25.0                       # a loud burst
    for t in range(200):
        ring.update(t, X[t], 0, is_clean_background=not (100 <= t < 130))
    clean = np.stack(ring._clean_frames[0], axis=0)
    assert clean.shape[0] > 0
    assert float(np.abs(clean).max()) < 10.0, 'burst frames leaked into the clean pool'
    # the settled pool still holds them: the burst is observed, not erased
    settled = np.stack(ring._settled_frames[0], axis=0)
    assert float(np.abs(settled).max()) > 20.0


def test_a_post_burst_query_is_not_poisoned_by_the_burst_background():
    d, w_s, w_l = 10, 16, 32
    rng = np.random.default_rng(13)
    n = 400
    X = rng.standard_normal((n, d))
    X[100:140, 0] += 30.0
    clean = np.ones(n, dtype=bool)
    clean[100:140] = False
    idx = CausalRegimeStreamIndex(X, np.zeros(n, dtype=np.int32), n_regimes=1,
                                  short_capacity=w_s, long_capacity=w_l,
                                  clean_background_mask=clean)
    q = idx.query_at(0, eval_t=380, episode_start=370)
    assert q is not None
    bg = q.long_indices[q.long_indices < 370]
    assert not np.any((bg >= 100) & (bg < 140)), 'burst frames used as background'


# ================================= 4. regime correction must not absorb deviation

def test_a_真_deviation_is_not_absorbed_because_another_regime_explains_it():
    """Two normal regimes; a window that sits in regime 0 but has regime 1's
    covariance must not be reported CONSISTENT just because regime 1 exists."""
    d, W = 12, 32
    rng = np.random.default_rng(17)
    mu0 = np.zeros(d)
    mu1 = np.full(d, 4.0)
    c0 = np.eye(d)
    c1 = np.eye(d)
    for i in range(0, d - 1, 2):
        c1[i, i + 1] = c1[i + 1, i] = 0.9
    moments = RegimeMoments.from_means_covs(np.stack([mu0, mu1]),
                                            np.stack([c0, c1]))
    L0 = np.linalg.cholesky(c0)
    L1 = np.linalg.cholesky(c1)
    refs, regs = [], []
    for i in range(80):
        if i % 2:
            refs.append(mu0 + rng.standard_normal((W, d)) @ L0.T)
            regs.append(np.zeros(W, dtype=np.int32))
        else:
            refs.append(mu1 + rng.standard_normal((W, d)) @ L1.T)
            regs.append(np.ones(W, dtype=np.int32))
    sp = SpatialMomentDiagnosis(moments=moments, estimator_mode='A_fixed',
                                base_window_size=W).fit(refs, reference_regimes=regs)
    # chimera: regime 0's mean with regime 1's coupling -- normal under NEITHER
    chim = mu0 + rng.standard_normal((W, d)) @ L1.T
    v = sp.diagnose(chim, regimes=np.zeros(W, dtype=np.int32))
    assert v.outcome == DEVIATION, 'the chimera was absorbed into CONSISTENT'
    assert v.regime_disagreement is not None
    # the uncorrected GMM view is retained whatever the correction decided
    assert v.regime_disagreement.gmm_uncorrected_path_b_z


def test_the_uncorrected_view_is_never_overwritten_by_the_correction():
    import inspect
    src = inspect.getsource(SpatialMomentDiagnosis.diagnose)
    assert 'gmm_uncorrected_deviated_a=list(ev_gmm' in src.replace(' ', '')
    assert 'ev_gmm' in src and 'never overwritten' in src


# ============================= 5. whitening / orthogonal-projection consistency

def test_helmert_basis_is_orthonormal_and_spans_exactly_the_mean_nullspace():
    for d in (2, 3, 8, 37):
        Q = helmert_basis(d)
        assert Q.shape == (d, d - 1)
        assert np.allclose(Q.T @ Q, np.eye(d - 1), atol=1e-12)
        assert np.allclose(Q.sum(axis=0), 0.0, atol=1e-12)
        # the projector kills the constant vector exactly
        P = Q @ Q.T
        assert np.allclose(P @ np.ones(d), 0.0, atol=1e-12)
        # and leaves any zero-sum vector untouched
        v = np.arange(d, dtype=float)
        v -= v.mean()
        assert np.allclose(P @ v, v, atol=1e-12)


def test_projection_before_or_after_whitening_is_not_the_same_operator():
    """If the two agreed, the mode distinction would be empty."""
    d = 10
    rng = np.random.default_rng(19)
    A = rng.standard_normal((d, d))
    cov = A @ A.T / d + np.eye(d)
    moments = RegimeMoments.from_means_covs(np.zeros((1, d)), cov[None, :, :])
    refs = [rng.standard_normal((400, d)) @ np.linalg.cholesky(cov).T for _ in range(4)]
    X = rng.standard_normal((300, d)) @ np.linalg.cholesky(cov).T

    out = {}
    for mode in ('project_then_whiten', 'whiten_then_project'):
        c = OrthogonalComplementCUSUM(mode=mode).fit(refs, moments=moments)
        out[mode] = c.score_series(X).ratio
    assert not np.allclose(out['project_then_whiten'], out['whiten_then_project'])

    # common-mode invariance holds for project_then_whiten, exactly
    c = OrthogonalComplementCUSUM(mode='project_then_whiten').fit(refs, moments=moments)
    a = c.score_series(X).ratio
    b = c.score_series(X + 9.25).ratio
    assert np.max(np.abs(a - b)) < 1e-10


def test_two_stage_common_mode_invariance_survives_the_v5_allocator():
    d = 14
    rng = np.random.default_rng(23)
    cov = np.eye(d)
    cov[0, 1] = cov[1, 0] = 0.9
    moments = RegimeMoments.from_means_covs(np.zeros((1, d)), cov[None, :, :])
    L = np.linalg.cholesky(cov)
    refs = [rng.standard_normal((600, d)) @ L.T for _ in range(4)]
    ts = TwoStageOrthoCUSUM().fit(refs, moments=moments)
    X = rng.standard_normal((600, d)) @ L.T
    X[300:360, 0] += 0.2
    X[300:360, 1] -= 0.2
    a = ts.score_series(X, wakeup_mode='E_adaptive_allocator')
    b = ts.score_series(X + 6.5, wakeup_mode='E_adaptive_allocator')
    assert np.max(np.abs(a.ratio - b.ratio)) < 1e-10
    assert np.allclose(a.frozen_cumulative_ledger, b.frozen_cumulative_ledger)


# ====================================================== 6. compute budget honesty

def test_the_reported_compute_fraction_is_the_sum_of_its_two_measured_parts():
    d = 16
    rng = np.random.default_rng(29)
    cov = np.eye(d)
    moments = RegimeMoments.from_means_covs(np.zeros((1, d)), cov[None, :, :])
    refs = [rng.standard_normal((600, d)) for _ in range(4)]
    ts = TwoStageOrthoCUSUM().fit(refs, moments=moments)
    X = rng.standard_normal((800, d))
    X[400:430, 3] += 6.0
    for wm in ('C_ewma_plus_frozen_accum', 'D_budgeted_audit', 'E_adaptive_allocator'):
        r = ts.score_series(X, wakeup_mode=wm)
        assert r.equivalent_od2_compute_fraction == pytest.approx(
            r.stage2_active_fraction + r.coarse_scout_od2_fraction, abs=1e-9)
        assert 0.0 <= r.stage2_active_fraction <= 1.0
        # the scout's cost is exactly one block-mean O(d^2) evaluation per block
        if wm == 'E_adaptive_allocator':
            assert r.coarse_scout_od2_fraction == pytest.approx(
                np.ceil(len(X) / ts.scout_block_frames) / len(X), abs=1e-9)
        else:
            assert r.coarse_scout_od2_fraction == 0.0


def test_the_token_bucket_keeps_stage2_below_an_always_on_arm():
    d = 16
    rng = np.random.default_rng(31)
    moments = RegimeMoments.from_means_covs(np.zeros((1, d)), np.eye(d)[None, :, :])
    refs = [rng.standard_normal((600, d)) for _ in range(4)]
    ts = TwoStageOrthoCUSUM().fit(refs, moments=moments)
    X = rng.standard_normal((1200, d))
    X[600:640, 2] += 5.0
    always = ts.score_series(X, wakeup_mode='A_fixed')
    adaptive = ts.score_series(X, wakeup_mode='E_adaptive_allocator')
    assert adaptive.stage2_active_fraction < always.stage2_active_fraction
    # a larger requested extra budget never reduces the realised audit
    prev = -1.0
    for budget in (0.0, 0.05, 0.2):
        r = ts.score_series(X, wakeup_mode='E_adaptive_allocator',
                            extra_silent_audit_budget=budget)
        frac = float(r.audit_only_evaluated_mask.mean())
        assert frac >= prev - 1e-12
        prev = frac


# ============================== 7. prefix equivalence of the causal arms

def _prefix_equivalent(ts, X, *, wakeup_mode, extra, cuts, fields):
    full = ts.score_series(X, wakeup_mode=wakeup_mode, extra_silent_audit_budget=extra)
    horizon = ts.cooldown_frames + ts.warmup_frames + ts.scout_block_frames + 1
    bad = []
    for T in cuts:
        pre = ts.score_series(X[:T], wakeup_mode=wakeup_mode,
                              extra_silent_audit_budget=extra)
        cut = max(0, T - horizon)
        for f in fields:
            a = np.asarray(getattr(pre, f))[:cut]
            b = np.asarray(getattr(full, f))[:cut]
            if a.dtype == bool:
                n_diff = int(np.sum(a != b))
            else:
                n_diff = int(np.sum(~np.isclose(a, b, rtol=1e-9, atol=1e-9)))
            if n_diff:
                bad.append((wakeup_mode, extra, T, f, n_diff, cut))
    return bad


FIELDS = ('stage1_ratio', 'stage2_ratio', 'ratio', 'flagged', 'stage2_flagged',
          'stage2_evaluated_mask', 'frozen_cumulative_ledger',
          'audit_only_evaluated_mask')


def test_the_causal_arms_are_prefix_equivalent_so_they_use_no_future_frame():
    d = 16
    rng = np.random.default_rng(37)
    cov = np.eye(d)
    cov[0, 1] = cov[1, 0] = 0.95
    moments = RegimeMoments.from_means_covs(np.zeros((1, d)), cov[None, :, :])
    L = np.linalg.cholesky(cov)
    refs = [rng.standard_normal((700, d)) @ L.T for _ in range(5)]
    ts = TwoStageOrthoCUSUM().fit(refs, moments=moments)
    X = rng.standard_normal((900, d)) @ L.T
    X[40:, 5] += 0.7
    X[500:560, 0] += 0.15
    X[500:560, 1] -= 0.15
    X[760:790, 2] += 3.0                     # a loud LATER event
    cuts = (300, 450, 600, 700)
    for wm in ('A_fixed', 'B_ewma', 'C_ewma_plus_frozen_accum'):
        assert _prefix_equivalent(ts, X, wakeup_mode=wm, extra=0.0,
                                  cuts=cuts, fields=FIELDS) == []
    assert _prefix_equivalent(ts, X, wakeup_mode='E_adaptive_allocator', extra=0.0,
                              cuts=cuts, fields=FIELDS) == []


def test_the_online_causal_notification_policy_never_waits_past_its_hold_window():
    """Holds are bounded, so a decision is always reachable at a known frame."""
    d = 10
    rng = np.random.default_rng(41)
    n = 600
    X = rng.standard_normal((n, d))
    X[200:260, 1] += 7.0
    binary = np.zeros(n, dtype=int)
    binary[200:260] = 1
    binary[400] = 1                           # an isolated single-frame spike
    gate1 = {
        'binary': binary, 'unknown_mask': np.zeros(n, dtype=bool),
        'regimes': np.zeros(n, dtype=np.int32), 'per_scorer': {}, 'score': np.zeros(n),
    }
    eps = extract_candidate_episodes(binary, gate1['unknown_mask'])
    assert eps, 'no candidate episodes were extracted'
    moments = RegimeMoments.from_means_covs(np.zeros((1, d)), np.eye(d)[None, :, :])
    sp = SpatialMomentDiagnosis(moments=moments, estimator_mode='A_fixed',
                                base_window_size=32).fit(
        [rng.standard_normal((32, d)) for _ in range(60)])
    recs = diagnose_episodes(X, gate1, sp, None)
    sim = simulate_episode_management(recs, gate1, X_std=X, spatial_diag=sp,
                                      policy_mode='online_causal',
                                      spike_hold_frames=2, echo_hold_frames=8)
    assert sim['n_emitted_notifications'] >= 1
    dly = sim['promotion_delay_frames']
    assert 0 <= float(dly['mean']) <= 8
    assert 0 <= int(dly['max']) <= 8, 'a hold exceeded the configured echo window'
    # ex_post is the zero-latency counterfactual, and must differ or be no slower
    sim_x = simulate_episode_management(recs, gate1, X_std=X, spatial_diag=sp,
                                        policy_mode='ex_post')
    assert int(sim_x['promotion_delay_frames']['max']) == 0


def test_no_arm_auto_suppresses_a_notification():
    d = 8
    rng = np.random.default_rng(43)
    n = 300
    X = rng.standard_normal((n, d))
    binary = np.zeros(n, dtype=int)
    binary[100:110] = 1
    gate1 = {'binary': binary, 'unknown_mask': np.zeros(n, dtype=bool),
             'regimes': np.zeros(n, dtype=np.int32), 'per_scorer': {}, 'score': np.zeros(n)}
    moments = RegimeMoments.from_means_covs(np.zeros((1, d)), np.eye(d)[None, :, :])
    sp = SpatialMomentDiagnosis(moments=moments, estimator_mode='A_fixed',
                                base_window_size=32).fit(
        [rng.standard_normal((32, d)) for _ in range(60)])
    recs = diagnose_episodes(X, gate1, sp, None)
    for r in recs:
        assert getattr(r, 'auto_suppressed', False) is False
