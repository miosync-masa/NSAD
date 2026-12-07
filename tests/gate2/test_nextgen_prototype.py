"""Unit & mechanism tests for NSAD Next-Generation Prototype observers.

Covers:
  1. `SpatialMomentDiagnosis` (Path A whitened vs Path B sensor-coordinate)
     - 4 outcomes (`CONSISTENT`, `DEVIATION`, `HOLD`, `UNCOMPUTABLE`)
     - refusal to collapse location / variance / coupling into one scalar score
     - sensitivity to `Q in O(d)` sensor rotation where Gate 2a is 100% blind
     - Path B physical sensor / pair localization vs Path A coordinate mixing
  2. `OrthogonalComplementCUSUM`
     - projection-first order (`sensor_aligned`, `project_then_whiten`) exact
       invariance to common-mode shifts `+c * 1_d` vs `whiten_then_project` leakage
     - exact equivalence between streaming `update_frame()` and `score_series()`
     - detection of zero-sum `1^perp` drift invisible to Gate 1 `jump/gradual/drift`
  3. `diagnose_episodes`
     - `binary` and `unknown` kept semantically distinct
     - `auto_suppressed` structurally enforced as `False`
"""

from __future__ import annotations

import numpy as np
import pytest

from lambda3_detector.gate2 import (
    CausalRegimeRingBuffer,
    CausalRegimeStreamIndex,
    DirectStructuralDiagnosis,
    EpisodeDiagnosisRecord,
    OrthogonalComplementCUSUM,
    RegimeMoments,
    SpatialMomentDiagnosis,
    TwoStageOrthoCUSUM,
    compute_budget_capture_curve,
    diagnose_episodes,
    measure_episode_notification_latency,
    simulate_episode_management,
)
from lambda3_detector.gate2.direct_structural import (
    CONSISTENT,
    DEVIATION,
    HOLD,
    UNCOMPUTABLE,
)
from lambda3_detector.streaming import (
    StreamingGradualScorer,
    StreamingJumpScorer,
    StreamingStructuralDriftScorer,
)


def _anisotropic_cov(d: int = 6) -> np.ndarray:
    """Strongly anisotropic covariance whose eigenvectors are NOT aligned with `1_d`."""
    C = np.eye(d, dtype=np.float64)
    # Pair (0, 1) tightly coupled with larger variance; sensors 2..5 independent smaller variance
    C[0, 0], C[1, 1] = 2.2, 2.0
    C[0, 1] = C[1, 0] = 1.85
    for j in range(2, d):
        C[j, j] = 0.4 + 0.1 * j
    return C


def test_spatial_moment_refuses_scalar_collapse_and_separates_four_outcomes():
    rng = np.random.default_rng(0)
    refs = [rng.standard_normal((32, 5)) for _ in range(40)]
    diag = SpatialMomentDiagnosis(min_reference_windows=30, z_threshold=4.0).fit(refs)

    v_norm = diag.diagnose(rng.standard_normal((32, 5)))
    assert v_norm.outcome in (CONSISTENT, DEVIATION)
    with pytest.raises(TypeError, match='separate'):
        _ = v_norm.score
    with pytest.raises(TypeError):
        _ = float(v_norm)

    # Thin reference -> HOLD (never DEVIATION even on 10x scaled input)
    thin = SpatialMomentDiagnosis(min_reference_windows=30).fit(refs[:5])
    assert thin.diagnose(rng.standard_normal((32, 5)) * 10.0).outcome == HOLD

    # Broken / NaN / short window -> UNCOMPUTABLE
    assert diag.diagnose(rng.standard_normal((2, 5))).outcome == UNCOMPUTABLE
    bad = rng.standard_normal((32, 5))
    bad[3, 1] = np.nan
    assert diag.diagnose(bad).outcome == UNCOMPUTABLE


def test_orthogonal_sensor_rotation_is_invisible_to_gate2a_and_caught_by_spatial_moment():
    rng = np.random.default_rng(7)
    d, W = 6, 40
    cov = _anisotropic_cov(d)
    L = np.linalg.cholesky(cov)
    refs = [rng.standard_normal((W, d)) @ L.T for _ in range(60)]

    g2a = DirectStructuralDiagnosis(min_reference_windows=30, z_threshold=4.0).fit(refs)
    moments = RegimeMoments.from_means_covs(np.zeros((1, d)), cov[None, :, :])
    sp = SpatialMomentDiagnosis(moments=moments, min_reference_windows=30, z_threshold=4.0).fit(refs)

    X = rng.standard_normal((W, d)) @ L.T
    # Swap sensor 0 and sensor 4 (an exact orthogonal permutation Q in O(d))
    Q = np.eye(d)
    Q[0, 0] = Q[4, 4] = 0.0
    Q[0, 4] = Q[4, 0] = 1.0
    X_rot = X @ Q

    v2a_0 = g2a.diagnose(X)
    v2a_r = g2a.diagnose(X_rot)
    for axis_name in v2a_0.axes:
        assert v2a_r.axes[axis_name] == pytest.approx(v2a_0.axes[axis_name], rel=1e-13)

    vsp = sp.diagnose(X_rot)
    assert vsp.outcome == DEVIATION
    assert 'coupling' in vsp.deviated_components_a
    assert 'coupling' in vsp.deviated_components_b
    # Path B must implicate physical pair (0, 1) or (1, 4)
    top_pair_sets = [{i, j} for i, j, _ in vsp.top_coupling_pairs[:2]]
    assert ({0, 1} in top_pair_sets) or ({1, 4} in top_pair_sets)


def test_projection_order_determines_common_mode_invariance_in_ortho_cusum():
    rng = np.random.default_rng(11)
    d = 6
    cov = _anisotropic_cov(d)
    L = np.linalg.cholesky(cov)
    moments = RegimeMoments.from_means_covs(np.zeros((1, d)), cov[None, :, :])
    ref_blocks = [rng.standard_normal((300, d)) @ L.T for _ in range(4)]

    c_align = OrthogonalComplementCUSUM(mode='sensor_aligned').fit(ref_blocks, moments=moments)
    c_pw = OrthogonalComplementCUSUM(mode='project_then_whiten').fit(ref_blocks, moments=moments)
    c_wp = OrthogonalComplementCUSUM(mode='whiten_then_project').fit(ref_blocks, moments=moments)

    X_base = rng.standard_normal((120, d)) @ L.T
    # Pure common-mode shift +5.0 * 1_d in Gate 1's coordinate space!
    X_cm = X_base + 5.0

    r_align_0 = c_align.score_series(X_base).raw_max
    r_align_cm = c_align.score_series(X_cm).raw_max
    r_pw_0 = c_pw.score_series(X_base).raw_max
    r_pw_cm = c_pw.score_series(X_cm).raw_max
    r_wp_0 = c_wp.score_series(X_base).raw_max
    r_wp_cm = c_wp.score_series(X_cm).raw_max

    # Project-first modes are strictly invariant to common-mode shift!
    assert np.max(np.abs(r_align_cm - r_align_0)) < 1e-11
    assert np.max(np.abs(r_pw_cm - r_pw_0)) < 1e-11
    # Whiten-first leaks common-mode shift massively because 1_d is not an eigenvector of cov!
    assert np.max(np.abs(r_wp_cm - r_wp_0)) > 10.0


def test_ortho_cusum_streaming_update_matches_batch_and_catches_gate1_nullspace_drift():
    rng = np.random.default_rng(19)
    d = 6
    X_cal = rng.standard_normal((500, d))
    X_test = rng.standard_normal((160, d))

    # Zero-sum ramp drift in 1^perp: sensor 0 up, sensor 3 down
    ramp = np.linspace(0.0, 2.2, 100)
    X_pert = X_test.copy()
    X_pert[60:, 0] += ramp
    X_pert[60:, 3] -= ramp

    # Gate 1's 1D-projected scorers have EXACT zero sensitivity to 1^perp drift
    for cls in (StreamingJumpScorer, StreamingGradualScorer, StreamingStructuralDriftScorer):
        s = cls()
        s.calibrate(X_cal)
        diff = max(
            abs(s.score(np.vstack([X_cal, X_test]), len(X_cal) + t)
                - s.score(np.vstack([X_cal, X_pert]), len(X_cal) + t))
            for t in range(60, 160)
        )
        assert diff < 1e-12, cls.__name__

    # OrthogonalComplementCUSUM catches it and names sensor 0 or 3
    oc = OrthogonalComplementCUSUM(mode='sensor_aligned').fit([X_cal])
    batch_res = oc.score_series(X_pert)
    assert np.any(batch_res.flagged[80:])
    peak_t = 60 + int(np.argmax(batch_res.ratio[60:]))
    assert int(batch_res.dominant_sensor[peak_t]) in (0, 3)

    # Verify O(d) frame-by-frame update_frame() equals score_series() identically
    oc.reset_state()
    stream_ratios = [oc.update_frame(X_pert[t])[0] for t in range(len(X_pert))]
    assert np.allclose(stream_ratios, batch_res.ratio, atol=1e-12)


def test_episode_record_forbids_auto_suppression():
    with pytest.raises(ValueError, match='auto_suppressed must remain False'):
        EpisodeDiagnosisRecord(
            episode_id=0, start_frame=0, end_frame=1, duration=2,
            n_binary_frames=2, n_unknown_frames=0, n_both_binary_and_unknown=0,
            n_ortho_cusum_frames=0, primary_channel_origin='binary_only',
            peak_gate1_score=1.2, peak_unknown_margin=-1.0,
            active_gate1_scorers=['StreamingJumpScorer'],
            regime_pre=0, regime_post=0, has_regime_transition=False,
            regime_hijack_detected=False,
            spatial_verdict=None, peak_ortho_cusum_ratio=0.1,
            ortho_dominant_sensor=0, ortho_dominant_sign=1,
            primary_mechanism='isolated_spike',
            auto_suppressed=True,
        )


def _two_regime_moments(d: int = 6):
    """Two regimes differing in mean, diagonal scale, and block correlation sign."""
    mu0 = np.full(d, -2.0, dtype=np.float64)
    mu1 = np.full(d, +2.0, dtype=np.float64)
    cov0 = np.eye(d, dtype=np.float64) * 0.25
    cov1 = np.eye(d, dtype=np.float64) * 0.45
    # Subsystem A (0, 1, 2): strong positive correlation in both regimes
    for i in range(3):
        for j in range(3):
            if i != j:
                cov0[i, j] = 0.25 * (0.85 ** abs(i - j))
                cov1[i, j] = 0.45 * (0.82 ** abs(i - j))
    # Subsystem B (3, 4, 5): positive in regime 0, inverted in regime 1
    for i in range(3, d):
        for j in range(3, d):
            if i != j:
                cov0[i, j] = 0.25 * (0.80 ** abs(i - j))
                cov1[i, j] = 0.45 * ((-0.70) ** abs(i - j))
    moments = RegimeMoments.from_means_covs(
        np.vstack([mu0, mu1]),
        np.stack([cov0, cov1], axis=0),
    )
    return moments, (mu0, cov0), (mu1, cov1)


def test_regime_hijack_safeguard_prevents_phantom_coupling_under_common_mode_shift():
    rng = np.random.default_rng(23)
    d, W = 6, 40
    moments, (mu0, cov0), (mu1, cov1) = _two_regime_moments(d)
    L0 = np.linalg.cholesky(cov0)
    L1 = np.linalg.cholesky(cov1)
    refs = (
        [mu0 + rng.standard_normal((W, d)) @ L0.T for _ in range(35)]
        + [mu1 + rng.standard_normal((W, d)) @ L1.T for _ in range(35)]
    )
    sp = SpatialMomentDiagnosis(moments=moments, min_reference_windows=30, z_threshold=4.0).fit(refs)

    # Shift a Regime-0 window deep into Regime-1's Voronoi cell (+3.6 * 1_d -> mean ~ +1.6)
    X_shift = mu0 + (rng.standard_normal((W, d)) @ L0.T) + 3.6
    assert np.all(moments.assign_regimes(X_shift) == 1)

    v = sp.diagnose(X_shift)
    assert v.outcome == DEVIATION
    assert v.regime_hijack_detected is True
    assert v.covariance_matched_regime == 0
    assert 'location' in v.deviated_components_a
    assert 'location' in v.deviated_components_b
    assert 'coupling' not in v.deviated_components_a
    assert 'coupling' not in v.deviated_components_b
    assert v.common_mode_energy_ratio > 0.85


def test_scale_correlation_decoupling_in_path_b_vs_path_a_coordinate_mixing():
    rng = np.random.default_rng(29)
    d, W = 6, 48
    moments, (mu0, cov0), (mu1, cov1) = _two_regime_moments(d)
    L0 = np.linalg.cholesky(cov0)
    L1 = np.linalg.cholesky(cov1)
    refs = (
        [mu0 + rng.standard_normal((W, d)) @ L0.T for _ in range(40)]
        + [mu1 + rng.standard_normal((W, d)) @ L1.T for _ in range(40)]
    )
    sp = SpatialMomentDiagnosis(moments=moments, min_reference_windows=30, z_threshold=4.0).fit(refs)

    # Pure single-sensor variance inflation on sensor 0 (exact pairwise correlation preserved)
    fluct = rng.standard_normal((W, d)) @ L0.T
    fluct[:, 0] *= 3.5
    X_var = mu0 + fluct

    v = sp.diagnose(X_var)
    assert v.outcome == DEVIATION
    assert v.regime_hijack_detected is False
    # Path A's ZCA whitening mixes sensor 0's variance into whitened off-diagonal coupling
    assert 'variance' in v.deviated_components_a
    assert 'coupling' in v.deviated_components_a
    # Path B decouples scale from Fisher-z correlation and isolates physical sensor 0
    assert 'variance' in v.deviated_components_b
    assert 'coupling' not in v.deviated_components_b
    assert v.top_variance_sensors[0][0] == 0


def test_episode_triage_distinguishes_clean_transition_echo_from_transition_plus_deviation():
    rng = np.random.default_rng(31)
    d, W = 6, 32
    moments, (mu0, cov0), (mu1, cov1) = _two_regime_moments(d)
    L0 = np.linalg.cholesky(cov0)
    L1 = np.linalg.cholesky(cov1)
    refs = (
        [mu0 + rng.standard_normal((W, d)) @ L0.T for _ in range(35)]
        + [mu1 + rng.standard_normal((W, d)) @ L1.T for _ in range(35)]
    )
    sp = SpatialMomentDiagnosis(moments=moments, min_reference_windows=30, z_threshold=4.0).fit(refs)

    pre = mu0 + rng.standard_normal((80, d)) @ L0.T
    post_clean = mu1 + rng.standard_normal((80, d)) @ L1.T
    seq_clean = np.vstack([pre, post_clean])

    # Simulated Gate 1 transition alarm at frames 80..85
    binary = np.zeros(160, dtype=int)
    binary[80:86] = 1
    unknown = np.zeros(160, dtype=bool)
    unknown[80:82] = True  # brief 2-frame transition saddle flicker
    regimes = np.array([0] * 80 + [1] * 80, dtype=np.int32)
    gate1_out = {
        'binary': binary,
        'unknown_mask': unknown,
        'score': binary.astype(float) * 2.5,
        'regimes': regimes,
    }

    recs_clean = diagnose_episodes(seq_clean, gate1_out, sp, window_size=W)
    assert len(recs_clean) == 1
    assert recs_clean[0].primary_mechanism == 'transition_echo'
    assert recs_clean[0].suppression_candidate is True
    assert recs_clean[0].auto_suppressed is False

    # Now inject an orthogonal sensor swap (0 <-> 3) right after the transition
    post_fault = post_clean.copy()
    f0 = (post_fault[:48, 0] - mu1[0])
    f3 = (post_fault[:48, 3] - mu1[3])
    post_fault[:48, 0] = mu1[0] + f3
    post_fault[:48, 3] = mu1[3] + f0
    seq_fault = np.vstack([pre, post_fault])

    recs_fault = diagnose_episodes(seq_fault, gate1_out, sp, window_size=W)
    assert len(recs_fault) == 1
    assert recs_fault[0].primary_mechanism == 'transition_plus_deviation'
    assert recs_fault[0].suppression_candidate is False
    assert recs_fault[0].auto_suppressed is False


def test_1lag_temporal_channel_catches_time_shuffle_chatter_and_lead_lag_reversal():
    rng = np.random.default_rng(41)
    d, W = 6, 48
    phi = 0.80

    def sim_ar_lead_lag(n_frames: int) -> np.ndarray:
        out = np.zeros((n_frames, d), dtype=np.float64)
        z = rng.standard_normal(d)
        sc = np.sqrt(1.0 - phi * phi)
        for t in range(n_frames):
            eps = rng.standard_normal(d)
            z_next = phi * z + sc * eps
            # Directional lead-lag: sensor 0 strongly drives sensor 1 one step later
            z_next[1] = 0.75 * z[0] + np.sqrt(1.0 - 0.75**2) * eps[1]
            z = z_next
            out[t] = z
        return out

    refs = [sim_ar_lead_lag(W) for _ in range(60)]
    sp = SpatialMomentDiagnosis(min_reference_windows=30, z_threshold=4.0).fit(refs)

    # 1. Pure temporal shuffle (D7): 0-lag L/V/C invariant, 1-lag 'temporal' fires
    X_clean = sim_ar_lead_lag(W)
    X_shuf = X_clean[rng.permutation(W)]
    v_shuf = sp.diagnose(X_shuf)
    assert v_shuf.outcome == DEVIATION
    assert 'temporal' in v_shuf.deviated_components_a
    assert 'temporal' in v_shuf.deviated_components_b
    assert 'variance' not in v_shuf.deviated_components_b

    # 2. Single-sensor sign-alternating HF chatter on sensor 3 (preserves exact mean & variance)
    X_chat = sim_ar_lead_lag(W)
    mu3 = X_chat[:, 3].mean()
    X_chat[:, 3] = mu3 + ((-1.0) ** np.arange(W)) * (X_chat[:, 3] - mu3)
    v_chat = sp.diagnose(X_chat)
    assert v_chat.outcome == DEVIATION
    assert 'temporal' in v_chat.deviated_components_b
    assert 'variance' not in v_chat.deviated_components_b
    assert v_chat.top_temporal_sensors[0][0] == 3

    # 3. Directional lead-lag reversal (sensor 1 now drives sensor 0 instead of 0 -> 1)
    X_rev = sim_ar_lead_lag(W)
    X_rev[:, [0, 1]] = X_rev[:, [1, 0]]
    v_rev = sp.diagnose(X_rev)
    assert v_rev.outcome == DEVIATION
    assert 'temporal' in v_rev.deviated_components_b
    assert set(v_rev.top_temporal_pairs[0][:2]) == {0, 1}


def test_two_stage_ortho_cusum_preserves_common_mode_invariance_and_reduces_stage2_compute():
    rng = np.random.default_rng(53)
    d = 8
    # Strongly correlated pair (0, 1) with rho = 0.92 so whitened 1^perp has ~2.5x SNR gain
    cov = np.eye(d, dtype=np.float64)
    cov[0, 0] = cov[1, 1] = 1.8
    cov[0, 1] = cov[1, 0] = 1.8 * 0.92
    L = np.linalg.cholesky(cov)
    moments = RegimeMoments.from_means_covs(np.zeros((1, d)), cov[None, :, :])

    ref_blocks = [rng.standard_normal((500, d)) @ L.T for _ in range(6)]
    ts = TwoStageOrthoCUSUM().fit(ref_blocks, moments=moments)

    # Clean stream: O(d^2) Stage 2 runs on only a small minority of frames
    X_clean = rng.standard_normal((600, d)) @ L.T
    res_clean = ts.score_series(X_clean)
    assert res_clean.stage2_active_fraction < 0.35

    # Exact common-mode shift invariance (+6.0 * 1_d)
    res_cm = ts.score_series(X_clean + 6.0)
    assert np.max(np.abs(res_cm.ratio - res_clean.ratio)) < 1e-11

    # Subtle opposing drift on tightly correlated pair (0 up, 1 down):
    # Stage 1 reaches wakeup (>= 0.45) while Stage 2 whitening confirms (>= 1.0)
    X_drift = (rng.standard_normal((200, d)) @ L.T)
    ramp = np.linspace(0.0, 0.70, 120)
    X_drift[80:, 0] += ramp
    X_drift[80:, 1] -= ramp
    res_drift = ts.score_series(X_drift)
    assert np.any(res_drift.flagged[100:])
    peak_t = 80 + int(np.argmax(res_drift.ratio[80:]))
    assert int(res_drift.dominant_sensor[peak_t]) in (0, 1)


def test_high_dim_multiresolution_and_shrinkage_avoid_acute_dilution():
    rng = np.random.default_rng(61)
    d, w_s, w_l = 30, 24, 64  # W_short < d (rank-deficient without shrinkage/multiresolution!)
    cov = np.eye(d, dtype=np.float64)
    for i in range(5):
        for j in range(5):
            if i != j:
                cov[i, j] = 0.86 ** abs(i - j)
    L = np.linalg.cholesky(cov)
    moments = RegimeMoments.from_means_covs(np.zeros((1, d)), cov[None, :, :])

    ref_long = [rng.standard_normal((w_l, d)) @ L.T for _ in range(45)]
    ref_short = [w[-w_s:] for w in ref_long]

    sp_multi = SpatialMomentDiagnosis(
        moments=moments,
        estimator_mode='D_multiresolution',
        base_window_size=w_s,
        long_window_size=w_l,
    ).fit(ref_short, long_reference_windows=ref_long)

    # 1. Sustained coupling swap (sensor 0 <-> sensor 10) caught via W_long=64
    X_swap = rng.standard_normal((w_l, d)) @ L.T
    X_swap[:, [0, 10]] = X_swap[:, [10, 0]]
    v_swap = sp_multi.diagnose(X_swap[-w_s:], long_window=X_swap)
    assert v_swap.outcome == DEVIATION
    assert 'coupling' in v_swap.deviated_components_b
    assert v_swap.coupling_window_n == w_l
    assert v_swap.shrinkage_alpha_b > 0.0

    # 2. Acute 8-frame variance burst on sensor 7 caught via W_short=24 without W_long=64 dilution
    sp_long_only = SpatialMomentDiagnosis(
        moments=moments, estimator_mode='C_adaptive_window', base_window_size=w_s
    ).fit(ref_long)
    X_burst = rng.standard_normal((w_l, d)) @ L.T
    X_burst[-8:, 7] *= 5.0
    v_burst = sp_multi.diagnose(X_burst[-w_s:], long_window=X_burst)
    v_long = sp_long_only.diagnose(X_burst)
    assert v_burst.outcome == DEVIATION
    assert 'variance' in v_burst.deviated_components_b
    assert v_burst.top_variance_sensors[0][0] == 7
    assert v_burst.path_b_z['variance_element_peak'] > v_long.path_b_z['variance_element_peak']


def test_adaptive_wakeup_preserves_frozen_reference_and_audits_silent_drift():
    rng = np.random.default_rng(73)
    d = 10
    cov = np.eye(d, dtype=np.float64)
    cov[0, 1] = cov[1, 0] = 0.96
    L = np.linalg.cholesky(cov)
    moments = RegimeMoments.from_means_covs(np.zeros((1, d)), cov[None, :, :])

    refs = [rng.standard_normal((600, d)) @ L.T for _ in range(5)]
    ts = TwoStageOrthoCUSUM().fit(refs, moments=moments)
    orig_means = ts.stage2_whitened.moments.means.copy()

    X = rng.standard_normal((900, d)) @ L.T
    # Persistent step offset on sensor 5 from t=60..900 (saturates fixed wakeup A)
    X[60:, 5] += 0.85
    # Subtle opposing drift on correlated pair (0, 1) at t=500..545
    ramp = np.linspace(0.10, 0.34, 46)
    X[500:546, 0] += ramp
    X[500:546, 1] -= ramp

    res_a = ts.score_series(X, wakeup_mode='A_fixed')
    res_c = ts.score_series(X, wakeup_mode='C_ewma_plus_frozen_accum')
    res_d = ts.score_series(X, wakeup_mode='D_budgeted_audit', extra_silent_audit_budget=0.25)

    # Frozen reference and unfrozen cumulative ledger are bit-identical across all modes!
    assert np.array_equal(ts.stage2_whitened.moments.means, orig_means)
    assert np.allclose(res_a.stage1_ratio, res_c.stage1_ratio)
    assert np.allclose(res_a.frozen_cumulative_ledger, res_c.frozen_cumulative_ledger)
    assert res_c.frozen_cumulative_ledger[-1] > 100.0

    # Adaptive EWMA wakeup dramatically cuts plateau Stage-2 duty cycle vs A_fixed
    assert res_c.stage2_active_fraction < 0.5 * res_a.stage2_active_fraction
    # Arm D budgeted audit evaluates silent spans and detects the correlated drift
    assert bool(np.any(res_d.stage2_flagged[500:546]))


def test_multi_reference_disagreement_prevents_reverse_absorption_without_overwriting():
    rng = np.random.default_rng(79)
    d, W = 6, 40
    moments, (mu0, cov0), (mu1, cov1) = _two_regime_moments(d)
    L0 = np.linalg.cholesky(cov0)
    L1 = np.linalg.cholesky(cov1)
    refs = (
        [mu0 + rng.standard_normal((W, d)) @ L0.T for _ in range(35)]
        + [mu1 + rng.standard_normal((W, d)) @ L1.T for _ in range(35)]
    )
    sp = SpatialMomentDiagnosis(moments=moments, estimator_mode='B_shrinkage').fit(refs)

    # 1. Forward location hijack (mu0 + 3.6 -> Voronoi cell 1, cov0): raw GMM coupling NOT overwritten!
    X_fwd = mu0 + (rng.standard_normal((W, d)) @ L0.T) + 3.6
    v_fwd = sp.diagnose(X_fwd, prev_stable_regime=0)
    assert v_fwd.outcome == DEVIATION
    assert v_fwd.regime_disagreement.disagreement_type == 'location_hijack'
    assert 'location' in v_fwd.deviated_components_b
    assert 'coupling' not in v_fwd.deviated_components_b
    assert 'coupling' in v_fwd.regime_disagreement.gmm_uncorrected_deviated_b

    # 2. Reverse problem: mean stays at mu0 (prev_stable=0), covariance mutates to cov1!
    #    Must NEVER be absorbed into k_cov=1; must report DEVIATION with coupling!
    X_rev = mu0 + (rng.standard_normal((W, d)) @ L1.T)
    v_rev = sp.diagnose(X_rev, prev_stable_regime=0)
    assert v_rev.outcome == DEVIATION
    assert 'coupling' in v_rev.deviated_components_b
    assert not v_rev.regime_disagreement.any_single_regime_consistent
    assert v_rev.regime_disagreement.disagreement_type in (
        'cross_regime_covariance_mutation',
        'chimera_mismatch',
    )


def test_episode_lifecycle_distinguishes_online_causal_hold_latency_from_ex_post():
    rng = np.random.default_rng(83)
    d, W = 6, 32
    moments, (mu0, cov0), _ = _two_regime_moments(d)
    L0 = np.linalg.cholesky(cov0)
    refs = [mu0 + rng.standard_normal((W, d)) @ L0.T for _ in range(40)]
    sp = SpatialMomentDiagnosis(moments=moments, min_reference_windows=30).fit(refs)

    X = mu0 + rng.standard_normal((220, d)) @ L0.T
    # Episode 0 (t=40..41): 2-frame single-scorer isolated spike (unknown=0)
    # Episode 1 (t=100..115): real sustained shift that starts as 1-scorer unknown=0 at t=100..101
    #                         and triggers unknown at t=102..115 (tests 2-frame online hold delay!)
    # Episode 2 (t=130..145): second flicker of the same common-mode location shift (tests aggregation!)
    X[100:116] += 3.0
    X[130:146] += 3.0

    binary = np.zeros(220, dtype=int)
    binary[40:42] = 1
    binary[100:116] = 1
    binary[130:146] = 1

    unknown = np.zeros(220, dtype=bool)
    unknown[102:116] = True
    unknown[130:146] = True

    regimes = np.zeros(220, dtype=np.int32)
    s_jump = binary.astype(float) * 2.0
    gate1_out = {
        'binary': binary,
        'unknown_mask': unknown,
        'score': s_jump,
        'regimes': regimes,
        'per_scorer': {'StreamingJumpScorer': s_jump},
        'thresholds_per_regime': {0: {'StreamingJumpScorer': 1.0}},
    }

    recs = diagnose_episodes(X, gate1_out, sp, window_size=W)
    assert len(recs) == 3

    sim_ex = simulate_episode_management(recs, gate1_out, X_std=X, spatial_diag=sp, policy_mode='ex_post')
    sim_on = simulate_episode_management(recs, gate1_out, X_std=X, spatial_diag=sp, policy_mode='online_causal')

    # Both resolve the 2-frame isolated spike and aggregate the 2nd shift flicker -> only 1 notification!
    assert sim_ex['n_emitted_notifications'] == 1
    assert sim_on['n_emitted_notifications'] == 1
    # Ex-post claims 0 delay, whereas online causal honestly records the 2-frame spike-hold delay!
    assert sim_ex['promotion_delay_frames']['max'] == 0
    assert sim_on['promotion_delay_frames']['max'] == 2


def test_causal_regime_ring_buffer_matches_stream_index_and_eliminates_short_dwell_mixing():
    rng = np.random.default_rng(91)
    d, w_s, w_l = 24, 32, 64
    moments, (mu0, cov0), (mu1, cov1) = _two_regime_moments(d)
    L0 = np.linalg.cholesky(cov0)
    L1 = np.linalg.cholesky(cov1)

    def build_rapid_switching_stream(n_visits: int, dwell: int = 10) -> tuple[np.ndarray, np.ndarray]:
        xs, rs = [], []
        prev_mu = mu0
        for v in range(n_visits):
            k = v % 2
            mu_k, L_k = (mu0, L0) if k == 0 else (mu1, L1)
            seg = mu_k + (rng.standard_normal((dwell, d)) @ L_k.T)
            if v > 0:
                # Physical 2-frame transition slew chord at regime boundary
                seg[0] = 0.65 * prev_mu + 0.35 * mu_k + 0.3 * rng.standard_normal(d)
                seg[1] = 0.25 * prev_mu + 0.75 * mu_k + 0.3 * rng.standard_normal(d)
            xs.append(seg)
            rs.append(np.full(dwell, k, dtype=np.int32))
            prev_mu = mu_k
        return np.vstack(xs), np.concatenate(rs)

    X_tr, r_tr = build_rapid_switching_stream(120, dwell=10)
    X_te, r_te = build_rapid_switching_stream(40, dwell=10)
    clean_mask = np.ones(len(X_te), dtype=bool)
    # Inject a severe fault during visit 20 (frames 200..209, regime 0) and mark it non-clean
    X_te[200:210, 0] += 9.0
    X_te[200:210, 3] *= 6.0
    clean_mask[200:210] = False

    # 1. Incremental CausalRegimeRingBuffer must match CausalRegimeStreamIndex bit-identically
    ring = CausalRegimeRingBuffer(n_regimes=2, n_features=d, short_capacity=w_s, long_capacity=w_l)
    idx_stream = CausalRegimeStreamIndex(
        X_te, r_te, n_regimes=2, short_capacity=w_s, long_capacity=w_l, clean_background_mask=clean_mask
    )
    for t in range(len(X_te)):
        ring.update(t, X_te[t], int(r_te[t]), is_clean_background=bool(clean_mask[t]))
        if t in (155, 208, 248, 328):
            q_inc = ring.query(int(r_te[t]), eval_t=t, episode_start=t - 5, moments=moments)
            q_idx = idx_stream.query_at(int(r_te[t]), eval_t=t, episode_start=t - 5, moments=moments)
            assert q_inc is not None and q_idx is not None
            assert np.array_equal(q_inc.short_indices, q_idx.short_indices)
            assert np.array_equal(q_inc.long_indices, q_idx.long_indices)
            assert np.allclose(q_inc.short_window, q_idx.short_window)
            assert np.allclose(q_inc.long_window, q_idx.long_window)

    # 2. Fit Mode E on rapid-switching train stream; verify healthy post-fault visit (frames 240..249)
    #    in regime 0 is pure single-regime, splice-safe, and NOT poisoned by visit 20's fault!
    tr_chunks = [X_tr[s : s + 32] for s in range(0, len(X_tr) - 32 + 1, 32)]
    tr_r_chunks = [r_tr[s : s + 32] for s in range(0, len(X_tr) - 32 + 1, 32)]
    sp_e = SpatialMomentDiagnosis(
        moments=moments,
        estimator_mode='E_regime_ring_multiresolution',
        base_window_size=w_s,
        long_window_size=w_l,
    ).fit(tr_chunks, reference_regimes=tr_r_chunks)

    q_after = idx_stream.query_at(0, eval_t=249, episode_start=240, moments=moments)
    v_after = sp_e.diagnose(X_te[249 - w_s + 1 : 250], regimes=r_te[249 - w_s + 1 : 250], ring_query=q_after)
    assert v_after.ring_buffer_used is True
    assert v_after.is_mixed_regime_window is False
    assert v_after.coupling_window_n == w_l
    assert v_after.outcome == CONSISTENT


def test_causal_regime_ring_buffer_detects_single_visit_burst_and_intermittent_coupling():
    rng = np.random.default_rng(97)
    d, w_s, w_l = 24, 32, 64
    moments, (mu0, cov0), (mu1, cov1) = _two_regime_moments(d)
    L0 = np.linalg.cholesky(cov0)
    L1 = np.linalg.cholesky(cov1)

    def make_stream(n_visits: int, swap_reg1: bool = False, burst_visit: int = -1):
        xs, rs = [], []
        for v in range(n_visits):
            k = v % 2
            mu_k, L_k = (mu0, L0) if k == 0 else (mu1, L1)
            fluct = rng.standard_normal((12, d)) @ L_k.T
            if k == 1 and swap_reg1:
                fluct[:, [0, 3]] = fluct[:, [3, 0]]
            if v == burst_visit:
                fluct[-8:, 4] *= 5.0
            xs.append(mu_k + fluct)
            rs.append(np.full(12, k, dtype=np.int32))
        return np.vstack(xs), np.concatenate(rs)

    X_tr, r_tr = make_stream(100)
    sp_e = SpatialMomentDiagnosis(
        moments=moments,
        estimator_mode='E_regime_ring_multiresolution',
        base_window_size=w_s,
        long_window_size=w_l,
    ).fit(
        [X_tr[s : s + 32] for s in range(0, len(X_tr) - 32 + 1, 32)],
        reference_regimes=[r_tr[s : s + 32] for s in range(0, len(r_tr) - 32 + 1, 32)],
    )

    # 1. Intermittent coupling fault active ONLY during regime 1 visits (12 frames at a time)
    X_coup, r_coup = make_stream(24, swap_reg1=True)
    idx_c = CausalRegimeStreamIndex(X_coup, r_coup, n_regimes=2, short_capacity=w_s, long_capacity=w_l)
    q_c = idx_c.query_at(1, eval_t=len(X_coup) - 1, episode_start=0, moments=moments)
    v_c = sp_e.diagnose(X_coup[-w_s:], regimes=r_coup[-w_s:], ring_query=q_c)
    assert v_c.outcome == DEVIATION
    assert 'coupling' in v_c.deviated_components_b

    # 2. Single-visit 8-frame acute variance burst on sensor 4 in final regime-1 visit
    X_b, r_b = make_stream(24, burst_visit=23)
    idx_b = CausalRegimeStreamIndex(X_b, r_b, n_regimes=2, short_capacity=w_s, long_capacity=w_l)
    q_b = idx_b.query_at(1, eval_t=len(X_b) - 1, episode_start=len(X_b) - 12, moments=moments)
    v_b = sp_e.diagnose(X_b[-w_s:], regimes=r_b[-w_s:], ring_query=q_b)
    assert v_b.outcome == DEVIATION
    assert 'variance' in v_b.deviated_components_b
    assert v_b.top_variance_sensors[0][0] == 4


def test_adaptive_allocator_recovers_subslack_correlated_drift_under_honest_od2_budget():
    rng = np.random.default_rng(103)
    d = 20
    cov = np.eye(d, dtype=np.float64)
    cov[0, 1] = cov[1, 0] = 0.96
    L = np.linalg.cholesky(cov)
    moments = RegimeMoments.from_means_covs(np.zeros((1, d)), cov[None, :, :])

    refs = [rng.standard_normal((800, d)) @ L.T for _ in range(6)]
    ts = TwoStageOrthoCUSUM().fit(refs, moments=moments)

    X = rng.standard_normal((1000, d)) @ L.T
    # Static baseline plateau on sensor 6 from t=50..1000
    X[50:, 6] += 0.80
    # Subtle sub-slack correlated opposing drift (+0.15 / -0.15 marginal -> ~0.75 whitened/frame,
    # invisible to marginal O(d) Stage 1 and marginal silent-patrol ranking!)
    X[520:600, 0] += 0.15
    X[520:600, 1] -= 0.15

    res_c = ts.score_series(X, wakeup_mode='C_ewma_plus_frozen_accum')
    res_e = ts.score_series(X, wakeup_mode='E_adaptive_allocator')

    # Exact common-mode shift invariance (+7.5 * 1_d) preserved in Mode E
    res_e_cm = ts.score_series(X + 7.5, wakeup_mode='E_adaptive_allocator')
    assert np.max(np.abs(res_e_cm.ratio - res_e.ratio)) < 1e-11
    assert np.allclose(res_c.frozen_cumulative_ledger, res_e.frozen_cumulative_ledger)

    # Honest O(d^2) compute accounting: frame Stage 2 + 1/16 coarse whitened scout < 0.30
    assert res_e.coarse_scout_od2_fraction == pytest.approx(np.ceil(1000 / 16) / 1000, abs=1e-3)
    assert res_e.equivalent_od2_compute_fraction == pytest.approx(
        res_e.stage2_active_fraction + res_e.coarse_scout_od2_fraction, abs=1e-4
    )
    assert res_e.equivalent_od2_compute_fraction < 0.30
    # Mode E recovers the subtle correlated drift at [520..600] without extra budget!
    assert not bool(np.any(res_c.stage2_flagged[520:600]))
    assert bool(np.any(res_e.stage2_flagged[520:600]))


def test_budget_capture_curve_mode_e_is_monotone_and_dominates_mode_d_at_low_budget():
    rng = np.random.default_rng(109)
    d = 30
    cov = np.eye(d, dtype=np.float64) * 1.4
    for p in range(0, 8, 2):
        cov[p, p] = cov[p + 1, p + 1] = 1.6
        cov[p, p + 1] = cov[p + 1, p] = 1.6 * 0.965
    L = np.linalg.cholesky(cov)
    moments = RegimeMoments.from_means_covs(np.zeros((1, d)), cov[None, :, :])

    def sim_ar_block(n_len: int) -> np.ndarray:
        phi = 0.72
        sc = np.sqrt(1.0 - phi * phi)
        eps = rng.standard_normal((n_len, d)) @ L.T
        out = np.empty((n_len, d), dtype=np.float64)
        z = rng.standard_normal(d) @ L.T
        for t in range(n_len):
            z = phi * z + sc * eps[t]
            out[t] = z
        return out

    refs = [sim_ar_block(1200) for _ in range(5)]
    ts = TwoStageOrthoCUSUM().fit(refs, moments=moments)

    X = sim_ar_block(3600)
    X[50:, 12] += 0.80
    episodes = [
        (320, 380),
        (720, 780),
        (1120, 1180),
        (1520, 1580),
        (1920, 1980),
        (2320, 2380),
        (2720, 2780),
        (3120, 3180),
    ]
    for idx, (a, b) in enumerate(episodes):
        c0 = 2 * (idx % 4)
        ramp = np.linspace(0.08, 0.22, b - a + 1)
        X[a : b + 1, c0] += ramp
        X[a : b + 1, c0 + 1] -= ramp

    budgets = (0.0, 0.03, 0.08, 0.15, 0.30)
    curve_d = compute_budget_capture_curve(
        ts, X, episodes, budgets=budgets, allocator_mode='D_budgeted_audit'
    )
    curve_e = compute_budget_capture_curve(
        ts, X, episodes, budgets=budgets, allocator_mode='E_adaptive_allocator'
    )

    caps_e = [pt['total_two_stage_capture'] for pt in curve_e]
    assert caps_e == sorted(caps_e)
    # At low extra budget (0.03), Mode E's whitened scout captures strictly more than Mode D
    assert curve_e[1]['total_two_stage_capture'] > curve_d[1]['total_two_stage_capture']


def test_v51_extra_silent_audit_is_bounded_lookback_and_zero_horizon_prefix_consistent():
    """V5.1 F1 fix: extra silent-audit budget is 100% online-causal (both lookback & zero-horizon RT)."""
    rng = np.random.default_rng(20261207)
    d, n = 20, 1000
    cov = np.eye(d, dtype=np.float64)
    cov[0, 1] = cov[1, 0] = 0.96
    L = np.linalg.cholesky(cov)
    moments = RegimeMoments.from_means_covs(np.zeros((1, d)), cov[None, :, :])
    refs = [rng.standard_normal((800, d)) @ L.T for _ in range(6)]
    ts = TwoStageOrthoCUSUM().fit(refs, moments=moments)

    X = rng.standard_normal((n, d)) @ L.T
    X[50:, 6] += 0.80
    X[520:600, 0] += 0.15
    X[520:600, 1] -= 0.15
    X[800:830, 2] += 3.0  # loud later shock (T=790 slices inside its 20-frame warmup radius!)

    retro_fields = (
        'stage1_ratio',
        'stage2_ratio',
        'ratio',
        'flagged',
        'stage2_flagged',
        'stage2_evaluated_mask',
        'frozen_cumulative_ledger',
        'audit_only_evaluated_mask',
    )
    rt_fields = (
        'stage1_ratio',
        'realtime_stage2_ratio',
        'realtime_ratio',
        'realtime_flagged',
        'realtime_stage2_flagged',
        'realtime_audit_flagged',
        'frozen_cumulative_ledger',
    )
    cuts = (103, 300, 500, 535, 650, 700, 790, 900)
    configs = (
        ('D_budgeted_audit', 0.05),
        ('D_budgeted_audit', 0.15),
        ('E_adaptive_allocator', 0.0),
        ('E_adaptive_allocator', 0.02),
        ('E_adaptive_allocator', 0.05),
    )
    horizon = ts.cooldown_frames + ts.warmup_frames + ts.scout_block_frames + 1

    for wm, extra in configs:
        full = ts.score_series(X, wakeup_mode=wm, extra_silent_audit_budget=extra)
        for T in cuts:
            pre = ts.score_series(X[:T], wakeup_mode=wm, extra_silent_audit_budget=extra)
            cut = max(0, T - horizon)
            for f in retro_fields:
                a = np.asarray(getattr(pre, f))[:cut]
                b = np.asarray(getattr(full, f))[:cut]
                if a.dtype == bool:
                    assert np.array_equal(a, b), f'retro mismatch on {wm}@{extra} T={T} {f}'
                else:
                    assert np.allclose(a, b, rtol=1e-9, atol=1e-9), f'retro mismatch {wm}@{extra} T={T} {f}'
            # Zero-horizon (`horizon = 0`, all T frames 0..T-1!) exact invariance for real-time stream
            for f in rt_fields:
                a_rt = np.asarray(getattr(pre, f))
                b_rt = np.asarray(getattr(full, f))[:T]
                if a_rt.dtype == bool:
                    assert np.array_equal(a_rt, b_rt), f'RT zero-horizon mismatch {wm}@{extra} T={T} {f}'
                else:
                    assert np.allclose(
                        a_rt, b_rt, rtol=1e-9, atol=1e-9
                    ), f'RT zero-horizon mismatch {wm}@{extra} T={T} {f}'


def test_v51_sequential_token_bucket_obeys_budget_across_unknown_stream_lengths():
    """V5.1 extra silent-audit budget never exceeds `rate * T` at any stream length `T`."""
    rng = np.random.default_rng(131)
    d = 16
    moments = RegimeMoments.from_means_covs(np.zeros((1, d)), np.eye(d)[None, :, :])
    refs = [rng.standard_normal((700, d)) for _ in range(4)]
    ts = TwoStageOrthoCUSUM().fit(refs, moments=moments)

    X_full = rng.standard_normal((2400, d))
    X_full[600:630, 2] += 5.0

    for wm in ('D_budgeted_audit', 'E_adaptive_allocator'):
        for n_len in (400, 1000, 1800, 2400):
            X_sub = X_full[:n_len]
            prev_audit_frac = -1.0
            for ex_b in (0.0, 0.02, 0.05, 0.20):
                r = ts.score_series(
                    X_sub, wakeup_mode=wm, extra_silent_audit_budget=ex_b
                )
                extra_used = int(r.extra_audit_evaluated_mask.sum())
                max_allowed = int(np.floor(ex_b * n_len + 1e-9))
                assert extra_used <= max_allowed, (
                    f'{wm}@{ex_b} n={n_len} overspent extra tokens: {extra_used} > {max_allowed}'
                )
                assert r.equivalent_od2_compute_fraction == pytest.approx(
                    r.stage2_active_fraction + r.coarse_scout_od2_fraction, abs=1e-9
                )
                aud_frac = float(r.audit_only_evaluated_mask.mean())
                assert aud_frac >= prev_audit_frac - 1e-12
                prev_audit_frac = aud_frac


def test_v51_separates_past_interval_reanalysis_from_realtime_notification_latency():
    """V5.1 distinguishes historical lookback re-analysis from actual real-time causal delay."""
    rng = np.random.default_rng(137)
    d = 18
    cov = np.eye(d, dtype=np.float64)
    cov[0, 1] = cov[1, 0] = 0.96
    L = np.linalg.cholesky(cov)
    moments = RegimeMoments.from_means_covs(np.zeros((1, d)), cov[None, :, :])
    refs = [rng.standard_normal((800, d)) @ L.T for _ in range(5)]
    ts = TwoStageOrthoCUSUM(percentile=99.8, trim_fraction=0.0).fit(refs, moments=moments)

    X = rng.standard_normal((900, d)) @ L.T
    # Episode 0 (t=300..379): Stage-1-blind sub-slack correlated drift (+0.14 / -0.14)
    X[300:380, 0] += 0.14
    X[300:380, 1] -= 0.14
    # Episode 1 (t=650..679): acute shock (+3.6 sigma on sensor 3)
    X[650:680, 3] += 3.6

    res = ts.score_series(X, wakeup_mode='E_adaptive_allocator', extra_silent_audit_budget=0.02)
    # Stage 1 misses the sub-slack correlated drift completely
    assert not bool(np.any(res.stage1_ratio[300:380] >= 1.0))

    lat = measure_episode_notification_latency(
        res, [(300, 379), (650, 679)], use_stage2_only=True
    )
    assert lat['realtime_with_block_flush_capture'] == 2
    assert lat['retrospective_localized_capture'] == 2

    ep_drift, ep_shock = lat['per_episode']
    # Real-time notification can ONLY fire after causal block/wakeup accumulation (> 0 delay)
    assert ep_drift['realtime_delay_with_flush'] > 0
    assert ep_shock['realtime_delay_with_flush'] > 0
    # Real-time notification never precedes retrospective localization (gap >= 0 always,
    # strictly > 0 on block-flushed silent drift where past block frames were re-analyzed!)
    assert ep_drift['lookback_localization_gap_frames'] > 0
    assert ep_shock['lookback_localization_gap_frames'] >= 0
    assert bool(np.any(res.retrospective_reanalyzed_mask[300:380]))


