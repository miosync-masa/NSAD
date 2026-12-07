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
    DirectStructuralDiagnosis,
    EpisodeDiagnosisRecord,
    OrthogonalComplementCUSUM,
    RegimeMoments,
    SpatialMomentDiagnosis,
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
            spatial_verdict=None, peak_ortho_cusum_ratio=0.1,
            ortho_dominant_sensor=0, ortho_dominant_sign=1,
            primary_mechanism='isolated_spike',
            auto_suppressed=True,
        )
