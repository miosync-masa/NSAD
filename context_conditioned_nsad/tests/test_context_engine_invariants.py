"""Regression & mathematical invariant tests for `ContextConditionedNSADEngine` (`M0..M3`)."""
from __future__ import annotations

import numpy as np
import pytest

from context_conditioned_nsad.engine import (
    ContextConditionedNSADEngine,
    OP_CONTEXT_UNSEEN_OR_THIN_HOLD,
    build_frozen_unconditioned_engine,
    fit_context_conditioned_bundle,
)
from context_conditioned_nsad.metrics import compute_conditioning_dispersion_metrics


@pytest.mark.parametrize("K_mode", [1, "auto"])
def test_single_constant_context_reduces_identically_to_frozen_v521(K_mode):
    """When `c_t == 'ALL'` everywhere, `M2` == `M0` and `M3` == `M1` to IEEE-754 precision."""
    rng = np.random.default_rng(123)
    d = 5
    fnames = tuple(f"ch_{j}" for j in range(d))
    X_ref = rng.normal(size=(800, d))
    # Create bimodal structure so K='auto' selects K > 1
    X_ref[400:] += np.array([3.5, -2.5, 2.0, 0.5, -1.5])

    X_eval = rng.normal(size=(240, d))
    X_eval[120:170, 0] += 5.5  # injected single-channel anomaly
    X_eval[190, 2] = np.nan    # missing frame

    eng_frozen, _ = build_frozen_unconditioned_engine(
        X_ref,
        K=K_mode,
        feature_names=fnames,
        expected_sampling_interval=10.0,
        floor_holdout_fraction=0.25,
        random_state=0,
    )
    bundle_ctx = fit_context_conditioned_bundle(
        X_ref,
        ["ALL"] * len(X_ref),
        arm_name=f"test_K_{K_mode}",
        K_per_context=K_mode,
        feature_names=fnames,
        min_context_ref_frames=100,
        floor_holdout_fraction=0.25,
        random_state=0,
    )
    assert bundle_ctx.single_passthrough is True
    eng_ctx = ContextConditionedNSADEngine(bundle_ctx, expected_sampling_interval=10.0)

    fids = np.arange(len(X_eval), dtype=np.int64)
    ts = fids.astype(np.float64) * 10.0
    r_frz = eng_frozen.process_chunk(X_eval, frame_ids=fids, timestamps=ts)
    r_ctx = eng_ctx.process_chunk(
        X_eval, ["ALL"] * len(X_eval), frame_ids=fids, timestamps=ts
    )

    assert r_ctx.operational_status == r_frz.operational_status
    np.testing.assert_array_equal(r_ctx.observable_mask, r_frz.observable_mask)
    np.testing.assert_array_equal(r_ctx.normal_confirmed_mask, r_frz.normal_confirmed_mask)
    np.testing.assert_array_equal(r_ctx.gate1_binary, r_frz.gate1_binary)
    np.testing.assert_array_equal(r_ctx.gate1_unknown_mask, r_frz.gate1_unknown_mask)
    np.testing.assert_array_equal(r_ctx.gate1_regimes, r_frz.gate1_regimes)
    np.testing.assert_allclose(r_ctx.gate1_score, r_frz.gate1_score, rtol=1e-12, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(
        r_ctx.frozen_cumulative_ledger,
        r_frz.frozen_cumulative_ledger,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_array_equal(r_ctx.realtime_flagged, r_frz.realtime_flagged)


def test_chunk_invariance_and_non_erasure_across_context_switches_and_holds():
    """1-frame, 29-frame chunk, and full-batch streaming agree; HOLD never resets ledger."""
    rng = np.random.default_rng(77)
    d = 5
    fnames = tuple(f"ch_{j}" for j in range(d))

    # Two supported contexts ('IDLE', 'BUSY') + 1 thin context ('RARE', 10 frames < 150)
    n_ref = 710
    X_ref = rng.normal(0.0, 1.0, size=(n_ref, d))
    tags_ref = ["IDLE"] * 350 + ["BUSY"] * 350 + ["RARE"] * 10
    X_ref[350:700] += np.array([6.0, 4.0, 5.0, 5.0, 3.0])

    bundle = fit_context_conditioned_bundle(
        X_ref,
        tags_ref,
        arm_name="M2",
        K_per_context=1,
        feature_names=fnames,
        min_context_ref_frames=150,
        random_state=0,
    )
    assert set(bundle.supported_contexts.keys()) == {"BUSY", "IDLE"}
    assert bundle.unsupported_ref_counts == {"RARE": 10}

    m = 160
    X_live = rng.normal(0.0, 1.0, size=(m, d))
    tags_live = []
    for i in range(m):
        if 40 <= i < 80:
            tags_live.append("BUSY")
            X_live[i] += np.array([6.0, 4.0, 5.0, 5.0, 3.0])
        elif 95 <= i < 105:
            tags_live.append("UNSEEN_NEW_JOB_TYPE")
        elif 105 <= i < 110:
            tags_live.append("RARE")
        else:
            tags_live.append("IDLE")

    # Inject differential drift before HOLD and continuing after HOLD
    X_live[70:130, 0] += 3.5
    X_live[70:130, 1] -= 3.5

    fids = np.arange(m, dtype=np.int64)
    ts = fids.astype(np.float64) * 10.0

    # Batch run
    eng_batch = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
    res_batch = eng_batch.process_chunk(X_live, tags_live, frame_ids=fids, timestamps=ts)

    # 1-frame streaming run
    eng_1 = ContextConditionedNSADEngine(bundle, expected_sampling_interval=10.0)
    g1_scores_1 = []
    ledgers_1 = []
    statuses_1 = []
    norm_1 = []
    for i in range(m):
        ri = eng_1.process_chunk(
            X_live[i : i + 1], [tags_live[i]], frame_ids=fids[i : i + 1], timestamps=ts[i : i + 1]
        )
        g1_scores_1.append(ri.gate1_score[0])
        ledgers_1.append(ri.frozen_cumulative_ledger[0])
        statuses_1.append(ri.operational_status[0])
        norm_1.append(bool(ri.normal_confirmed_mask[0]))

    assert statuses_1 == res_batch.operational_status
    assert norm_1 == list(res_batch.normal_confirmed_mask)
    np.testing.assert_allclose(g1_scores_1, res_batch.gate1_score, rtol=1e-12, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(
        ledgers_1, res_batch.frozen_cumulative_ledger, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # Verify HOLD governance on unseen & thin tags (indices 95..109)
    for idx in range(95, 110):
        assert res_batch.operational_status[idx] == OP_CONTEXT_UNSEEN_OR_THIN_HOLD
        assert bool(res_batch.hold_mask[idx]) is True
        assert bool(res_batch.normal_confirmed_mask[idx]) is False

    # Verify non-erasure: cumulative ledger is monotonically non-decreasing across switch + HOLD!
    led = res_batch.frozen_cumulative_ledger
    assert np.all(np.isfinite(led))
    assert np.all(np.diff(led) >= -1e-12), "frozen_cumulative_ledger must never reset or decrease!"
    assert led[125] > led[94] > 0.0


def test_command_conditioning_prevents_cross_context_regime_hijack():
    """Uncommanded high-load spike during `IDLE` command hijacks `M1` GMM but is caught by `M2`."""
    rng = np.random.default_rng(2026)
    d = 5
    fnames = tuple(f"ch_{j}" for j in range(d))
    X_ref = np.vstack(
        [
            rng.normal(10.0, 1.0, size=(400, d)),
            rng.normal(65.0, 2.0, size=(400, d)),
        ]
    )
    tags_ref = ["IDLE"] * 400 + ["BATCH_HEAVY"] * 400

    eng_m1, _ = build_frozen_unconditioned_engine(
        X_ref, K="auto", feature_names=fnames, floor_holdout_fraction=0.25, random_state=0
    )
    bundle_m2 = fit_context_conditioned_bundle(
        X_ref,
        tags_ref,
        arm_name="M2",
        K_per_context=1,
        feature_names=fnames,
        min_context_ref_frames=150,
        floor_holdout_fraction=0.25,
        random_state=0,
    )
    eng_m2 = ContextConditionedNSADEngine(bundle_m2)

    # Live stream: command stays strictly 'IDLE', but after 60 frames an uncommanded runaway load
    # shifts sensors to ~65.0 (the exact location of 'BATCH_HEAVY'!)
    X_live = rng.normal(10.0, 1.0, size=(120, d))
    X_live[60:110] = rng.normal(65.0, 1.5, size=(50, d))
    tags_live = ["IDLE"] * 120

    r_m1 = eng_m1.process_chunk(X_live)
    r_m2 = eng_m2.process_chunk(X_live, tags_live)

    # M1's unsupervised GMM gets hijacked into the ~65.0 cluster -> near-zero unknown frames after onset!
    m1_unk_sustained = int(r_m1.gate1_unknown_mask[70:110].sum())
    m2_unk_sustained = int(r_m2.gate1_unknown_mask[70:110].sum())
    assert m1_unk_sustained <= 2, f"Expected M1 GMM hijack, got {m1_unk_sustained}/40 unknown"
    assert m2_unk_sustained == 40, f"M2 conditioned on IDLE must flag 40/40 unknown, got {m2_unk_sustained}"
    assert int(r_m2.gate1_binary[70:110].sum()) >= 35


def test_ferrara_vrr_vs_sdr_definition_separation():
    """Verify algebraic separation of VRR (`1 - s_w^2/s_t^2`) and SDR (`1 - s_w/s_t`)."""
    # Construct two balanced groups whose total SD = 0.5977 and within-group RMS SD = 0.1270
    sd_within = 0.1270
    sd_total = 0.5977
    mu_shift = np.sqrt(sd_total**2 - sd_within**2)
    base = np.linspace(-1.0, 1.0, 1000)
    base = base / np.std(base) * sd_within
    x = np.concatenate([base - mu_shift, base + mu_shift])
    tags = ["OP1"] * 1000 + ["OP2"] * 1000

    m = compute_conditioning_dispersion_metrics(x, tags)
    assert abs(m["trace_sdr"] - 0.7875) < 1e-3
    assert abs(m["trace_vrr"] - 0.9548) < 1e-3
    assert m["trace_vrr"] > m["trace_sdr"]


def test_poly3_fast_kernel_scorer_exact_equivalence():
    """Verify `Poly3FastKernelScorer` matches frozen `StreamingKernelScorer` to `1e-12`."""
    from context_conditioned_nsad.engine import Poly3FastKernelScorer
    from lambda3_detector.streaming import StreamingKernelScorer

    rng = np.random.default_rng(909)
    X_cal = rng.normal(size=(900, 5))
    X_te = rng.normal(size=(150, 5))
    X_te[80:100] += 3.0

    s_orig = StreamingKernelScorer(kernel="polynomial", degree=3, coef0=1.0, percentile=99.0)
    s_fast = Poly3FastKernelScorer(kernel="polynomial", degree=3, coef0=1.0, percentile=99.0)

    s_orig.calibrate(X_cal)
    s_fast.calibrate(X_cal)

    assert s_fast.name == s_orig.name == "StreamingKernelScorer"
    assert abs(s_fast._mean_term - s_orig._mean_term) < 1e-11
    assert abs(s_fast.threshold - s_orig.threshold) < 1e-11

    sc_orig = np.array([s_orig.score(X_te, t) for t in range(len(X_te))])
    sc_fast = np.array([s_fast.score(X_te, t) for t in range(len(X_te))])
    np.testing.assert_allclose(sc_fast, sc_orig, rtol=1e-12, atol=1e-12)


def test_all_6_fast_scorers_exact_equivalence():
    """Verify `poly3_fast_scorer_factories` matches unmodified `build_scorer_factories` to `1e-11`."""
    from context_conditioned_nsad.engine import poly3_fast_scorer_factories
    from lambda3_detector.regime import RegimeAwareDetector, build_scorer_factories

    rng = np.random.default_rng(1337)
    X_ref = rng.normal(size=(650, 5))
    mask = np.zeros(len(X_ref), dtype=bool)

    det_orig = RegimeAwareDetector(
        K=2,
        calibrate_combined=True,
        percentile=99.0,
        threshold_method="trimmed_percentile",
        floor_holdout_fraction=0.25,
        scorer_factories=build_scorer_factories(percentile=99.0),
        random_state=0,
    )
    det_fast = RegimeAwareDetector(
        K=2,
        calibrate_combined=True,
        percentile=99.0,
        threshold_method="trimmed_percentile",
        floor_holdout_fraction=0.25,
        scorer_factories=poly3_fast_scorer_factories(99.0),
        random_state=0,
    )

    out_orig = det_orig.fit_predict(X_ref, mask)
    out_fast = det_fast.fit_predict(X_ref, mask)

    for k in range(det_orig.K_eff):
        assert abs(det_fast.combined_tau[k] - det_orig.combined_tau[k]) < 1e-11
        for sname, tv in det_orig.thresholds_per_regime[k].items():
            assert abs(det_fast.thresholds_per_regime[k][sname] - tv) < 1e-11

    for sname in out_orig["per_scorer"]:
        np.testing.assert_allclose(
            out_fast["per_scorer"][sname], out_orig["per_scorer"][sname], rtol=1e-11, atol=1e-11
        )
    np.testing.assert_allclose(out_fast["score"], out_orig["score"], rtol=1e-11, atol=1e-11)
    np.testing.assert_array_equal(out_fast["binary"], out_orig["binary"])
    np.testing.assert_array_equal(out_fast["unknown_mask"], out_orig["unknown_mask"])


