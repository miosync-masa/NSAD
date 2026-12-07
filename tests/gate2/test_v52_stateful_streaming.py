"""Comprehensive verification suite for NSAD V5.2 Full Stateful Streaming Engine.

Verifies all four V5.2 engineering mandates against the Frozen V5.1 batch baseline
(`ortho_cusum.py` SHA256 prefix `73502639a52be83b`, 0 bytes modified on frozen modules):

  1. Full Stateful Operation across Chunk Boundaries (`1`-frame, fixed, random chunks):
     - Gate 1 observation state (`StatefulGate1Engine` vs `BlockNSAD.predict`)
     - Per-regime causal ring buffers (`CausalRegimeRingBuffer`)
     - Stage-1, Stage-2, wakeup, and multi-block sub-slack CUSUM states
     - Coupled base & extra silent-audit token buckets + anchored ECDF priority history
     - Partial in-progress scout block accumulators (`0 .. L - 1` frames)
     - Incremental open-episode accumulators, settlement queue, and hold/ticket state
     - Bounded 128-frame Stage-2 retrospective lookback history
  2. Equivalence & Strict Causality:
     - Targeted chunk splits mid-scout-block (`ブロック途中`), mid-anomaly (`異常発生中`),
       mid-regime-transition (`レジーム遷移中`), and mid-notification-hold (`通知保留中`)
     - Counterfactual future-invariance (zero dependence on future frames)
  3. Industrial Plant Operational Governance (`観測不能 != 正常`):
     - Missing values (`NaN`/`Inf`/dim mismatch), communication loss (`通信途絶`),
       duplicate inputs (`重複入力`), out-of-order inputs (`順序逆転`), and insufficient
       reference (`参照不足` / `HOLD`) return explicit operational states and NEVER set
       `normal_confirmed_mask = True` or poison internal state.
  4. State Persistence & True OS Process Restart (`subprocess`):
     - SHA256-verified checkpoint save/restore across independent Python processes
       produces bit-identical (`0.0` ULP) continuation.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import pathlib
import pickle
import subprocess
import sys
from typing import List, Sequence, Tuple

import numpy as np
import pytest

from lambda3_detector.gate2 import (
    NSADStreamingEngine,
    OP_COMM_LOSS_GAP,
    OP_OBSERVED_ALARM,
    OP_OBSERVED_NORMAL,
    OP_OBSERVED_UNKNOWN_REGIME,
    OP_REFERENCE_INSUFFICIENT_HOLD,
    OP_REJECTED_DUPLICATE,
    OP_REJECTED_OUT_OF_ORDER,
    OP_UNOBSERVABLE_MISSING,
    RegimeMoments,
    SpatialMomentDiagnosis,
    StatefulGate1Engine,
    StatefulTwoStageCUSUM,
    TwoStageOrthoCUSUM,
    WAKEUP_MODES,
    diagnose_episodes,
    simulate_episode_management,
)
from lambda3_detector.gate2.episode_triage import (
    ACTION_HOLD_RESOLVED_ECHO,
    ACTION_HOLD_RESOLVED_SPIKE,
)
from tests.smd.phase2a.block_nsad import BlockNSAD

PINNED_V51_ORTHO_DIGEST = '73502639a52be83b'


# ---------------------------------------------------------------------------
# Fixtures & Helpers
# ---------------------------------------------------------------------------
@pytest.fixture(scope='module')
def fitted_two_regime_world():
    """Deterministic 2-regime 12D synthetic plant world with fitted Frozen Gate 1 & Gate 2."""
    rng = np.random.default_rng(20261207)
    d = 12
    mu0 = np.zeros(d, dtype=np.float64)
    mu1 = np.linspace(-1.9, 1.9, d, dtype=np.float64)
    cov0 = np.eye(d, dtype=np.float64) * 0.85 + 0.15
    cov1 = np.eye(d, dtype=np.float64) * 1.10 + 0.12

    train_blocks = [
        rng.multivariate_normal(mu0 if i % 2 == 0 else mu1, cov0 if i % 2 == 0 else cov1, size=360)
        for i in range(4)
    ]
    X_train = np.vstack(train_blocks)

    g1 = BlockNSAD().fit(X_train)
    det = g1.det
    Z_tr = (X_train - det.clean_mu) / det.clean_sd
    tr_regs = det.gmm.predict(Z_tr).astype(np.int32)

    moments = RegimeMoments.from_means_covs(
        det.gmm.means_, det.gmm.covariances_, det.gmm.weights_, reg_lambda=1e-3
    )
    sp = SpatialMomentDiagnosis(
        moments=moments,
        min_reference_windows=30,
        z_threshold=4.0,
        estimator_mode='E_regime_ring_multiresolution',
        base_window_size=32,
        long_window_size=64,
        ring_saddle_frames=2,
    ).fit([Z_tr], reference_regimes=[tr_regs])

    ts = TwoStageOrthoCUSUM(
        wakeup_mode='E_adaptive_allocator',
        extra_silent_audit_budget=0.04,
    ).fit([Z_tr], moments=moments, reference_regimes=[tr_regs])

    # Non-multiple-of-16 test series (N = 523) containing:
    # - isolated 1-frame spike at t=70
    # - regime transition 0 -> 1 at t=140 (transition echo)
    # - zero-sum differential drift on [190..255] (Gate 1 mean=0 blind spot, Gate 2 active)
    # - regime transition 1 -> 0 at t=310
    # - multi-channel shift + coupling anomaly on [370..430]
    X_test = np.vstack(
        [
            rng.multivariate_normal(mu0, cov0, size=140),
            rng.multivariate_normal(mu1, cov1, size=170),
            rng.multivariate_normal(mu0, cov0, size=213),
        ]
    )
    X_test[70, 0] += 7.5
    X_test[190:255, 0] += 2.1
    X_test[190:255, 1] -= 2.1
    X_test[370:430, :4] += 3.4

    return {
        'd': d,
        'mu0': mu0,
        'mu1': mu1,
        'cov0': cov0,
        'cov1': cov1,
        'X_train': X_train,
        'Z_tr': Z_tr,
        'tr_regs': tr_regs,
        'g1': g1,
        'moments': moments,
        'sp': sp,
        'ts': ts,
        'X_test': X_test,
    }


def _make_splits(n: int, spec: object) -> List[Tuple[int, int]]:
    if spec == '1frame':
        return [(i, i + 1) for i in range(n)]
    if isinstance(spec, int):
        return [(i, min(n, i + spec)) for i in range(0, n, spec)]
    if isinstance(spec, str) and spec.startswith('random_'):
        seed = int(spec.split('_')[1])
        rng = np.random.default_rng(seed)
        out: List[Tuple[int, int]] = []
        pos = 0
        while pos < n:
            step = int(rng.integers(1, 37))
            out.append((pos, min(n, pos + step)))
            pos += step
        return out
    raise ValueError(f'Unknown split spec: {spec!r}')


# ---------------------------------------------------------------------------
# 1. Frozen V5.1 Baseline Integrity Guard
# ---------------------------------------------------------------------------
def test_frozen_v51_ortho_cusum_digest_is_untouched():
    ortho_path = (
        pathlib.Path(__file__).resolve().parents[2]
        / 'lambda3_detector'
        / 'gate2'
        / 'ortho_cusum.py'
    )
    digest = hashlib.sha256(ortho_path.read_bytes()).hexdigest()
    assert digest[:16] == PINNED_V51_ORTHO_DIGEST


# ---------------------------------------------------------------------------
# 2. StatefulGate1Engine vs Frozen BlockNSAD.predict
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('chunk_spec', ['1frame', 7, 16, 64, 'random_42'])
@pytest.mark.parametrize('use_lookback', [True, False])
def test_stateful_gate1_matches_frozen_batch_across_chunk_boundaries(
    fitted_two_regime_world, chunk_spec, use_lookback
):
    g1 = fitted_two_regime_world['g1']
    X_test = fitted_two_regime_world['X_test']

    batch = g1.predict(X_test, lookback=(1000 if use_lookback else 0))
    lb_norm = None if use_lookback else np.empty((0, fitted_two_regime_world['d']))
    s_g1 = StatefulGate1Engine(g1, lookback_norm=lb_norm)

    parts = [s_g1.process_chunk(X_test[a:b]) for a, b in _make_splits(len(X_test), chunk_spec)]
    score = np.concatenate([p['score'] for p in parts])
    binary = np.concatenate([p['binary'] for p in parts])
    unk = np.concatenate([p['unknown_mask'] for p in parts])
    regs = np.concatenate([p['regimes'] for p in parts])
    margin = np.concatenate([p['severity_margin'] for p in parts])

    assert np.allclose(score, batch['score'], rtol=0.0, atol=1e-11)
    assert np.array_equal(binary, batch['binary'])
    assert np.array_equal(unk, batch['unknown_mask'])
    assert np.array_equal(regs, batch['regimes'])
    assert np.allclose(margin, batch['severity_margin'], rtol=0.0, atol=1e-11)
    for sn in s_g1.scorer_names:
        ps_cat = np.concatenate([p['per_scorer'][sn] for p in parts])
        assert np.allclose(ps_cat, batch['per_scorer'][sn], rtol=0.0, atol=1e-11), sn


# ---------------------------------------------------------------------------
# 3. StatefulTwoStageCUSUM vs Frozen TwoStageOrthoCUSUM.score_series
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('mode', WAKEUP_MODES)
@pytest.mark.parametrize('chunk_spec', ['1frame', 7, 16, 'random_17'])
def test_stateful_cusum_matches_v51_batch_across_all_wakeup_modes(
    fitted_two_regime_world, mode, chunk_spec
):
    ts = fitted_two_regime_world['ts']
    Z_tr = fitted_two_regime_world['Z_tr']
    tr_regs = fitted_two_regime_world['tr_regs']
    g1 = fitted_two_regime_world['g1']
    X_test = fitted_two_regime_world['X_test']
    Z_te = (X_test - g1.det.clean_mu) / g1.det.clean_sd

    regimes = fitted_two_regime_world['moments'].assign_regimes(Z_te)
    extra = 0.03 if mode in ('D_budgeted_audit', 'E_adaptive_allocator') else 0.0

    batch = ts.score_series(
        Z_te,
        regimes=regimes,
        lookback_prefix=Z_tr[-48:],
        lookback_regimes=tr_regs[-48:],
        wakeup_mode=mode,
        extra_silent_audit_budget=extra,
    )

    stream = StatefulTwoStageCUSUM(
        ts,
        wakeup_mode=mode,
        extra_silent_audit_budget=extra,
        lookback_prefix=Z_tr[-48:],
        lookback_regimes=tr_regs[-48:],
    )
    outs = [
        stream.process_chunk(Z_te[a:b], regimes=regimes[a:b])
        for a, b in _make_splits(len(Z_te), chunk_spec)
    ]
    stream.flush_partial_block()

    s1 = np.concatenate([o.stage1_ratio for o in outs])
    rt_s2 = np.concatenate([o.realtime_stage2_ratio for o in outs])
    rt_comb = np.concatenate([o.realtime_ratio for o in outs])
    rt_flg = np.concatenate([o.realtime_flagged for o in outs])
    rt_s2_flg = np.concatenate([o.realtime_stage2_flagged for o in outs])
    rt_aud_flg = np.concatenate([o.realtime_audit_flagged for o in outs])
    ledger = np.concatenate([o.frozen_cumulative_ledger for o in outs])

    assert np.allclose(s1, batch.stage1_ratio, rtol=0.0, atol=1e-12)
    assert np.allclose(rt_s2, batch.realtime_stage2_ratio, rtol=0.0, atol=1e-12)
    assert np.allclose(rt_comb, batch.realtime_ratio, rtol=0.0, atol=1e-12)
    assert np.array_equal(rt_flg, batch.realtime_flagged)
    assert np.array_equal(rt_s2_flg, batch.realtime_stage2_flagged)
    assert np.array_equal(rt_aud_flg, batch.realtime_audit_flagged)
    assert np.allclose(ledger, batch.frozen_cumulative_ledger, rtol=0.0, atol=1e-11)
    assert abs(stream.cumulative_stage2_active_fraction - batch.stage2_active_fraction) < 1e-12
    assert (
        abs(
            stream.cumulative_extra_audit_fraction
            - float(batch.extra_audit_evaluated_mask.mean())
        )
        < 1e-12
    )


@pytest.mark.parametrize('extra_budget', [0.0, 0.02, 0.05])
def test_stateful_cusum_prefix_extra_audit_budget_compliance(
    fitted_two_regime_world, extra_budget
):
    ts = fitted_two_regime_world['ts']
    rng = np.random.default_rng(101 + int(extra_budget * 1000))
    X = rng.standard_normal((1600, fitted_two_regime_world['d']))
    X[500:620, 2] += 0.38
    X[500:620, 3] -= 0.38

    stream = StatefulTwoStageCUSUM(
        ts,
        wakeup_mode='E_adaptive_allocator',
        extra_silent_audit_budget=extra_budget,
    )
    # Feed non-16-aligned 11-frame chunks and verify budget bound at every chunk after warmup
    for a, b in _make_splits(len(X), 11):
        stream.process_chunk(X[a:b])
        if stream.cumulative_valid_frames >= 320:
            # Token bucket initial fill is at most 1.5 blocks (~24 frames -> <= 0.075 at T=320)
            max_allowed = extra_budget + (28.0 / float(stream.cumulative_valid_frames)) + 1e-9
            assert stream.cumulative_extra_audit_fraction <= max_allowed
    if extra_budget == 0.0:
        assert stream.cumulative_extra_audit_fraction == 0.0


# ---------------------------------------------------------------------------
# 4. Targeted Adversarial Boundary Splits (ブロック途中 / 異常発生中 / レジーム遷移中 / 通知保留中)
# ---------------------------------------------------------------------------
def test_adversarial_chunk_splits_mid_block_anomaly_transition_and_hold(
    fitted_two_regime_world,
):
    """Explicitly cut chunks right inside scout blocks, anomalies, regime transitions, and holds."""
    w = fitted_two_regime_world
    g1, ts, sp, X_test = w['g1'], w['ts'], w['sp'], w['X_test']
    Z_tr, tr_regs = w['Z_tr'], w['tr_regs']

    # Baseline 1: Frozen V5.1 batch oracle
    b_g1 = g1.predict(X_test)
    ep_in = dict(b_g1)
    ep_in['thresholds_per_regime'] = g1.det.thresholds_per_regime
    Z_te = (X_test - g1.det.clean_mu) / g1.det.clean_sd

    b_cu = ts.score_series(
        Z_te,
        regimes=b_g1['regimes'],
        lookback_prefix=Z_tr[-64:],
        lookback_regimes=tr_regs[-64:],
        unknown_mask=b_g1['unknown_mask'],
        nonfire_exclude_mask=(b_g1['binary'] > 0),
        extra_silent_audit_budget=0.04,
    )
    b_cu_rt = dataclasses.replace(b_cu, flagged=b_cu.realtime_flagged, ratio=b_cu.realtime_ratio)
    b_rt_recs = diagnose_episodes(
        Z_te, ep_in, sp, b_cu_rt, lookback_X=Z_tr[-512:], lookback_regimes=tr_regs[-512:]
    )
    b_rt_life = simulate_episode_management(
        b_rt_recs,
        ep_in,
        X_std=Z_te,
        spatial_diag=sp,
        policy_mode='online_causal',
        lookback_X=Z_tr[-512:],
        lookback_regimes=tr_regs[-512:],
    )
    b_ret_recs = diagnose_episodes(
        Z_te, ep_in, sp, b_cu, lookback_X=Z_tr[-512:], lookback_regimes=tr_regs[-512:]
    )
    b_ret_life = simulate_episode_management(
        b_ret_recs,
        ep_in,
        X_std=Z_te,
        spatial_diag=sp,
        policy_mode='online_causal',
        lookback_X=Z_tr[-512:],
        lookback_regimes=tr_regs[-512:],
    )

    # Craft surgical cut points hitting all 4 critical operational boundaries:
    # - Mid-spike-hold (`70, 71, 72, 73`)
    # - Mid-regime-transition & mid-echo-hold (`139, 140, 141, 142, 144, 147, 148, 149` & `309..319`)
    # - Mid-scout-block (`192+1, 192+5, 192+8, 192+13, 192+15, 208+3, 208+7`)
    # - Mid-active-anomaly (`195, 211, 227, 243, 371, 375, 389, 405, 419`)
    cut_points = sorted(
        set(
            [
                0,
                15,
                31,
                69,
                70,
                71,
                72,
                73,
                139,
                140,
                141,
                142,
                144,
                147,
                148,
                149,
                190,
                193,
                197,
                200,
                205,
                207,
                211,
                215,
                227,
                243,
                255,
                309,
                310,
                311,
                313,
                316,
                318,
                370,
                371,
                375,
                389,
                405,
                419,
                431,
                485,
                len(X_test),
            ]
        )
    )
    adversarial_splits = [(cut_points[i], cut_points[i + 1]) for i in range(len(cut_points) - 1)]

    for splits in (adversarial_splits, _make_splits(len(X_test), '1frame'), _make_splits(len(X_test), 'random_314')):
        eng = NSADStreamingEngine(
            g1,
            ts,
            sp,
            wakeup_mode='E_adaptive_allocator',
            extra_silent_audit_budget=0.04,
            cusum_lookback_X=Z_tr[-64:],
            cusum_lookback_regimes=tr_regs[-64:],
            ring_lookback_X=Z_tr[-512:],
            ring_lookback_regimes=tr_regs[-512:],
        )
        chunks = [eng.process_chunk(X_test[a:b]) for a, b in splits]
        fl = eng.flush()

        rt_flg = np.concatenate([c.realtime_flagged for c in chunks])
        rt_rat = np.concatenate([c.realtime_ratio for c in chunks])
        g1_bin = np.concatenate([c.gate1_binary for c in chunks])
        in_hold = np.concatenate([c.in_notification_hold_mask for c in chunks])

        assert np.array_equal(g1_bin, b_g1['binary'])
        assert np.array_equal(rt_flg, b_cu.realtime_flagged)
        assert np.allclose(rt_rat, b_cu.realtime_ratio, rtol=0.0, atol=1e-12)
        assert bool(np.any(in_hold)), 'Expected hold window mask to activate on spike/transition'

        rt_decs = [d for c in chunks for d in c.lifecycle_decisions] + fl['realtime_decisions']
        ret_decs = [d for c in chunks for d in c.retrospective_v51_decisions] + fl['retrospective_v51_decisions']

        assert [
            (d.start_frame, d.end_frame, d.primary_mechanism, d.action, d.emits_notification, d.notification_frame)
            for d in rt_decs
        ] == [
            (d.start_frame, d.end_frame, d.primary_mechanism, d.action, d.emits_notification, d.notification_frame)
            for d in b_rt_life['decisions']
        ]
        assert [
            (d.start_frame, d.end_frame, d.primary_mechanism, d.action, d.emits_notification, d.notification_frame)
            for d in ret_decs
        ] == [
            (d.start_frame, d.end_frame, d.primary_mechanism, d.action, d.emits_notification, d.notification_frame)
            for d in b_ret_life['decisions']
        ]

        # Confirm quiet hold resolution occurred on the isolated spike at t=70
        actions = {d.action for d in rt_decs}
        assert ACTION_HOLD_RESOLVED_SPIKE in actions or ACTION_HOLD_RESOLVED_ECHO in actions


# ---------------------------------------------------------------------------
# 5. Strict Counterfactual Future-Invariance (Zero Dependence on Future)
# ---------------------------------------------------------------------------
def test_streaming_engine_has_zero_dependence_on_future_frames(fitted_two_regime_world):
    w = fitted_two_regime_world
    g1, ts, sp = w['g1'], w['ts'], w['sp']
    Z_tr, tr_regs = w['Z_tr'], w['tr_regs']

    t_cut = 300
    prefix = w['X_test'][:t_cut].copy()
    rng = np.random.default_rng(909)
    d = w['d']

    futures = {
        'quiet_normal': rng.multivariate_normal(w['mu0'], w['cov0'], size=180),
        'violent_shock': rng.multivariate_normal(w['mu0'], w['cov0'], size=180) + 9.5,
        'differential_drift': np.column_stack(
            [
                np.full(180, 4.0),
                np.full(180, -4.0),
                rng.standard_normal((180, d - 2)),
            ]
        ),
        'missing_nan_storm': np.full((180, d), np.nan),
    }

    ref_prefix_score = None
    ref_prefix_rt_ratio = None
    ref_prefix_rt_flag = None
    ref_closed_decs = None

    for name, fut in futures.items():
        eng = NSADStreamingEngine(
            g1,
            ts,
            sp,
            cusum_lookback_X=Z_tr[-64:],
            cusum_lookback_regimes=tr_regs[-64:],
            ring_lookback_X=Z_tr[-256:],
            ring_lookback_regimes=tr_regs[-256:],
        )
        full_in = np.vstack([prefix, fut])
        chunks = [eng.process_chunk(full_in[a:b]) for a, b in _make_splits(len(full_in), 13)]
        fl = eng.flush()

        g1_sc = np.concatenate([c.gate1_score for c in chunks])[:t_cut]
        rt_rat = np.concatenate([c.realtime_ratio for c in chunks])[:t_cut]
        rt_flg = np.concatenate([c.realtime_flagged for c in chunks])[:t_cut]
        all_decs = [d for c in chunks for d in c.lifecycle_decisions] + fl['realtime_decisions']
        # Every episode whose post-close settlement window finished strictly before t_cut (`end < t_cut - 40`)
        closed_before_cut = [
            (d.start_frame, d.end_frame, d.action, d.emits_notification, d.notification_frame)
            for d in all_decs
            if d.end_frame < t_cut - 40
        ]

        if ref_prefix_score is None:
            ref_prefix_score = g1_sc
            ref_prefix_rt_ratio = rt_rat
            ref_prefix_rt_flag = rt_flg
            ref_closed_decs = closed_before_cut
        else:
            assert np.array_equal(g1_sc, ref_prefix_score), name
            assert np.array_equal(rt_rat, ref_prefix_rt_ratio), name
            assert np.array_equal(rt_flg, ref_prefix_rt_flag), name
            assert closed_before_cut == ref_closed_decs, name


# ---------------------------------------------------------------------------
# 6. Plant Operational Monitoring Semantics (観測不能を正常判定に変換しない)
# ---------------------------------------------------------------------------
def test_operational_missing_duplicate_out_of_order_and_comm_loss_never_report_normal(
    fitted_two_regime_world,
):
    w = fitted_two_regime_world
    eng = NSADStreamingEngine(
        w['g1'],
        w['ts'],
        w['sp'],
        cusum_lookback_X=w['Z_tr'][-64:],
        cusum_lookback_regimes=w['tr_regs'][-64:],
        expected_sampling_interval=1.0,
        comm_loss_gap_multiplier=3.5,
    )
    clean_eng = NSADStreamingEngine(
        w['g1'],
        w['ts'],
        w['sp'],
        cusum_lookback_X=w['Z_tr'][-64:],
        cusum_lookback_regimes=w['tr_regs'][-64:],
    )

    valid_frames = w['X_test'][:40].copy()

    # Step 1: 10 clean frames (IDs 0..9, timestamps 0..9)
    r_ok1 = eng.process_chunk(
        valid_frames[:10],
        frame_ids=np.arange(0, 10),
        timestamps=np.arange(0, 10, dtype=float),
    )
    c_ok1 = clean_eng.process_chunk(valid_frames[:10])
    assert np.all(r_ok1.observable_mask)
    assert np.allclose(r_ok1.gate1_score, c_ok1.gate1_score)

    # Step 2: Missing values (`NaN` and `Inf`) -> UNOBSERVABLE_MISSING_VALUE, normal_confirmed=False
    bad_nan = valid_frames[10:12].copy()
    bad_nan[0, 3] = np.nan
    bad_nan[1, 7] = np.inf
    r_nan = eng.process_chunk(bad_nan, frame_ids=[10, 11], timestamps=[10.0, 11.0])
    assert r_nan.operational_status == [OP_UNOBSERVABLE_MISSING, OP_UNOBSERVABLE_MISSING]
    assert not np.any(r_nan.observable_mask)
    assert not np.any(r_nan.normal_confirmed_mask)
    assert np.all(np.isnan(r_nan.gate1_score))
    assert np.all(np.isnan(r_nan.realtime_ratio))

    # Step 3: Wrong dimension -> UNOBSERVABLE_MISSING_VALUE, normal_confirmed=False
    r_dim = eng.process_chunk(np.ones((1, w['d'] - 3)), frame_ids=[12], timestamps=[12.0])
    assert r_dim.operational_status == [OP_UNOBSERVABLE_MISSING]
    assert not bool(r_dim.observable_mask[0])
    assert not bool(r_dim.normal_confirmed_mask[0])

    # Step 4: Duplicate frame_id (12) and Out-of-Order frame_id (9) / timestamp (8.0)
    r_dup_ooo = eng.process_chunk(
        valid_frames[10:12],
        frame_ids=[12, 9],
        timestamps=[12.0, 8.0],
    )
    assert r_dup_ooo.operational_status == [OP_REJECTED_DUPLICATE, OP_REJECTED_OUT_OF_ORDER]
    assert not np.any(r_dup_ooo.observable_mask)
    assert not np.any(r_dup_ooo.normal_confirmed_mask)

    # Step 5: Explicit heartbeat comm-loss outage + resumed stream after 25s gap -> COMM_LOSS_GAP
    outage_ev = eng.notify_comm_loss(current_timestamp=25.0, reason='plc_socket_timeout')
    assert outage_ev['operational_status'] == OP_COMM_LOSS_GAP
    assert outage_ev['is_observable'] is False
    assert outage_ev['normal_confirmed'] is False

    r_ok2 = eng.process_chunk(
        valid_frames[10:40],
        frame_ids=np.arange(40, 70),
        timestamps=np.arange(40.0, 70.0),
    )
    c_ok2 = clean_eng.process_chunk(valid_frames[10:40])
    assert len(r_ok2.comm_loss_events) == 1
    assert r_ok2.comm_loss_events[0]['operational_status'] == OP_COMM_LOSS_GAP

    # Crucially: internal CUSUM / Gate-1 / token-bucket states were NOT poisoned by any bad inputs!
    assert np.allclose(r_ok2.gate1_score, c_ok2.gate1_score, rtol=0.0, atol=1e-12)
    assert np.allclose(r_ok2.realtime_ratio, c_ok2.realtime_ratio, rtol=0.0, atol=1e-12)
    assert np.array_equal(r_ok2.realtime_flagged, c_ok2.realtime_flagged)

    # Every observable frame's operational status is explicit and normal_confirmed_mask matches strictly
    for idx_f, st in enumerate(r_ok2.operational_status):
        assert st in (OP_OBSERVED_NORMAL, OP_OBSERVED_ALARM, OP_OBSERVED_UNKNOWN_REGIME)
        if st == OP_OBSERVED_NORMAL:
            assert bool(r_ok2.normal_confirmed_mask[idx_f]) is True
        else:
            assert bool(r_ok2.normal_confirmed_mask[idx_f]) is False


def test_insufficient_reference_returns_explicit_hold_and_never_normal(fitted_two_regime_world):
    w = fitted_two_regime_world
    # Fit SpatialMomentDiagnosis on only 6 windows (< min_reference_windows = 30)
    thin_sp = SpatialMomentDiagnosis(
        moments=w['moments'],
        min_reference_windows=30,
        estimator_mode='E_regime_ring_multiresolution',
    ).fit([w['Z_tr'][:192]], reference_regimes=[w['tr_regs'][:192]])
    assert thin_sp._n_ref < 30

    eng_hold = NSADStreamingEngine(w['g1'], w['ts'], thin_sp)
    assert eng_hold.reference_sufficient is False
    assert 'HOLD' in eng_hold.reference_hold_reason

    res = eng_hold.process_chunk(w['X_test'][:32])
    assert all(s == OP_REFERENCE_INSUFFICIENT_HOLD for s in res.operational_status)
    assert np.all(res.hold_mask)
    assert not np.any(res.observable_mask)
    assert not np.any(res.normal_confirmed_mask)


# ---------------------------------------------------------------------------
# 7. Checkpoint Integrity & True Subprocess Restart Continuity
# ---------------------------------------------------------------------------
def test_checkpoint_tamper_detection_and_lightweight_model_free_checkpoint(
    fitted_two_regime_world, tmp_path
):
    w = fitted_two_regime_world
    eng = NSADStreamingEngine(w['g1'], w['ts'], w['sp'])
    eng.process_chunk(w['X_test'][:55])

    # 1. Model-free lightweight checkpoint (`include_fitted_models=False`)
    lite_ckpt = tmp_path / 'lite_state.ckpt'
    eng.save_checkpoint(lite_ckpt, include_fitted_models=False)
    with pytest.raises(ValueError, match='include_fitted_models=False'):
        NSADStreamingEngine.load_checkpoint(lite_ckpt)

    restored_lite = NSADStreamingEngine.load_checkpoint(
        lite_ckpt, fitted_models=(w['g1'], w['ts'], w['sp'])
    )
    r_orig = eng.process_chunk(w['X_test'][55:120])
    r_rest = restored_lite.process_chunk(w['X_test'][55:120])
    assert np.array_equal(r_orig.realtime_ratio, r_rest.realtime_ratio)

    # 2. Tamper detection (`SHA256` mismatch)
    full_ckpt = tmp_path / 'full_state.ckpt'
    eng.save_checkpoint(full_ckpt, include_fitted_models=True)
    env = pickle.loads(full_ckpt.read_bytes())
    corrupted = bytearray(env['payload_bytes'])
    corrupted[len(corrupted) // 2] ^= 0xFF
    env['payload_bytes'] = bytes(corrupted)
    full_ckpt.write_bytes(pickle.dumps(env))

    with pytest.raises(ValueError, match='SHA256 mismatch'):
        NSADStreamingEngine.load_checkpoint(full_ckpt)


def test_true_os_process_restart_continuity_is_bit_identical(
    fitted_two_regime_world, tmp_path
):
    """Spawn two independent Python OS processes (`subprocess.run`) across a mid-anomaly cut."""
    w = fitted_two_regime_world
    X_test = w['X_test']
    cut_idx = 203  # right mid-scout-block (203 % 16 == 11) AND mid-differential-drift [190..255]!

    # Reference uninterrupted run in current process
    eng_ref = NSADStreamingEngine(
        w['g1'],
        w['ts'],
        w['sp'],
        wakeup_mode='E_adaptive_allocator',
        extra_silent_audit_budget=0.04,
        cusum_lookback_X=w['Z_tr'][-64:],
        cusum_lookback_regimes=w['tr_regs'][-64:],
        ring_lookback_X=w['Z_tr'][-256:],
        ring_lookback_regimes=w['tr_regs'][-256:],
    )
    ref_c1 = eng_ref.process_chunk(X_test[:cut_idx])
    ref_c2 = eng_ref.process_chunk(X_test[cut_idx:])
    ref_fl = eng_ref.flush()

    # Save initial clean engine checkpoint & data arrays for Child Process A & Child Process B
    init_eng = NSADStreamingEngine(
        w['g1'],
        w['ts'],
        w['sp'],
        wakeup_mode='E_adaptive_allocator',
        extra_silent_audit_budget=0.04,
        cusum_lookback_X=w['Z_tr'][-64:],
        cusum_lookback_regimes=w['tr_regs'][-64:],
        ring_lookback_X=w['Z_tr'][-256:],
        ring_lookback_regimes=w['tr_regs'][-256:],
    )
    init_ckpt = tmp_path / 'init.ckpt'
    mid_ckpt = tmp_path / 'mid_restart.ckpt'
    data_npz = tmp_path / 'stream_data.npz'
    out_a = tmp_path / 'out_a.npz'
    out_b = tmp_path / 'out_b.npz'
    decs_json = tmp_path / 'decs.json'

    init_eng.save_checkpoint(init_ckpt, include_fitted_models=True)
    np.savez(data_npz, x_part1=X_test[:cut_idx], x_part2=X_test[cut_idx:])

    repo_root = str(pathlib.Path(__file__).resolve().parents[2])

    # Child Process A: load init.ckpt, process 0..cut_idx-1 in 7-frame chunks, save mid_restart.ckpt, exit
    code_a = """
import json, pathlib, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from lambda3_detector.gate2 import NSADStreamingEngine

eng = NSADStreamingEngine.load_checkpoint(sys.argv[2])
x1 = np.load(sys.argv[3])['x_part1']
parts = [eng.process_chunk(x1[i:i+7]) for i in range(0, len(x1), 7)]
eng.save_checkpoint(sys.argv[4], include_fitted_models=True)
np.savez(
    sys.argv[5],
    g1_score=np.concatenate([p.gate1_score for p in parts]),
    rt_ratio=np.concatenate([p.realtime_ratio for p in parts]),
    rt_flag=np.concatenate([p.realtime_flagged for p in parts]),
)
decs = [
    [d.start_frame, d.end_frame, d.action, d.emits_notification, d.notification_frame]
    for p in parts for d in p.lifecycle_decisions
]
pathlib.Path(sys.argv[6]).write_text(json.dumps({'part_a': decs}))
"""
    proc_a = subprocess.run(
        [
            sys.executable,
            '-c',
            code_a,
            repo_root,
            str(init_ckpt),
            str(data_npz),
            str(mid_ckpt),
            str(out_a),
            str(decs_json),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_a.returncode == 0, proc_a.stderr

    # Child Process B: fresh OS process! Load mid_restart.ckpt, process cut_idx..N-1 in 5-frame chunks, flush
    code_b = """
import json, pathlib, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from lambda3_detector.gate2 import NSADStreamingEngine

eng = NSADStreamingEngine.load_checkpoint(sys.argv[2])
x2 = np.load(sys.argv[3])['x_part2']
parts = [eng.process_chunk(x2[i:i+5]) for i in range(0, len(x2), 5)]
fl = eng.flush()
np.savez(
    sys.argv[4],
    g1_score=np.concatenate([p.gate1_score for p in parts]),
    rt_ratio=np.concatenate([p.realtime_ratio for p in parts]),
    rt_flag=np.concatenate([p.realtime_flagged for p in parts]),
)
prev = json.loads(pathlib.Path(sys.argv[5]).read_text())
decs_b = [
    [d.start_frame, d.end_frame, d.action, d.emits_notification, d.notification_frame]
    for p in parts for d in p.lifecycle_decisions
] + [
    [d.start_frame, d.end_frame, d.action, d.emits_notification, d.notification_frame]
    for d in fl['realtime_decisions']
]
prev['part_b'] = decs_b
pathlib.Path(sys.argv[5]).write_text(json.dumps(prev))
"""
    proc_b = subprocess.run(
        [
            sys.executable,
            '-c',
            code_b,
            repo_root,
            str(mid_ckpt),
            str(data_npz),
            str(out_b),
            str(decs_json),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_b.returncode == 0, proc_b.stderr

    za = np.load(out_a)
    zb = np.load(out_b)
    sub_g1 = np.concatenate([za['g1_score'], zb['g1_score']])
    sub_rt_r = np.concatenate([za['rt_ratio'], zb['rt_ratio']])
    sub_rt_f = np.concatenate([za['rt_flag'], zb['rt_flag']])
    decs_obj = json.loads(decs_json.read_text())
    sub_decs = decs_obj['part_a'] + decs_obj['part_b']

    ref_g1 = np.concatenate([ref_c1.gate1_score, ref_c2.gate1_score])
    ref_rt_r = np.concatenate([ref_c1.realtime_ratio, ref_c2.realtime_ratio])
    ref_rt_f = np.concatenate([ref_c1.realtime_flagged, ref_c2.realtime_flagged])
    ref_decs = [
        [d.start_frame, d.end_frame, d.action, d.emits_notification, d.notification_frame]
        for d in (ref_c1.lifecycle_decisions + ref_c2.lifecycle_decisions + ref_fl['realtime_decisions'])
    ]

    # Bit-for-bit (`0.0` ULP) identity across OS process termination & restart!
    assert np.array_equal(sub_g1, ref_g1)
    assert np.array_equal(sub_rt_r, ref_rt_r)
    assert np.array_equal(sub_rt_f, ref_rt_f)
    assert sub_decs == ref_decs


def test_sustained_open_episode_has_strictly_bounded_o1_state_memory(fitted_two_regime_world):
    """Even during a continuous 2,500-frame active anomaly, open-episode state stays O(1)."""
    w = fitted_two_regime_world
    eng = NSADStreamingEngine(w['g1'], w['ts'], w['sp'])
    anom_block = np.ones((250, w['d']), dtype=np.float64) * 6.0

    mem_samples = []
    for _ in range(10):
        eng.process_chunk(anom_block)
        mem_samples.append(eng.state_memory_bytes())

    # After initial ring warmup on block 1..3, dynamic state memory must stop growing completely
    assert max(mem_samples[3:]) - min(mem_samples[3:]) < 4096, mem_samples
