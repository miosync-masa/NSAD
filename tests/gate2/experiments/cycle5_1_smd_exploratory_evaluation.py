"""Cycle 5.1 (`v5.1`) Exploratory Real-Data Evaluation (Strictly Restricted to Exploratory-4 SMD).

GOVERNANCE INVARIANT (Exploration vs Confirmation Split):
  * HARD-LOCKED to `ALLOWED_EXPLORATORY_SMD_MACHINES` (`machine-1-4`, `machine-2-3`,
    `machine-2-8`, `machine-3-4`). Any attempt to pass one of the 24 held-out confirmation
    SMD machines raises `RuntimeError` immediately before loading data.
  * Preserves `cycle5_smd_exploratory_evaluation.json` (`v5-cycle5-frozen`) untouched.

Evaluates `V5.1` across `94,786` real 38-dimensional test frames (`31` labeled episodes):
  1. **Prefix Consistency on Real SMD Streams (`prefix整合性`)**:
     Tests 5 prefix cuts (`20%, 40%, 60%, 80%, 90%` of `n_test`) per machine across
     `D_budgeted_audit@0.05`, `E_adaptive_allocator@0.0`, `E_adaptive_allocator@0.02` (`V5.1` spec),
     and `E_adaptive_allocator@0.05` for BOTH bounded-lookback retrospective equivalence and
     exact ZERO-HORIZON (`horizon = 0`) real-time notification equivalence.
  2. **Sequential Token-Bucket Budget Compliance (`予算遵守`)**:
     Verifies `extra_frames_used <= floor(extra_budget * n_test)` at every budget point without
     total-length lookahead, and checks `equivalent_od2_compute_fraction < 0.40`.
  3. **Capture Capability & Actual Notification Latency vs Past Re-Analysis (`捕捉能力・実通知遅延`)**:
     Compares `M0` (`Gate 1 binary`), `M1` (`Gate 1 binary | unknown`), `D_budgeted_audit@0.05`,
     `E_adaptive_allocator@0.0`, and `E_adaptive_allocator@0.02` (`V5.1` spec), reporting
     zero-horizon real-time notification capture & frame delay alongside retrospective lookback
     onset localization and `online_causal` vs `ex_post` episode lifecycle management.
"""

from __future__ import annotations

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from typing import Dict, List, Tuple  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from lambda3_detector.gate2 import (  # noqa: E402
    RegimeMoments,
    SpatialMomentDiagnosis,
    TwoStageOrthoCUSUM,
    compute_budget_capture_curve,
    diagnose_episodes,
    measure_episode_notification_latency,
    simulate_episode_management,
)
from lambda3_detector.gate2.power import check_resolution, independent_episodes  # noqa: E402
from tests.smd import smd_datasets as data  # noqa: E402
from tests.smd.phase2a.block_nsad import BlockNSAD  # noqa: E402

ALLOWED_EXPLORATORY_SMD_MACHINES = frozenset(
    {
        'machine-1-4',
        'machine-2-3',
        'machine-2-8',
        'machine-3-4',
    }
)
DEFAULT_MACHINES = [
    'machine-1-4',
    'machine-2-3',
    'machine-2-8',
    'machine-3-4',
]

W_SHORT = 32
MIN_REF_WINDOWS = 30
Z_THRESHOLD = 4.0
CUSUM_BLOCK_LEN = 2000
EPISODE_GAP = 0
BUDGET_GRID = (0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.80)

RETRO_FIELDS = (
    'stage1_ratio',
    'stage2_ratio',
    'ratio',
    'flagged',
    'stage2_flagged',
    'stage2_evaluated_mask',
    'frozen_cumulative_ledger',
    'audit_only_evaluated_mask',
)
RT_FIELDS = (
    'stage1_ratio',
    'realtime_stage2_ratio',
    'realtime_ratio',
    'realtime_flagged',
    'realtime_stage2_flagged',
    'realtime_audit_flagged',
    'frozen_cumulative_ledger',
)

OUT = pathlib.Path(__file__).resolve().parent / 'cycle5_1_smd_exploratory_evaluation.json'
GATE1_CACHE = pathlib.Path('/tmp/cycle5_1_gate1_exploratory4_cache')


def _assert_exploratory_machine(machine: str) -> None:
    if machine not in ALLOWED_EXPLORATORY_SMD_MACHINES:
        raise RuntimeError(
            f'GOVERNANCE BLOCK: {machine!r} is NOT in ALLOWED_EXPLORATORY_SMD_MACHINES '
            f'{sorted(ALLOWED_EXPLORATORY_SMD_MACHINES)}. Held-out 24 SMD machines are strictly '
            f'reserved for independent confirmation.'
        )


def _ep_captured(ep: Tuple[int, int], mask: np.ndarray) -> bool:
    a, b = ep
    return bool(np.any(mask[a : b + 1]))


def _load_or_fit_frozen_gate1(machine: str, tr: np.ndarray, te: np.ndarray) -> Tuple[dict, float]:
    _assert_exploratory_machine(machine)
    GATE1_CACHE.mkdir(parents=True, exist_ok=True)
    npz_path = GATE1_CACHE / f'{machine}.npz'
    meta_path = GATE1_CACHE / f'{machine}.json'
    if npz_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        z = np.load(npz_path)
        per_scorer = {sn: z[f'ps_{sn}'] for sn in meta['scorer_names']}
        thr_per_reg = {int(k): v for k, v in meta['thresholds_per_regime'].items()}
        pred = {
            'binary': z['binary'],
            'unknown_mask': z['unknown_mask'],
            'score': z['score'],
            'regimes': z['regimes'],
            'severity_margin': z['severity_margin'],
            'per_scorer': per_scorer,
        }
        return {
            'pred': pred,
            'train_regimes': z['train_regimes'],
            'clean_mu': z['clean_mu'],
            'clean_sd': z['clean_sd'],
            'gmm_means': z['gmm_means'],
            'gmm_covs': z['gmm_covs'],
            'gmm_weights': z['gmm_weights'],
            'K_eff': int(meta['K_eff']),
            'thresholds_per_regime': thr_per_reg,
        }, float(meta['t_gate1'])

    t0 = time.perf_counter()
    g1 = BlockNSAD().fit_blocks([tr], lookback_train=tr)
    pred = g1.predict(te)
    t_gate1 = time.perf_counter() - t0
    Ztr_g1 = (tr - g1.det.clean_mu) / g1.det.clean_sd
    tr_reg = g1.det.gmm.predict(Ztr_g1).astype(np.int32)

    scorer_names = list(pred['per_scorer'].keys())
    save_kw = {
        'binary': np.asarray(pred['binary']),
        'unknown_mask': np.asarray(pred['unknown_mask']),
        'score': np.asarray(pred['score']),
        'regimes': np.asarray(pred['regimes']),
        'severity_margin': np.asarray(pred['severity_margin']),
        'train_regimes': tr_reg,
        'clean_mu': g1.det.clean_mu,
        'clean_sd': g1.det.clean_sd,
        'gmm_means': g1.det.gmm.means_,
        'gmm_covs': g1.det.gmm.covariances_,
        'gmm_weights': g1.det.gmm.weights_,
    }
    for sn in scorer_names:
        save_kw[f'ps_{sn}'] = np.asarray(pred['per_scorer'][sn])
    np.savez_compressed(npz_path, **save_kw)
    meta = {
        'K_eff': int(g1.det.K_eff),
        't_gate1': round(t_gate1, 2),
        'scorer_names': scorer_names,
        'thresholds_per_regime': {
            str(k): {sn: float(val) for sn, val in d_k.items()}
            for k, d_k in g1.det.thresholds_per_regime.items()
        },
    }
    meta_path.write_text(json.dumps(meta))
    return _load_or_fit_frozen_gate1(machine, tr, te)


def evaluate_one_machine(machine: str) -> dict:
    _assert_exploratory_machine(machine)
    tr = data.load_train(machine)
    te = data.load_test(machine)
    n_test, d = te.shape
    w_long = max(64, 2 * d)

    g1_bundle, t_gate1 = _load_or_fit_frozen_gate1(machine, tr, te)
    pred = g1_bundle['pred']
    tr_reg = np.asarray(g1_bundle['train_regimes'], dtype=np.int32)

    t_v51_start = time.perf_counter()
    clean_mu = g1_bundle['clean_mu']
    clean_sd = g1_bundle['clean_sd']
    raw_tr_sd = tr.std(axis=0)
    dead_ch = raw_tr_sd <= 1e-8
    safe_sd = np.where(dead_ch, 1.0, clean_sd)
    Ztr = (tr - clean_mu) / safe_sd
    Zte = (te - clean_mu) / safe_sd

    gmm_covs = g1_bundle['gmm_covs'].copy()
    if np.any(dead_ch):
        scale_fix = np.where(dead_ch, clean_sd / safe_sd, 1.0)
        gmm_covs = gmm_covs * (scale_fix[None, :, None] * scale_fix[None, None, :])

    moments = RegimeMoments.from_means_covs(
        g1_bundle['gmm_means'] * np.where(dead_ch, clean_sd / safe_sd, 1.0)[None, :],
        gmm_covs,
        g1_bundle['gmm_weights'],
        reg_lambda=1e-3,
    )

    bin_mask = np.asarray(pred['binary'], dtype=int) > 0
    unk_mask = np.asarray(pred['unknown_mask'], dtype=bool)
    m1_mask = bin_mask | unk_mask
    regimes = np.asarray(pred['regimes'], dtype=np.int32)

    lab = np.asarray(data.load_labels(machine), dtype=float)
    lab_eps, _ = independent_episodes(lab, gap_tolerance=EPISODE_GAP)

    train_blocks = [Ztr[b : b + CUSUM_BLOCK_LEN] for b in range(0, len(Ztr), CUSUM_BLOCK_LEN)]
    train_reg_blocks = [
        tr_reg[b : b + CUSUM_BLOCK_LEN] for b in range(0, len(tr_reg), CUSUM_BLOCK_LEN)
    ]
    ts_model = TwoStageOrthoCUSUM().fit(
        train_blocks, moments=moments, reference_regimes=train_reg_blocks
    )

    # 1. Real-Data Prefix Consistency Audit (`prefix整合性`) across 5 cuts per machine
    cuts = [int(round(frac * n_test)) for frac in (0.20, 0.40, 0.60, 0.80, 0.90)]
    horizon = ts_model.cooldown_frames + ts_model.warmup_frames + ts_model.scout_block_frames + 1
    prefix_audit_configs = [
        ('D_budgeted_audit@0.05', 'D_budgeted_audit', 0.05),
        ('E_adaptive_allocator@0.0', 'E_adaptive_allocator', 0.0),
        ('E_adaptive_allocator@0.02_v51_spec', 'E_adaptive_allocator', 0.02),
        ('E_adaptive_allocator@0.05', 'E_adaptive_allocator', 0.05),
    ]
    prefix_audit: Dict[str, dict] = {}
    full_results: Dict[str, object] = {}

    for label, wm, ex_b in prefix_audit_configs:
        full_r = ts_model.score_series(
            Zte,
            regimes=regimes,
            lookback_prefix=Ztr[-64:],
            lookback_regimes=tr_reg[-64:],
            unknown_mask=unk_mask,
            nonfire_exclude_mask=bin_mask,
            wakeup_mode=wm,
            extra_silent_audit_budget=ex_b,
        )
        full_results[label] = full_r
        n_retro_diff = 0
        n_rt_diff = 0
        for T in cuts:
            pre_r = ts_model.score_series(
                Zte[:T],
                regimes=regimes[:T],
                lookback_prefix=Ztr[-64:],
                lookback_regimes=tr_reg[-64:],
                unknown_mask=unk_mask[:T],
                nonfire_exclude_mask=bin_mask[:T],
                wakeup_mode=wm,
                extra_silent_audit_budget=ex_b,
            )
            cut_h = max(0, T - horizon)
            for f in RETRO_FIELDS:
                a = np.asarray(getattr(pre_r, f))[:cut_h]
                b = np.asarray(getattr(full_r, f))[:cut_h]
                n_retro_diff += (
                    int(np.sum(a != b))
                    if a.dtype == bool
                    else int(np.sum(~np.isclose(a, b, rtol=1e-9, atol=1e-9)))
                )
            for f in RT_FIELDS:
                a_rt = np.asarray(getattr(pre_r, f))
                b_rt = np.asarray(getattr(full_r, f))[:T]
                n_rt_diff += (
                    int(np.sum(a_rt != b_rt))
                    if a_rt.dtype == bool
                    else int(np.sum(~np.isclose(a_rt, b_rt, rtol=1e-9, atol=1e-9)))
                )
        ex_used = int(full_r.extra_audit_evaluated_mask.sum())
        ex_allowed = int(np.floor(ex_b * n_test + 1e-9))
        prefix_audit[label] = {
            'cuts_tested': cuts,
            'bounded_horizon_retro_differing_frames': n_retro_diff,
            'zero_horizon_realtime_differing_frames': n_rt_diff,
            'bounded_horizon_prefix_equivalent': n_retro_diff == 0,
            'zero_horizon_realtime_prefix_equivalent': n_rt_diff == 0,
            'extra_frames_used': ex_used,
            'extra_frames_allowed': ex_allowed,
            'budget_compliant': ex_used <= ex_allowed,
        }

    # 2. Capture & Real-Time Notification Latency vs Retrospective Onset across Arms
    m0_cap = sum(1 for ep in lab_eps if _ep_captured(ep, bin_mask))
    m1_cap = sum(1 for ep in lab_eps if _ep_captured(ep, m1_mask))
    flush_slack = ts_model.scout_block_frames - 1

    arms_summary: Dict[str, dict] = {
        'M0_gate1_binary': {'capture': m0_cap},
        'M1_gate1_binary_or_unknown': {'capture': m1_cap},
    }
    for label, wm, ex_b in prefix_audit_configs:
        res_a = full_results[label]
        lat_comb = measure_episode_notification_latency(
            res_a, lab_eps, block_flush_slack=flush_slack, use_stage2_only=False
        )
        lat_s2 = measure_episode_notification_latency(
            res_a, lab_eps, block_flush_slack=flush_slack, use_stage2_only=True
        )
        add_over_m1_retro = sum(
            1
            for ep in lab_eps
            if (not _ep_captured(ep, m1_mask)) and _ep_captured(ep, res_a.flagged)
        )
        add_over_m1_rt = sum(
            1
            for a_e, b_e in lab_eps
            if (not _ep_captured((a_e, b_e), m1_mask))
            and bool(np.any(res_a.realtime_flagged[a_e : min(n_test, b_e + flush_slack + 1)]))
        )
        arms_summary[label] = {
            'wakeup_mode': wm,
            'extra_silent_audit_budget': ex_b,
            'stage2_active_fraction': round(res_a.stage2_active_fraction, 4),
            'coarse_scout_od2_fraction': round(res_a.coarse_scout_od2_fraction, 4),
            'equivalent_od2_compute_fraction': round(res_a.equivalent_od2_compute_fraction, 4),
            'silent_audit_fraction': round(float(res_a.audit_only_evaluated_mask.mean()), 4),
            'extra_audit_fraction': round(float(res_a.extra_audit_evaluated_mask.mean()), 4),
            'retrospective_reanalyzed_fraction': round(
                float(res_a.retrospective_reanalyzed_mask.mean()), 4
            ),
            'stage1_only_capture': sum(
                1 for ep in lab_eps if _ep_captured(ep, res_a.stage1_ratio >= 1.0)
            ),
            'stage2_retro_capture': int(lat_s2['retrospective_localized_capture']),
            'stage2_realtime_in_episode_capture': int(lat_s2['realtime_in_episode_capture']),
            'stage2_realtime_with_flush_capture': int(lat_s2['realtime_with_block_flush_capture']),
            'combined_retro_capture': int(lat_comb['retrospective_localized_capture']),
            'combined_realtime_in_episode_capture': int(lat_comb['realtime_in_episode_capture']),
            'combined_realtime_with_flush_capture': int(
                lat_comb['realtime_with_block_flush_capture']
            ),
            'additional_capture_over_m1_retro': add_over_m1_retro,
            'additional_capture_over_m1_realtime_with_flush': add_over_m1_rt,
            'combined_realtime_delay_with_flush_frames': lat_comb[
                'realtime_delay_with_flush_frames'
            ],
            'combined_retrospective_onset_offset_frames': lat_comb[
                'retrospective_onset_offset_frames'
            ],
            'combined_lookback_localization_gap_frames': lat_comb[
                'lookback_localization_gap_frames'
            ],
            'stage2_realtime_delay_with_flush_frames': lat_s2['realtime_delay_with_flush_frames'],
            'stage2_retrospective_onset_offset_frames': lat_s2['retrospective_onset_offset_frames'],
            'stage2_lookback_localization_gap_frames': lat_s2['lookback_localization_gap_frames'],
        }

    # 3. 9-Point Causal Sequential Budget Curves (`D_budgeted_audit` vs `E_adaptive_allocator`)
    curve_d = compute_budget_capture_curve(
        ts_model,
        Zte,
        lab_eps,
        budgets=BUDGET_GRID,
        allocator_mode='D_budgeted_audit',
        regimes=regimes,
        lookback_prefix=Ztr[-64:],
        unknown_mask=unk_mask,
        nonfire_exclude_mask=bin_mask,
    )
    curve_e = compute_budget_capture_curve(
        ts_model,
        Zte,
        lab_eps,
        budgets=BUDGET_GRID,
        allocator_mode='E_adaptive_allocator',
        regimes=regimes,
        lookback_prefix=Ztr[-64:],
        unknown_mask=unk_mask,
        nonfire_exclude_mask=bin_mask,
    )
    curve_budget_violations = sum(
        1
        for pt in (curve_d + curve_e)
        if pt['realized_extra_audit_fraction'] > pt['extra_silent_budget_requested'] + 1e-4
    )

    # 4. End-to-End Episode Diagnosis & Lifecycle Management with V5.1 Spec (`E_adaptive_allocator@0.02`)
    sp_v51 = SpatialMomentDiagnosis(
        moments=moments,
        min_reference_windows=MIN_REF_WINDOWS,
        z_threshold=Z_THRESHOLD,
        estimator_mode='E_regime_ring_multiresolution',
        base_window_size=W_SHORT,
        long_window_size=w_long,
        ring_saddle_frames=2,
    ).fit([Ztr], reference_regimes=[tr_reg])

    ep_in = dict(pred)
    ep_in['thresholds_per_regime'] = g1_bundle['thresholds_per_regime']
    cusum_v51_spec = full_results['E_adaptive_allocator@0.02_v51_spec']

    recs = diagnose_episodes(
        Zte,
        ep_in,
        sp_v51,
        cusum_v51_spec,
        lookback_X=Ztr[-512:],
        lookback_regimes=tr_reg[-512:],
    )
    n_mixed = sum(
        1 for r in recs if r.spatial_verdict is not None and r.spatial_verdict.is_mixed_regime_window
    )
    n_supp = 0
    n_supp_ov = 0
    kept_mask = np.zeros(n_test, dtype=bool)
    for r in recs:
        ov = any(r.end_frame >= la and r.start_frame <= lb for la, lb in lab_eps)
        if r.suppression_candidate:
            n_supp += 1
            n_supp_ov += int(ov)
        else:
            kept_mask[r.start_frame : r.end_frame + 1] = True

    lc_modes = {}
    for pm in ('online_causal', 'ex_post'):
        sim = simulate_episode_management(
            recs,
            ep_in,
            X_std=Zte,
            spatial_diag=sp_v51,
            policy_mode=pm,
            lookback_X=Ztr[-512:],
            lookback_regimes=tr_reg[-512:],
        )
        mm = np.zeros(n_test, dtype=bool)
        for fr in sim['active_managed_frames']:
            mm[int(fr)] = True
        lc_modes[pm] = {
            'n_raw_episodes': sim['n_raw_episodes'],
            'n_emitted_notifications': sim['n_emitted_notifications'],
            'n_held_resolved_quietly': sim['n_held_resolved_quietly'],
            'n_aggregated_followup_updates': sim['n_aggregated_followup_updates'],
            'notification_reduction_ratio': sim['notification_reduction_ratio'],
            'promotion_delay_frames': sim['promotion_delay_frames'],
            'managed_labeled_episode_capture': sum(1 for ep in lab_eps if _ep_captured(ep, mm)),
        }

    t_v51 = time.perf_counter() - t_v51_start
    return {
        'machine': machine,
        'n_train': int(len(tr)),
        'n_test': int(n_test),
        'n_features': int(d),
        'K_selected': int(g1_bundle['K_eff']),
        'n_labeled_episodes': len(lab_eps),
        'prefix_consistency_audit': prefix_audit,
        'curve_budget_violations': curve_budget_violations,
        'arms': arms_summary,
        'budget_curve_v51_D_budgeted_audit': curve_d,
        'budget_curve_v51_E_adaptive_allocator': curve_e,
        'v51_spec_episode_diagnosis': {
            'n_candidate_episodes': len(recs),
            'n_mixed_regime_windows': n_mixed,
            'n_suppression_candidates': n_supp,
            'suppression_candidates_overlapping_labeled': n_supp_ov,
            'kept_labeled_episode_capture': sum(1 for ep in lab_eps if _ep_captured(ep, kept_mask)),
            'lifecycle': lc_modes,
        },
        'timing_s': {
            'frozen_gate1_s': round(t_gate1, 2),
            'v51_analyses_s': round(t_v51, 2),
        },
    }


def aggregate_all(rows: List[dict], elapsed_s: float) -> dict:
    res = check_resolution({r['machine']: r['n_labeled_episodes'] for r in rows})
    tot_lab = sum(r['n_labeled_episodes'] for r in rows)

    # Aggregate prefix consistency & budget compliance
    tot_retro_diffs = sum(
        v['bounded_horizon_retro_differing_frames']
        for r in rows
        for v in r['prefix_consistency_audit'].values()
    )
    tot_rt_diffs = sum(
        v['zero_horizon_realtime_differing_frames']
        for r in rows
        for v in r['prefix_consistency_audit'].values()
    )
    tot_budget_violations = sum(r['curve_budget_violations'] for r in rows) + sum(
        0 if v['budget_compliant'] else 1
        for r in rows
        for v in r['prefix_consistency_audit'].values()
    )

    arm_keys = (
        'D_budgeted_audit@0.05',
        'E_adaptive_allocator@0.0',
        'E_adaptive_allocator@0.02_v51_spec',
        'E_adaptive_allocator@0.05',
    )
    arms_agg: Dict[str, dict] = {
        'M0_gate1_binary': {
            'capture': sum(r['arms']['M0_gate1_binary']['capture'] for r in rows)
        },
        'M1_gate1_binary_or_unknown': {
            'capture': sum(r['arms']['M1_gate1_binary_or_unknown']['capture'] for r in rows)
        },
    }
    for ak in arm_keys:
        arms_agg[ak] = {
            'mean_stage2_active_fraction': round(
                float(np.mean([r['arms'][ak]['stage2_active_fraction'] for r in rows])), 4
            ),
            'mean_coarse_scout_od2_fraction': round(
                float(np.mean([r['arms'][ak]['coarse_scout_od2_fraction'] for r in rows])), 4
            ),
            'mean_equivalent_od2_compute_fraction': round(
                float(np.mean([r['arms'][ak]['equivalent_od2_compute_fraction'] for r in rows])),
                4,
            ),
            'mean_extra_audit_fraction': round(
                float(np.mean([r['arms'][ak]['extra_audit_fraction'] for r in rows])), 4
            ),
            'mean_retrospective_reanalyzed_fraction': round(
                float(np.mean([r['arms'][ak]['retrospective_reanalyzed_fraction'] for r in rows])),
                4,
            ),
            'stage1_only_capture': sum(r['arms'][ak]['stage1_only_capture'] for r in rows),
            'stage2_retro_capture': sum(r['arms'][ak]['stage2_retro_capture'] for r in rows),
            'stage2_realtime_in_episode_capture': sum(
                r['arms'][ak]['stage2_realtime_in_episode_capture'] for r in rows
            ),
            'stage2_realtime_with_flush_capture': sum(
                r['arms'][ak]['stage2_realtime_with_flush_capture'] for r in rows
            ),
            'combined_retro_capture': sum(r['arms'][ak]['combined_retro_capture'] for r in rows),
            'combined_realtime_in_episode_capture': sum(
                r['arms'][ak]['combined_realtime_in_episode_capture'] for r in rows
            ),
            'combined_realtime_with_flush_capture': sum(
                r['arms'][ak]['combined_realtime_with_flush_capture'] for r in rows
            ),
            'additional_capture_over_m1_retro': sum(
                r['arms'][ak]['additional_capture_over_m1_retro'] for r in rows
            ),
            'additional_capture_over_m1_realtime_with_flush': sum(
                r['arms'][ak]['additional_capture_over_m1_realtime_with_flush'] for r in rows
            ),
            'mean_stage2_realtime_delay_frames': round(
                float(
                    np.mean(
                        [
                            r['arms'][ak]['stage2_realtime_delay_with_flush_frames']['mean']
                            for r in rows
                        ]
                    )
                ),
                2,
            ),
            'mean_stage2_retrospective_onset_frames': round(
                float(
                    np.mean(
                        [
                            r['arms'][ak]['stage2_retrospective_onset_offset_frames']['mean']
                            for r in rows
                        ]
                    )
                ),
                2,
            ),
            'mean_stage2_lookback_gap_frames': round(
                float(
                    np.mean(
                        [
                            r['arms'][ak]['stage2_lookback_localization_gap_frames']['mean']
                            for r in rows
                        ]
                    )
                ),
                2,
            ),
        }

    def _agg_curve(ckey: str) -> List[dict]:
        out_c = []
        for idx in range(len(BUDGET_GRID)):
            pts = [r[ckey][idx] for r in rows]
            out_c.append(
                {
                    'allocator_mode': pts[0]['allocator_mode'],
                    'extra_silent_budget_requested': pts[0]['extra_silent_budget_requested'],
                    'mean_realized_stage2_active_fraction': round(
                        float(np.mean([p['realized_stage2_active_fraction'] for p in pts])), 4
                    ),
                    'mean_realized_equivalent_od2_compute_fraction': round(
                        float(
                            np.mean([p['realized_equivalent_od2_compute_fraction'] for p in pts])
                        ),
                        4,
                    ),
                    'mean_realized_extra_audit_fraction': round(
                        float(np.mean([p['realized_extra_audit_fraction'] for p in pts])), 4
                    ),
                    'total_two_stage_capture': sum(p['total_two_stage_capture'] for p in pts),
                    'realtime_in_episode_capture': sum(
                        p['realtime_in_episode_capture'] for p in pts
                    ),
                    'realtime_with_block_flush_capture': sum(
                        p['realtime_with_block_flush_capture'] for p in pts
                    ),
                    'stage2_precision_capture': sum(p['stage2_precision_capture'] for p in pts),
                    'stage2_realtime_with_block_flush_capture': sum(
                        p['stage2_realtime_with_block_flush_capture'] for p in pts
                    ),
                    'total_labeled_episodes': tot_lab,
                }
            )
        return out_c

    lc_agg = {}
    for pm in ('online_causal', 'ex_post'):
        tot_raw = sum(
            r['v51_spec_episode_diagnosis']['lifecycle'][pm]['n_raw_episodes'] for r in rows
        )
        tot_emit = sum(
            r['v51_spec_episode_diagnosis']['lifecycle'][pm]['n_emitted_notifications']
            for r in rows
        )
        lc_agg[pm] = {
            'n_raw_episodes': tot_raw,
            'n_emitted_notifications': tot_emit,
            'notification_reduction_ratio': round(1.0 - tot_emit / float(max(tot_raw, 1)), 4),
            'n_held_resolved_quietly': sum(
                r['v51_spec_episode_diagnosis']['lifecycle'][pm]['n_held_resolved_quietly']
                for r in rows
            ),
            'managed_labeled_episode_capture': sum(
                r['v51_spec_episode_diagnosis']['lifecycle'][pm]['managed_labeled_episode_capture']
                for r in rows
            ),
            'mean_promotion_delay_frames': round(
                float(
                    np.mean(
                        [
                            r['v51_spec_episode_diagnosis']['lifecycle'][pm][
                                'promotion_delay_frames'
                            ]['mean']
                            for r in rows
                        ]
                    )
                ),
                3,
            ),
            'max_promotion_delay_frames': max(
                r['v51_spec_episode_diagnosis']['lifecycle'][pm]['promotion_delay_frames']['max']
                for r in rows
            ),
        }

    return {
        'version': 'cycle5_1_v51_smd_exploratory4_evaluation',
        'held_out_24_smd_machines_untouched': True,
        'auto_suppressed_anywhere': False,
        'resolution': {'decision': res.decision, 'reason': res.reason},
        'exploratory_machines': [r['machine'] for r in rows],
        'verification_gates': {
            'total_bounded_horizon_retro_differing_frames': tot_retro_diffs,
            'total_zero_horizon_realtime_differing_frames': tot_rt_diffs,
            'all_prefix_consistent': (tot_retro_diffs == 0 and tot_rt_diffs == 0),
            'total_sequential_budget_violations': tot_budget_violations,
            'all_budget_compliant': tot_budget_violations == 0,
            'v51_spec_od2_below_040': (
                arms_agg['E_adaptive_allocator@0.02_v51_spec'][
                    'mean_equivalent_od2_compute_fraction'
                ]
                < 0.40
            ),
        },
        'totals': {
            'n_test_frames': sum(r['n_test'] for r in rows),
            'n_labeled_episodes': tot_lab,
            'arms': arms_agg,
            'budget_curve_v51_D_budgeted_audit': _agg_curve('budget_curve_v51_D_budgeted_audit'),
            'budget_curve_v51_E_adaptive_allocator': _agg_curve(
                'budget_curve_v51_E_adaptive_allocator'
            ),
            'v51_spec_episode_diagnosis': {
                'n_candidate_episodes': sum(
                    r['v51_spec_episode_diagnosis']['n_candidate_episodes'] for r in rows
                ),
                'n_mixed_regime_windows': sum(
                    r['v51_spec_episode_diagnosis']['n_mixed_regime_windows'] for r in rows
                ),
                'n_suppression_candidates': sum(
                    r['v51_spec_episode_diagnosis']['n_suppression_candidates'] for r in rows
                ),
                'suppression_candidates_overlapping_labeled': sum(
                    r['v51_spec_episode_diagnosis']['suppression_candidates_overlapping_labeled']
                    for r in rows
                ),
                'kept_labeled_episode_capture': sum(
                    r['v51_spec_episode_diagnosis']['kept_labeled_episode_capture'] for r in rows
                ),
                'lifecycle': lc_agg,
            },
        },
        'per_machine': rows,
        'elapsed_s': round(elapsed_s, 2),
    }


def main() -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument('--machines', nargs='*', default=DEFAULT_MACHINES)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--cache-dir', type=str, default='/tmp/cycle5_1_smd_eval_cache')
    args = ap.parse_args()

    for m in args.machines:
        _assert_exploratory_machine(m)

    cache_dir = pathlib.Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    todo = [m for m in args.machines if not (cache_dir / f'{m}.json').exists()]
    if todo:
        ctx = mp.get_context('spawn')
        with ctx.Pool(min(args.workers, len(todo)), maxtasksperchild=1) as pool:
            for row in pool.imap_unordered(evaluate_one_machine, todo):
                (cache_dir / f"{row['machine']}.json").write_text(json.dumps(row, indent=2))
                pa = row['prefix_consistency_audit']['E_adaptive_allocator@0.02_v51_spec']
                print(
                    f"  {row['machine']} done: gate1={row['timing_s']['frozen_gate1_s']}s "
                    f"v51={row['timing_s']['v51_analyses_s']}s "
                    f"retro_diff={pa['bounded_horizon_retro_differing_frames']} "
                    f"rt_diff={pa['zero_horizon_realtime_differing_frames']}",
                    flush=True,
                )

    rows = [json.loads((cache_dir / f'{m}.json').read_text()) for m in args.machines]
    summary = aggregate_all(rows, elapsed_s=time.perf_counter() - t0)
    OUT.write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == '__main__':
    s = main()
    print(json.dumps(s['verification_gates'], indent=2))
    print(json.dumps(s['totals'], indent=2))
