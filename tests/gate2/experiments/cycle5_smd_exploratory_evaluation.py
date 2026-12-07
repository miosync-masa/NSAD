"""Cycle 5 Exploratory Real-Data Evaluation (Strictly Restricted to Exploratory-4 SMD Machines).

GOVERNANCE INVARIANT (Exploration vs Confirmation Split):
  * This script is HARD-LOCKED to `ALLOWED_EXPLORATORY_SMD_MACHINES` (`machine-1-4`,
    `machine-2-3`, `machine-2-8`, `machine-3-4`), which were already opened in Cycles 3–4.
  * Passing any of the 24 held-out SMD machines (or any other confirmation dataset) raises
    `RuntimeError` immediately before loading data, preserving all held-out confirmation data
    untouched for Claude Code's independent pre-registered validation phase.

Evaluates Cycle 5 (`v5`) vs Frozen `v4` across `94,786` test frames (`31` labeled episodes):
  1. Empirical Regime Dwell-Time Distribution (`median`, `p75`, `% runs < 32`, `% runs < 76`).
  2. Regime-Conditioned Causal Ring Buffer (`E_regime_ring_multiresolution`) vs `v4`
     `A_fixed..D_multiresolution`:
       - Elimination of `transition_mixed` multi-regime window contamination without future lookahead
       - `transition_echo` & safe `suppression_candidates` (`0` labeled overlap, `31/31` kept)
       - Counterfactual `online_causal` vs `ex_post` notification reduction & promotion latency
  3. Adaptive Compute Resource Allocation (`E_adaptive_allocator`) vs `v4` `A_fixed..D_budgeted_audit`:
       - Honest `equivalent_od2_compute_fraction` (`stage2_active_fraction + coarse_scout_od2_fraction`)
       - Head-to-head 9-point Compute Budget vs Capture Curves (`D_budgeted_audit` vs `E_adaptive_allocator`)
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
    WAKEUP_MODES,
    CausalRegimeStreamIndex,
    RegimeMoments,
    SpatialMomentDiagnosis,
    TwoStageOrthoCUSUM,
    compute_budget_capture_curve,
    diagnose_episodes,
    simulate_episode_management,
)
from lambda3_detector.gate2.direct_structural import DEVIATION  # noqa: E402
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
MAX_REF_WINDOWS = 200
MIN_REF_WINDOWS = 30
Z_THRESHOLD = 4.0
CUSUM_BLOCK_LEN = 2000
SCAN_STRIDE = 8
EPISODE_GAP = 0
BUDGET_GRID = (0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.80)

OUT = pathlib.Path(__file__).resolve().parent / 'cycle5_smd_exploratory_evaluation.json'
GATE1_CACHE = pathlib.Path('/tmp/cycle5_gate1_exploratory4_cache')


def _assert_exploratory_machine(machine: str) -> None:
    if machine not in ALLOWED_EXPLORATORY_SMD_MACHINES:
        raise RuntimeError(
            f'GOVERNANCE BLOCK: {machine!r} is NOT in ALLOWED_EXPLORATORY_SMD_MACHINES '
            f'{sorted(ALLOWED_EXPLORATORY_SMD_MACHINES)}. Held-out SMD machines are strictly '
            f'reserved for Claude Code independent confirmation.'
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

    t_c5_start = time.perf_counter()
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
    regimes = np.asarray(pred['regimes'], dtype=np.int32)

    # 1. Measure empirical regime dwell-time distribution on test
    changes = np.flatnonzero(regimes[1:] != regimes[:-1]) + 1
    runs = np.concatenate((changes, [n_test])) - np.concatenate(([0], changes))
    dwell_stats = {
        'n_regime_runs': int(len(runs)),
        'median_dwell_frames': round(float(np.median(runs)), 2),
        'p75_dwell_frames': round(float(np.percentile(runs, 75)), 2),
        'p90_dwell_frames': round(float(np.percentile(runs, 90)), 2),
        'fraction_runs_lt_32': round(float((runs < 32).mean()), 4),
        'fraction_runs_lt_76': round(float((runs < w_long).mean()), 4),
    }

    lab = np.asarray(data.load_labels(machine), dtype=float)
    lab_eps, _ = independent_episodes(lab, gap_tolerance=EPISODE_GAP)

    # 2. Fit TwoStageOrthoCUSUM and compare Wakeup Modes A / B / C / D (v4) vs E (v5)
    train_blocks = [
        Ztr[b : b + CUSUM_BLOCK_LEN] for b in range(0, len(Ztr), CUSUM_BLOCK_LEN)
    ]
    train_reg_blocks = [
        tr_reg[b : b + CUSUM_BLOCK_LEN] for b in range(0, len(tr_reg), CUSUM_BLOCK_LEN)
    ]
    ts_model = TwoStageOrthoCUSUM().fit(
        train_blocks, moments=moments, reference_regimes=train_reg_blocks
    )

    wakeup_comparison: Dict[str, dict] = {}
    cusum_by_mode = {}
    for wm in WAKEUP_MODES:
        res_w = ts_model.score_series(
            Zte,
            regimes=regimes,
            lookback_prefix=Ztr[-64:],
            lookback_regimes=tr_reg[-64:],
            unknown_mask=unk_mask,
            nonfire_exclude_mask=bin_mask,
            wakeup_mode=wm,
            extra_silent_audit_budget=0.05 if wm == 'D_budgeted_audit' else 0.0,
        )
        cusum_by_mode[wm] = res_w
        wakeup_comparison[wm] = {
            'stage2_active_fraction': round(res_w.stage2_active_fraction, 4),
            'coarse_scout_od2_fraction': round(res_w.coarse_scout_od2_fraction, 4),
            'equivalent_od2_compute_fraction': round(res_w.equivalent_od2_compute_fraction, 4),
            'silent_audit_fraction': round(float(res_w.audit_only_evaluated_mask.mean()), 4),
            'stage1_frame_alarm_rate': round(float((res_w.stage1_ratio >= 1.0).mean()), 4),
            'stage2_frame_alarm_rate': round(float(res_w.stage2_flagged.mean()), 4),
            'frozen_cumulative_ledger_end': round(float(res_w.frozen_cumulative_ledger[-1]), 2),
            'stage1_labeled_capture': sum(
                1 for ep in lab_eps if _ep_captured(ep, res_w.stage1_ratio >= 1.0)
            ),
            'stage2_labeled_capture': sum(
                1 for ep in lab_eps if _ep_captured(ep, res_w.stage2_flagged)
            ),
            'combined_labeled_capture': sum(
                1 for ep in lab_eps if _ep_captured(ep, res_w.flagged)
            ),
            'audit_only_labeled_capture': sum(
                1 for ep in lab_eps if _ep_captured(ep, res_w.audit_only_flagged)
            ),
        }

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

    primary_cusum_v5 = cusum_by_mode['E_adaptive_allocator']

    # 3. Compare Spatial/Temporal Estimators: A_fixed, B_shrinkage, C_adaptive, D_multiresolution (v4)
    #    vs E_regime_ring_multiresolution (v5)
    stride_s = max(W_SHORT, len(Ztr) // MAX_REF_WINDOWS)
    refs_short = [Ztr[s : s + W_SHORT] for s in range(0, len(Ztr) - W_SHORT + 1, stride_s)][:MAX_REF_WINDOWS]
    regs_short = [tr_reg[s : s + W_SHORT] for s in range(0, len(tr_reg) - W_SHORT + 1, stride_s)][:MAX_REF_WINDOWS]
    stride_l = max(w_long, len(Ztr) // MAX_REF_WINDOWS)
    refs_long = [Ztr[s : s + w_long] for s in range(0, len(Ztr) - w_long + 1, stride_l)][:MAX_REF_WINDOWS]
    regs_long = [tr_reg[s : s + w_long] for s in range(0, len(tr_reg) - w_long + 1, stride_l)][:MAX_REF_WINDOWS]

    estimators = {
        'A_fixed': SpatialMomentDiagnosis(
            moments=moments,
            min_reference_windows=MIN_REF_WINDOWS,
            z_threshold=Z_THRESHOLD,
            estimator_mode='A_fixed',
            base_window_size=W_SHORT,
        ).fit(refs_short, reference_regimes=regs_short),
        'B_shrinkage': SpatialMomentDiagnosis(
            moments=moments,
            min_reference_windows=MIN_REF_WINDOWS,
            z_threshold=Z_THRESHOLD,
            estimator_mode='B_shrinkage',
            base_window_size=W_SHORT,
        ).fit(refs_short, reference_regimes=regs_short),
        'C_adaptive_window': SpatialMomentDiagnosis(
            moments=moments,
            min_reference_windows=MIN_REF_WINDOWS,
            z_threshold=Z_THRESHOLD,
            estimator_mode='C_adaptive_window',
            base_window_size=W_SHORT,
        ).fit(refs_long, reference_regimes=regs_long),
        'D_multiresolution': SpatialMomentDiagnosis(
            moments=moments,
            min_reference_windows=MIN_REF_WINDOWS,
            z_threshold=Z_THRESHOLD,
            estimator_mode='D_multiresolution',
            base_window_size=W_SHORT,
            long_window_size=w_long,
        ).fit(
            refs_short,
            reference_regimes=regs_short,
            long_reference_windows=refs_long,
            long_reference_regimes=regs_long,
        ),
        'E_regime_ring_multiresolution': SpatialMomentDiagnosis(
            moments=moments,
            min_reference_windows=MIN_REF_WINDOWS,
            z_threshold=Z_THRESHOLD,
            estimator_mode='E_regime_ring_multiresolution',
            base_window_size=W_SHORT,
            long_window_size=w_long,
            ring_saddle_frames=2,
        ).fit([Ztr], reference_regimes=[tr_reg]),
    }

    ep_in = dict(pred)
    ep_in['thresholds_per_regime'] = g1_bundle['thresholds_per_regime']

    estimator_comparison: Dict[str, dict] = {}
    records_by_est: Dict[str, list] = {}
    for est_name, sp_est in estimators.items():
        recs = diagnose_episodes(
            Zte,
            ep_in,
            sp_est,
            primary_cusum_v5,
            lookback_X=Ztr[-512:],
            lookback_regimes=tr_reg[-512:],
        )
        records_by_est[est_name] = recs
        mechs: Dict[str, int] = {}
        subcauses: Dict[str, int] = {}
        disagrees: Dict[str, int] = {}
        n_supp = 0
        n_supp_ov = 0
        n_mixed_win = 0
        n_ring_used = 0
        kept_mask = np.zeros(n_test, dtype=bool)
        for r in recs:
            mechs[r.primary_mechanism] = mechs.get(r.primary_mechanism, 0) + 1
            rc = r.diagnostic_grounds.get('regime_context', {})
            ec = r.diagnostic_grounds.get('estimator_context', {})
            if ec.get('ring_buffer_used', False):
                n_ring_used += 1
            if r.spatial_verdict is not None and r.spatial_verdict.is_mixed_regime_window:
                n_mixed_win += 1
            sc = rc.get('transition_subcause', 'none')
            if sc != 'none':
                subcauses[sc] = subcauses.get(sc, 0) + 1
            dt = rc.get('disagreement_type', 'none')
            disagrees[dt] = disagrees.get(dt, 0) + 1
            ov = any(r.end_frame >= la and r.start_frame <= lb for la, lb in lab_eps)
            if r.suppression_candidate:
                n_supp += 1
                if ov:
                    n_supp_ov += 1
            else:
                kept_mask[r.start_frame : r.end_frame + 1] = True

        estimator_comparison[est_name] = {
            'n_candidate_episodes': len(recs),
            'n_mixed_regime_windows': n_mixed_win,
            'n_ring_buffer_used': n_ring_used,
            'mechanism_counts': mechs,
            'transition_subcauses': subcauses,
            'disagreement_types': disagrees,
            'n_suppression_candidates': n_supp,
            'suppression_candidates_overlapping_labeled': n_supp_ov,
            'kept_labeled_episode_capture': sum(
                1 for ep in lab_eps if _ep_captured(ep, kept_mask)
            ),
        }

    # 4. Compare Online Causal vs Ex-Post Lifecycle Management under v4 Mode D vs v5 Mode E
    lifecycle_by_estimator = {}
    for est_key in ('D_multiresolution', 'E_regime_ring_multiresolution'):
        sp_cur = estimators[est_key]
        recs_cur = records_by_est[est_key]
        lc_modes = {}
        for p_mode in ('online_causal', 'ex_post'):
            sim = simulate_episode_management(
                recs_cur,
                ep_in,
                X_std=Zte,
                spatial_diag=sp_cur,
                policy_mode=p_mode,
                lookback_X=Ztr[-512:],
                lookback_regimes=tr_reg[-512:],
            )
            managed_mask = np.zeros(n_test, dtype=bool)
            for fr in sim['active_managed_frames']:
                managed_mask[int(fr)] = True
            lc_modes[p_mode] = {
                'n_raw_episodes': sim['n_raw_episodes'],
                'n_emitted_notifications': sim['n_emitted_notifications'],
                'n_held_resolved_quietly': sim['n_held_resolved_quietly'],
                'n_aggregated_followup_updates': sim['n_aggregated_followup_updates'],
                'notification_reduction_ratio': sim['notification_reduction_ratio'],
                'action_counts': sim['action_counts'],
                'promotion_delay_frames': sim['promotion_delay_frames'],
                'managed_labeled_episode_capture': sum(
                    1 for ep in lab_eps if _ep_captured(ep, managed_mask)
                ),
            }
        lifecycle_by_estimator[est_key] = lc_modes

    t_c5 = time.perf_counter() - t_c5_start
    return {
        'machine': machine,
        'n_train': int(len(tr)),
        'n_test': int(n_test),
        'n_features': int(d),
        'K_selected': int(g1_bundle['K_eff']),
        'n_labeled_episodes': len(lab_eps),
        'regime_dwell_stats': dwell_stats,
        'estimators_v4_vs_v5': estimator_comparison,
        'wakeup_modes_v4_vs_v5': wakeup_comparison,
        'budget_curve_v4_D_budgeted_audit': curve_d,
        'budget_curve_v5_E_adaptive_allocator': curve_e,
        'lifecycle_v4_D_vs_v5_E': lifecycle_by_estimator,
        'timing_s': {
            'frozen_gate1_s': round(t_gate1, 2),
            'all_cycle5_analyses_s': round(t_c5, 2),
        },
    }


def aggregate_all(rows: List[dict], elapsed_s: float) -> dict:
    res = check_resolution({r['machine']: r['n_labeled_episodes'] for r in rows})
    tot_lab = sum(r['n_labeled_episodes'] for r in rows)

    est_agg = {}
    for est in (
        'A_fixed',
        'B_shrinkage',
        'C_adaptive_window',
        'D_multiresolution',
        'E_regime_ring_multiresolution',
    ):
        mechs: Dict[str, int] = {}
        subs: Dict[str, int] = {}
        dis: Dict[str, int] = {}
        for r in rows:
            er = r['estimators_v4_vs_v5'][est]
            for k, v in er['mechanism_counts'].items():
                mechs[k] = mechs.get(k, 0) + v
            for k, v in er['transition_subcauses'].items():
                subs[k] = subs.get(k, 0) + v
            for k, v in er['disagreement_types'].items():
                dis[k] = dis.get(k, 0) + v
        est_agg[est] = {
            'n_candidate_episodes': sum(
                r['estimators_v4_vs_v5'][est]['n_candidate_episodes'] for r in rows
            ),
            'n_mixed_regime_windows': sum(
                r['estimators_v4_vs_v5'][est]['n_mixed_regime_windows'] for r in rows
            ),
            'n_ring_buffer_used': sum(
                r['estimators_v4_vs_v5'][est]['n_ring_buffer_used'] for r in rows
            ),
            'n_suppression_candidates': sum(
                r['estimators_v4_vs_v5'][est]['n_suppression_candidates'] for r in rows
            ),
            'suppression_candidates_overlapping_labeled': sum(
                r['estimators_v4_vs_v5'][est]['suppression_candidates_overlapping_labeled']
                for r in rows
            ),
            'kept_labeled_episode_capture': sum(
                r['estimators_v4_vs_v5'][est]['kept_labeled_episode_capture'] for r in rows
            ),
            'mechanism_counts': mechs,
            'transition_subcauses': subs,
            'disagreement_types': dis,
        }

    wake_agg = {}
    for wm in WAKEUP_MODES:
        wake_agg[wm] = {
            'mean_stage2_active_fraction': round(
                float(np.mean([r['wakeup_modes_v4_vs_v5'][wm]['stage2_active_fraction'] for r in rows])),
                4,
            ),
            'mean_coarse_scout_od2_fraction': round(
                float(np.mean([r['wakeup_modes_v4_vs_v5'][wm]['coarse_scout_od2_fraction'] for r in rows])),
                4,
            ),
            'mean_equivalent_od2_compute_fraction': round(
                float(
                    np.mean(
                        [
                            r['wakeup_modes_v4_vs_v5'][wm]['equivalent_od2_compute_fraction']
                            for r in rows
                        ]
                    )
                ),
                4,
            ),
            'mean_silent_audit_fraction': round(
                float(np.mean([r['wakeup_modes_v4_vs_v5'][wm]['silent_audit_fraction'] for r in rows])),
                4,
            ),
            'mean_stage2_frame_alarm_rate': round(
                float(np.mean([r['wakeup_modes_v4_vs_v5'][wm]['stage2_frame_alarm_rate'] for r in rows])),
                4,
            ),
            'stage1_labeled_capture': sum(
                r['wakeup_modes_v4_vs_v5'][wm]['stage1_labeled_capture'] for r in rows
            ),
            'stage2_labeled_capture': sum(
                r['wakeup_modes_v4_vs_v5'][wm]['stage2_labeled_capture'] for r in rows
            ),
            'combined_labeled_capture': sum(
                r['wakeup_modes_v4_vs_v5'][wm]['combined_labeled_capture'] for r in rows
            ),
            'audit_only_labeled_capture': sum(
                r['wakeup_modes_v4_vs_v5'][wm]['audit_only_labeled_capture'] for r in rows
            ),
            'mean_frozen_cumulative_ledger_end': round(
                float(
                    np.mean(
                        [r['wakeup_modes_v4_vs_v5'][wm]['frozen_cumulative_ledger_end'] for r in rows]
                    )
                ),
                2,
            ),
        }

    def _agg_curve(curve_key: str) -> List[dict]:
        out_c = []
        for idx in range(len(BUDGET_GRID)):
            pts = [r[curve_key][idx] for r in rows]
            out_c.append(
                {
                    'allocator_mode': pts[0]['allocator_mode'],
                    'extra_silent_budget_requested': pts[0]['extra_silent_budget_requested'],
                    'mean_realized_stage2_active_fraction': round(
                        float(np.mean([p['realized_stage2_active_fraction'] for p in pts])), 4
                    ),
                    'mean_realized_coarse_scout_od2_fraction': round(
                        float(np.mean([p['realized_coarse_scout_od2_fraction'] for p in pts])), 4
                    ),
                    'mean_realized_equivalent_od2_compute_fraction': round(
                        float(np.mean([p['realized_equivalent_od2_compute_fraction'] for p in pts])),
                        4,
                    ),
                    'mean_realized_silent_audit_fraction': round(
                        float(np.mean([p['realized_silent_audit_fraction'] for p in pts])), 4
                    ),
                    'stage1_only_capture': sum(p['stage1_only_capture'] for p in pts),
                    'stage2_precision_capture': sum(p['stage2_precision_capture'] for p in pts),
                    'audit_only_additional_capture': sum(
                        p['audit_only_additional_capture'] for p in pts
                    ),
                    'subslack_confirmed_capture': sum(p['subslack_confirmed_capture'] for p in pts),
                    'total_two_stage_capture': sum(p['total_two_stage_capture'] for p in pts),
                    'total_labeled_episodes': tot_lab,
                }
            )
        return out_c

    lc_agg = {}
    for est_key in ('D_multiresolution', 'E_regime_ring_multiresolution'):
        lc_agg[est_key] = {}
        for pm in ('online_causal', 'ex_post'):
            acts: Dict[str, int] = {}
            for r in rows:
                for k, v in r['lifecycle_v4_D_vs_v5_E'][est_key][pm]['action_counts'].items():
                    acts[k] = acts.get(k, 0) + v
            tot_raw = sum(
                r['lifecycle_v4_D_vs_v5_E'][est_key][pm]['n_raw_episodes'] for r in rows
            )
            tot_not = sum(
                r['lifecycle_v4_D_vs_v5_E'][est_key][pm]['n_emitted_notifications'] for r in rows
            )
            lc_agg[est_key][pm] = {
                'n_raw_episodes': tot_raw,
                'n_emitted_notifications': tot_not,
                'n_held_resolved_quietly': sum(
                    r['lifecycle_v4_D_vs_v5_E'][est_key][pm]['n_held_resolved_quietly']
                    for r in rows
                ),
                'n_aggregated_followup_updates': sum(
                    r['lifecycle_v4_D_vs_v5_E'][est_key][pm]['n_aggregated_followup_updates']
                    for r in rows
                ),
                'notification_reduction_ratio': round(1.0 - (tot_not / float(max(tot_raw, 1))), 4),
                'managed_labeled_episode_capture': sum(
                    r['lifecycle_v4_D_vs_v5_E'][est_key][pm]['managed_labeled_episode_capture']
                    for r in rows
                ),
                'total_labeled_episodes': tot_lab,
                'action_counts': acts,
                'mean_machine_promotion_delay_frames': round(
                    float(
                        np.mean(
                            [
                                r['lifecycle_v4_D_vs_v5_E'][est_key][pm][
                                    'promotion_delay_frames'
                                ]['mean']
                                for r in rows
                            ]
                        )
                    ),
                    3,
                ),
                'max_promotion_delay_frames': max(
                    r['lifecycle_v4_D_vs_v5_E'][est_key][pm]['promotion_delay_frames']['max']
                    for r in rows
                ),
            }

    return {
        'version': 'cycle5_v5_smd_exploratory4_evaluation',
        'held_out_24_smd_machines_untouched': True,
        'auto_suppressed_anywhere': False,
        'resolution': {'decision': res.decision, 'reason': res.reason},
        'exploratory_machines': [r['machine'] for r in rows],
        'per_machine_dwell_stats': {r['machine']: r['regime_dwell_stats'] for r in rows},
        'totals': {
            'n_test_frames': sum(r['n_test'] for r in rows),
            'n_labeled_episodes': tot_lab,
            'estimators_v4_vs_v5': est_agg,
            'wakeup_modes_v4_vs_v5': wake_agg,
            'budget_curve_v4_D_budgeted_audit': _agg_curve('budget_curve_v4_D_budgeted_audit'),
            'budget_curve_v5_E_adaptive_allocator': _agg_curve(
                'budget_curve_v5_E_adaptive_allocator'
            ),
            'lifecycle_v4_D_vs_v5_E': lc_agg,
        },
        'per_machine': rows,
        'elapsed_s': round(elapsed_s, 2),
    }


def main() -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument('--machines', nargs='*', default=DEFAULT_MACHINES)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--cache-dir', type=str, default='/tmp/cycle5_smd_eval_cache')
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
                print(
                    f"  {row['machine']} done: gate1={row['timing_s']['frozen_gate1_s']}s "
                    f"cycle5={row['timing_s']['all_cycle5_analyses_s']}s "
                    f"dwell_med={row['regime_dwell_stats']['median_dwell_frames']}",
                    flush=True,
                )

    rows = [json.loads((cache_dir / f'{m}.json').read_text()) for m in args.machines]
    summary = aggregate_all(rows, elapsed_s=time.perf_counter() - t0)
    OUT.write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == '__main__':
    s = main()
    print(json.dumps(s['per_machine_dwell_stats'], indent=2))
    print(json.dumps(s['totals'], indent=2))
