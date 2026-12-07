"""Cycle 4 Complete Real-Data Evaluation on SMD 4 Canonical Machines.

Evaluates all 5 Cycle 4 research pillars on `machine-1-4`, `machine-2-3`,
`machine-2-8`, `machine-3-4` (`94,786` test frames, `38` channels, `31` annotated
episodes) with frozen NSAD Core 100% untouched and `auto_suppressed=False`:

  1. High-Dimensional Estimators (`d=38 > W=32`): A_fixed vs B_shrinkage vs
     C_adaptive_window (`W=76`) vs D_multiresolution (`W_short=32, W_long=76`),
     including explicit decomposition of `transition_plus_deviation` sub-causes
     (`structural_moment` vs `sustained_unknown_only`) to test the covariance
     rank-deficiency hypothesis directly.
  2. Adaptive Two-Stage CUSUM Wakeup Modes (`A_fixed`, `B_ewma`,
     `C_ewma_plus_frozen_accum`, `D_budgeted_audit`) + 9-point Compute Budget vs
     Capture Curve.
  3. Multi-Reference Disagreement Ledger (`location_hijack`,
     `cross_regime_covariance_mutation`, `chimera_mismatch`) without overwriting
     original GMM regime deviations.
  4. 7-Path Observer Contribution Decomposition: separates improvement from
     re-using existing `Gate 1 unknown` vs episodes independently recovered by
     new observers (`Spatial 0-lag`, `Temporal 1-lag`, `Lightweight CUSUM`,
     `Precision CUSUM`, `Silent-Region Audit`) over `Gate 1 native binary`.
  5. Counterfactual Episode Lifecycle Management: compares strictly causal
     `online_causal` (measuring spike/echo hold notification delay in frames)
     against `ex_post` episode management.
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
from typing import Dict, List, Set, Tuple  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from lambda3_detector.gate2 import (  # noqa: E402
    RegimeMoments,
    SpatialMomentDiagnosis,
    TwoStageOrthoCUSUM,
    WAKEUP_MODES,
    compute_budget_capture_curve,
    diagnose_episodes,
    simulate_episode_management,
)
from lambda3_detector.gate2.direct_structural import DEVIATION  # noqa: E402
from lambda3_detector.gate2.power import check_resolution, independent_episodes  # noqa: E402
from tests.smd import smd_datasets as data  # noqa: E402
from tests.smd.phase2a.block_nsad import BlockNSAD  # noqa: E402

W_SHORT = 32
MAX_REF_WINDOWS = 200
MIN_REF_WINDOWS = 30
Z_THRESHOLD = 4.0
CUSUM_BLOCK_LEN = 2000
SCAN_STRIDE = 8
EPISODE_GAP = 0

DEFAULT_MACHINES = [
    'machine-1-4',
    'machine-2-3',
    'machine-2-8',
    'machine-3-4',
]

BUDGET_GRID = (0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.80)

OUT = pathlib.Path(__file__).resolve().parent / 'cycle4_smd_evaluation.json'


def _ep_captured(ep: Tuple[int, int], mask: np.ndarray) -> bool:
    a, b = ep
    return bool(np.any(mask[a : b + 1]))


def _captured_ids(eps: List[Tuple[int, int]], mask: np.ndarray, machine: str) -> List[str]:
    return [
        f'{machine}#ep{i}[{a}-{b}]'
        for i, (a, b) in enumerate(eps)
        if _ep_captured((a, b), mask)
    ]


GATE1_CACHE = pathlib.Path('/tmp/cycle4_gate1_frozen_cache')


def _load_or_fit_frozen_gate1(machine: str, tr: np.ndarray, te: np.ndarray) -> Tuple[dict, float]:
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

    scorer_names = list(pred['per_scorer'].keys())
    save_kw = {
        'binary': np.asarray(pred['binary']),
        'unknown_mask': np.asarray(pred['unknown_mask']),
        'score': np.asarray(pred['score']),
        'regimes': np.asarray(pred['regimes']),
        'severity_margin': np.asarray(pred['severity_margin']),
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
    tr = data.load_train(machine)
    te = data.load_test(machine)
    n_test, d = te.shape
    w_long = max(64, 2 * d)  # 76 for d=38

    g1_bundle, t_gate1 = _load_or_fit_frozen_gate1(machine, tr, te)
    pred = g1_bundle['pred']

    t_c4_start = time.perf_counter()
    clean_mu = g1_bundle['clean_mu']
    clean_sd = g1_bundle['clean_sd']
    # Guard strictly-zero train channels (sd == 0 -> clean_sd == 1e-10) from 1e10x blowup
    # while keeping every live channel bit-identical to Gate 1's standardized space
    raw_tr_sd = tr.std(axis=0)
    dead_ch = raw_tr_sd <= 1e-8
    safe_sd = np.where(dead_ch, 1.0, clean_sd)
    Ztr = (tr - clean_mu) / safe_sd
    Zte = (te - clean_mu) / safe_sd

    gmm_covs = g1_bundle['gmm_covs'].copy()
    if np.any(dead_ch):
        # Rescale covariance rows/cols only on dead channels to match safe_sd=1.0
        scale_fix = np.where(dead_ch, clean_sd / safe_sd, 1.0)
        gmm_covs = gmm_covs * (scale_fix[None, :, None] * scale_fix[None, None, :])

    moments = RegimeMoments.from_means_covs(
        g1_bundle['gmm_means'] * np.where(dead_ch, clean_sd / safe_sd, 1.0)[None, :],
        gmm_covs,
        g1_bundle['gmm_weights'],
        reg_lambda=1e-3,
    )

    stride_s = max(W_SHORT, len(Ztr) // MAX_REF_WINDOWS)
    refs_short = [
        Ztr[s : s + W_SHORT] for s in range(0, len(Ztr) - W_SHORT + 1, stride_s)
    ][:MAX_REF_WINDOWS]
    stride_l = max(w_long, len(Ztr) // MAX_REF_WINDOWS)
    refs_long = [
        Ztr[s : s + w_long] for s in range(0, len(Ztr) - w_long + 1, stride_l)
    ][:MAX_REF_WINDOWS]

    # --- PILLAR 2: Fit TwoStageOrthoCUSUM & compare Wakeup Modes A / B / C / D ---
    train_blocks = [
        Ztr[b : b + CUSUM_BLOCK_LEN] for b in range(0, len(Ztr), CUSUM_BLOCK_LEN)
    ]
    ts_model = TwoStageOrthoCUSUM().fit(train_blocks, moments=moments)

    bin_mask = np.asarray(pred['binary'], dtype=int) > 0
    unk_mask = np.asarray(pred['unknown_mask'], dtype=bool)
    regimes = np.asarray(pred['regimes'], dtype=np.int32)

    lab = np.asarray(data.load_labels(machine), dtype=float)
    lab_eps, _ = independent_episodes(lab, gap_tolerance=EPISODE_GAP)

    wakeup_comparison: Dict[str, dict] = {}
    cusum_results_by_mode = {}
    for wm in WAKEUP_MODES:
        res_w = ts_model.score_series(
            Zte,
            regimes=regimes,
            lookback_prefix=Ztr[-64:],
            unknown_mask=unk_mask,
            nonfire_exclude_mask=bin_mask,
            wakeup_mode=wm,
            extra_silent_audit_budget=0.05,
        )
        cusum_results_by_mode[wm] = res_w
        wakeup_comparison[wm] = {
            'stage2_active_fraction': round(res_w.stage2_active_fraction, 4),
            'silent_audit_fraction': round(float(res_w.audit_only_evaluated_mask.mean()), 4),
            'stage1_frame_alarm_rate': round(float((res_w.stage1_ratio >= 1.0).mean()), 4),
            'stage2_frame_alarm_rate': round(float(res_w.stage2_flagged.mean()), 4),
            'combined_frame_alarm_rate': round(float(res_w.flagged.mean()), 4),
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

    budget_curve = compute_budget_capture_curve(
        ts_model,
        Zte,
        lab_eps,
        budgets=BUDGET_GRID,
        regimes=regimes,
        lookback_prefix=Ztr[-64:],
        unknown_mask=unk_mask,
        nonfire_exclude_mask=bin_mask,
    )

    primary_cusum = cusum_results_by_mode['D_budgeted_audit']

    # --- PILLAR 1 & PILLAR 3: Compare High-Dim Estimators A / B / C / D ---
    estimators = {
        'A_fixed': SpatialMomentDiagnosis(
            moments=moments,
            min_reference_windows=MIN_REF_WINDOWS,
            z_threshold=Z_THRESHOLD,
            estimator_mode='A_fixed',
            base_window_size=W_SHORT,
        ).fit(refs_short),
        'B_shrinkage': SpatialMomentDiagnosis(
            moments=moments,
            min_reference_windows=MIN_REF_WINDOWS,
            z_threshold=Z_THRESHOLD,
            estimator_mode='B_shrinkage',
            base_window_size=W_SHORT,
        ).fit(refs_short),
        'C_adaptive_window': SpatialMomentDiagnosis(
            moments=moments,
            min_reference_windows=MIN_REF_WINDOWS,
            z_threshold=Z_THRESHOLD,
            estimator_mode='C_adaptive_window',
            base_window_size=W_SHORT,
        ).fit(refs_long),
        'D_multiresolution': SpatialMomentDiagnosis(
            moments=moments,
            min_reference_windows=MIN_REF_WINDOWS,
            z_threshold=Z_THRESHOLD,
            estimator_mode='D_multiresolution',
            base_window_size=W_SHORT,
            long_window_size=w_long,
        ).fit(refs_short, long_reference_windows=refs_long),
    }

    ep_in = dict(pred)
    ep_in['thresholds_per_regime'] = g1_bundle['thresholds_per_regime']

    estimator_comparison: Dict[str, dict] = {}
    records_by_est: Dict[str, list] = {}
    for est_name, sp_est in estimators.items():
        recs = diagnose_episodes(Zte, ep_in, sp_est, primary_cusum)
        records_by_est[est_name] = recs
        mechs: Dict[str, int] = {}
        subcauses: Dict[str, int] = {}
        disagrees: Dict[str, int] = {}
        n_supp = 0
        n_supp_ov = 0
        kept_mask = np.zeros(n_test, dtype=bool)
        for r in recs:
            mechs[r.primary_mechanism] = mechs.get(r.primary_mechanism, 0) + 1
            rc = r.diagnostic_grounds.get('regime_context', {})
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
            'mechanism_counts': mechs,
            'transition_subcauses': subcauses,
            'disagreement_types': disagrees,
            'n_suppression_candidates': n_supp,
            'suppression_candidates_overlapping_labeled': n_supp_ov,
            'kept_labeled_episode_capture': sum(
                1 for ep in lab_eps if _ep_captured(ep, kept_mask)
            ),
        }

    # --- PILLAR 4: 7-Path Standalone & Marginal Contribution Decomposition ---
    # Strided full-stream scan of `D_multiresolution` to measure standalone detection
    # power of Spatial 0-lag (L/V/C) and Temporal 1-lag WITHOUT relying on Gate 1 triggers!
    sp_multi = estimators['D_multiresolution']
    spatial_0lag_mask = np.zeros(n_test, dtype=bool)
    temporal_1lag_mask = np.zeros(n_test, dtype=bool)
    prev_st = int(regimes[0])
    for t_end in range(W_SHORT - 1, n_test, SCAN_STRIDE):
        ws = t_end + 1 - W_SHORT
        wl_s = max(0, t_end + 1 - w_long)
        xl = Zte[wl_s : t_end + 1] if (t_end + 1 - wl_s) > W_SHORT else None
        rl = regimes[wl_s : t_end + 1] if xl is not None else None
        if not unk_mask[max(0, ws - 1)]:
            prev_st = int(regimes[max(0, ws - 1)])
        v = sp_multi.diagnose(
            Zte[ws : t_end + 1],
            regimes=regimes[ws : t_end + 1],
            long_window=xl,
            long_regimes=rl,
            prev_stable_regime=prev_st,
        )
        if v.outcome == DEVIATION:
            comps = set(v.deviated_components_a) | set(v.deviated_components_b)
            # Mark causal decision slice `[t_end - SCAN_STRIDE + 1 : t_end + 1]`
            mark_s = max(0, t_end - SCAN_STRIDE + 1)
            if comps & {'location', 'variance', 'coupling'}:
                spatial_0lag_mask[mark_s : t_end + 1] = True
            if 'temporal' in comps:
                temporal_1lag_mask[mark_s : t_end + 1] = True

    # Use larger silent audit budget (0.15) to also evaluate dedicated silent-region audit path
    cusum_audit15 = ts_model.score_series(
        Zte,
        regimes=regimes,
        lookback_prefix=Ztr[-64:],
        unknown_mask=unk_mask,
        nonfire_exclude_mask=bin_mask,
        wakeup_mode='D_budgeted_audit',
        extra_silent_audit_budget=0.15,
    )

    path_masks = {
        '1_gate1_native_binary': bin_mask,
        '2_gate1_unknown': unk_mask,
        '3_spatial_0lag_moment': spatial_0lag_mask,
        '4_temporal_1lag_dynamics': temporal_1lag_mask,
        '5_lightweight_cusum_stage1': primary_cusum.stage1_ratio >= 1.0,
        '6_precision_cusum_stage2': cusum_results_by_mode['C_ewma_plus_frozen_accum'].stage2_flagged,
        '7_silent_region_audit': cusum_audit15.audit_only_flagged & (~bin_mask),
    }

    bin_captured_set = set(_captured_ids(lab_eps, bin_mask, machine))
    observer_decomposition: Dict[str, dict] = {}
    for p_name, p_mask in path_masks.items():
        c_ids = _captured_ids(lab_eps, p_mask, machine)
        path_sets_cur = set(c_ids)
        path_sets_dict_entry = c_ids
        added_over_bin = sorted(path_sets_cur - bin_captured_set)
        observer_decomposition[p_name] = {
            'standalone_capture': len(c_ids),
            'frame_alarm_rate': round(float(p_mask.mean()), 4),
            'captured_episode_ids': path_sets_dict_entry,
            'added_over_gate1_binary_count': len(added_over_bin),
            'added_over_gate1_binary_ids': added_over_bin,
        }

    # New observers union WITHOUT `Gate 1 unknown`
    new_only_union_mask = (
        path_masks['3_spatial_0lag_moment']
        | path_masks['4_temporal_1lag_dynamics']
        | path_masks['5_lightweight_cusum_stage1']
        | path_masks['6_precision_cusum_stage2']
        | path_masks['7_silent_region_audit']
    )
    bin_plus_new_no_unk_mask = bin_mask | new_only_union_mask
    new_added_no_unk = sorted(
        set(_captured_ids(lab_eps, bin_plus_new_no_unk_mask, machine)) - bin_captured_set
    )

    # Unique contribution among the 5 new observers (paths 3..7)
    new_keys = [
        '3_spatial_0lag_moment',
        '4_temporal_1lag_dynamics',
        '5_lightweight_cusum_stage1',
        '6_precision_cusum_stage2',
        '7_silent_region_audit',
    ]
    for nk in new_keys:
        others = set()
        for ok in new_keys:
            if ok != nk:
                others |= set(observer_decomposition[ok]['captured_episode_ids'])
        uniq_new = sorted(set(observer_decomposition[nk]['captured_episode_ids']) - others)
        observer_decomposition[nk]['unique_among_new_observers_ids'] = uniq_new

    # --- PILLAR 5: Counterfactual Episode Lifecycle Management (Online Causal vs Ex-Post) ---
    recs_multi = records_by_est['D_multiresolution']
    lifecycle_comparison = {}
    for p_mode in ('online_causal', 'ex_post'):
        sim = simulate_episode_management(
            recs_multi, ep_in, X_std=Zte, spatial_diag=sp_multi, policy_mode=p_mode
        )
        managed_mask = np.zeros(n_test, dtype=bool)
        for fr in sim['active_managed_frames']:
            managed_mask[int(fr)] = True
        lifecycle_comparison[p_mode] = {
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

    t_c4 = time.perf_counter() - t_c4_start

    return {
        'machine': machine,
        'n_train': int(len(tr)),
        'n_test': int(n_test),
        'n_features': int(d),
        'K_selected': int(g1_bundle['K_eff']),
        'n_labeled_episodes': len(lab_eps),
        'pillar1_and_3_estimators': estimator_comparison,
        'pillar2_wakeup_modes': wakeup_comparison,
        'pillar2_budget_curve': budget_curve,
        'pillar4_observer_decomposition': {
            'per_path': observer_decomposition,
            'gate1_binary_plus_new_without_unknown': {
                'capture': len(_captured_ids(lab_eps, bin_plus_new_no_unk_mask, machine)),
                'added_over_gate1_binary_count': len(new_added_no_unk),
                'added_over_gate1_binary_ids': new_added_no_unk,
                'frame_alarm_rate': round(float(bin_plus_new_no_unk_mask.mean()), 4),
            },
            'gate1_binary_plus_unknown': {
                'capture': len(_captured_ids(lab_eps, bin_mask | unk_mask, machine)),
                'frame_alarm_rate': round(float((bin_mask | unk_mask).mean()), 4),
            },
        },
        'pillar5_lifecycle_management': lifecycle_comparison,
        'timing_s': {
            'frozen_gate1_s': round(t_gate1, 2),
            'all_cycle4_analyses_s': round(t_c4, 2),
        },
    }


def aggregate_all(rows: List[dict], elapsed_s: float) -> dict:
    res = check_resolution({r['machine']: r['n_labeled_episodes'] for r in rows})
    tot_lab = sum(r['n_labeled_episodes'] for r in rows)

    # Aggregate Pillar 1 & 3
    est_agg = {}
    for est in ('A_fixed', 'B_shrinkage', 'C_adaptive_window', 'D_multiresolution'):
        mechs: Dict[str, int] = {}
        subs: Dict[str, int] = {}
        dis: Dict[str, int] = {}
        for r in rows:
            er = r['pillar1_and_3_estimators'][est]
            for k, v in er['mechanism_counts'].items():
                mechs[k] = mechs.get(k, 0) + v
            for k, v in er['transition_subcauses'].items():
                subs[k] = subs.get(k, 0) + v
            for k, v in er['disagreement_types'].items():
                dis[k] = dis.get(k, 0) + v
        est_agg[est] = {
            'n_candidate_episodes': sum(
                r['pillar1_and_3_estimators'][est]['n_candidate_episodes'] for r in rows
            ),
            'n_suppression_candidates': sum(
                r['pillar1_and_3_estimators'][est]['n_suppression_candidates'] for r in rows
            ),
            'suppression_candidates_overlapping_labeled': sum(
                r['pillar1_and_3_estimators'][est]['suppression_candidates_overlapping_labeled']
                for r in rows
            ),
            'kept_labeled_episode_capture': sum(
                r['pillar1_and_3_estimators'][est]['kept_labeled_episode_capture'] for r in rows
            ),
            'mechanism_counts': mechs,
            'transition_subcauses': subs,
            'disagreement_types': dis,
        }

    # Aggregate Pillar 2
    wake_agg = {}
    for wm in WAKEUP_MODES:
        wake_agg[wm] = {
            'mean_stage2_active_fraction': round(
                float(np.mean([r['pillar2_wakeup_modes'][wm]['stage2_active_fraction'] for r in rows])),
                4,
            ),
            'mean_silent_audit_fraction': round(
                float(np.mean([r['pillar2_wakeup_modes'][wm]['silent_audit_fraction'] for r in rows])),
                4,
            ),
            'mean_stage1_frame_alarm_rate': round(
                float(np.mean([r['pillar2_wakeup_modes'][wm]['stage1_frame_alarm_rate'] for r in rows])),
                4,
            ),
            'mean_stage2_frame_alarm_rate': round(
                float(np.mean([r['pillar2_wakeup_modes'][wm]['stage2_frame_alarm_rate'] for r in rows])),
                4,
            ),
            'stage1_labeled_capture': sum(
                r['pillar2_wakeup_modes'][wm]['stage1_labeled_capture'] for r in rows
            ),
            'stage2_labeled_capture': sum(
                r['pillar2_wakeup_modes'][wm]['stage2_labeled_capture'] for r in rows
            ),
            'combined_labeled_capture': sum(
                r['pillar2_wakeup_modes'][wm]['combined_labeled_capture'] for r in rows
            ),
            'audit_only_labeled_capture': sum(
                r['pillar2_wakeup_modes'][wm]['audit_only_labeled_capture'] for r in rows
            ),
            'mean_frozen_cumulative_ledger_end': round(
                float(
                    np.mean([r['pillar2_wakeup_modes'][wm]['frozen_cumulative_ledger_end'] for r in rows])
                ),
                2,
            ),
        }

    curve_agg = []
    for idx in range(len(BUDGET_GRID)):
        pts = [r['pillar2_budget_curve'][idx] for r in rows]
        curve_agg.append({
            'extra_silent_budget_requested': pts[0]['extra_silent_budget_requested'],
            'mean_realized_stage2_active_fraction': round(
                float(np.mean([p['realized_stage2_active_fraction'] for p in pts])), 4
            ),
            'mean_realized_silent_audit_fraction': round(
                float(np.mean([p['realized_silent_audit_fraction'] for p in pts])), 4
            ),
            'stage1_only_capture': sum(p['stage1_only_capture'] for p in pts),
            'stage2_precision_capture': sum(p['stage2_precision_capture'] for p in pts),
            'audit_only_additional_capture': sum(p['audit_only_additional_capture'] for p in pts),
            'total_two_stage_capture': sum(p['total_two_stage_capture'] for p in pts),
            'total_labeled_episodes': tot_lab,
        })

    # Aggregate Pillar 4
    path_names = list(rows[0]['pillar4_observer_decomposition']['per_path'].keys())
    p4_paths = {}
    for pn in path_names:
        all_added = []
        all_uniq = []
        for r in rows:
            pr = r['pillar4_observer_decomposition']['per_path'][pn]
            all_added.extend(pr['added_over_gate1_binary_ids'])
            all_uniq.extend(pr.get('unique_among_new_observers_ids', []))
        p4_paths[pn] = {
            'standalone_capture': sum(
                r['pillar4_observer_decomposition']['per_path'][pn]['standalone_capture']
                for r in rows
            ),
            'mean_frame_alarm_rate': round(
                float(
                    np.mean(
                        [
                            r['pillar4_observer_decomposition']['per_path'][pn]['frame_alarm_rate']
                            for r in rows
                        ]
                    )
                ),
                4,
            ),
            'added_over_gate1_binary_count': len(all_added),
            'added_over_gate1_binary_ids': all_added,
            'unique_among_new_observers_count': len(all_uniq),
            'unique_among_new_observers_ids': all_uniq,
        }

    no_unk_added = []
    for r in rows:
        no_unk_added.extend(
            r['pillar4_observer_decomposition']['gate1_binary_plus_new_without_unknown'][
                'added_over_gate1_binary_ids'
            ]
        )
    p4_summary = {
        'total_labeled_episodes': tot_lab,
        'per_path': p4_paths,
        'gate1_binary_plus_new_without_unknown': {
            'capture': sum(
                r['pillar4_observer_decomposition']['gate1_binary_plus_new_without_unknown']['capture']
                for r in rows
            ),
            'added_over_gate1_binary_count': len(no_unk_added),
            'added_over_gate1_binary_ids': no_unk_added,
            'mean_frame_alarm_rate': round(
                float(
                    np.mean(
                        [
                            r['pillar4_observer_decomposition'][
                                'gate1_binary_plus_new_without_unknown'
                            ]['frame_alarm_rate']
                            for r in rows
                        ]
                    )
                ),
                4,
            ),
        },
        'gate1_binary_plus_unknown': {
            'capture': sum(
                r['pillar4_observer_decomposition']['gate1_binary_plus_unknown']['capture']
                for r in rows
            ),
            'mean_frame_alarm_rate': round(
                float(
                    np.mean(
                        [
                            r['pillar4_observer_decomposition']['gate1_binary_plus_unknown'][
                                'frame_alarm_rate'
                            ]
                            for r in rows
                        ]
                    )
                ),
                4,
            ),
        },
    }

    # Aggregate Pillar 5
    p5_agg = {}
    for pm in ('online_causal', 'ex_post'):
        acts: Dict[str, int] = {}
        for r in rows:
            for k, v in r['pillar5_lifecycle_management'][pm]['action_counts'].items():
                acts[k] = acts.get(k, 0) + v
        tot_raw = sum(r['pillar5_lifecycle_management'][pm]['n_raw_episodes'] for r in rows)
        tot_not = sum(r['pillar5_lifecycle_management'][pm]['n_emitted_notifications'] for r in rows)
        p5_agg[pm] = {
            'n_raw_episodes': tot_raw,
            'n_emitted_notifications': tot_not,
            'n_held_resolved_quietly': sum(
                r['pillar5_lifecycle_management'][pm]['n_held_resolved_quietly'] for r in rows
            ),
            'n_aggregated_followup_updates': sum(
                r['pillar5_lifecycle_management'][pm]['n_aggregated_followup_updates'] for r in rows
            ),
            'notification_reduction_ratio': round(1.0 - (tot_not / float(max(tot_raw, 1))), 4),
            'managed_labeled_episode_capture': sum(
                r['pillar5_lifecycle_management'][pm]['managed_labeled_episode_capture'] for r in rows
            ),
            'total_labeled_episodes': tot_lab,
            'action_counts': acts,
            'mean_machine_promotion_delay_frames': round(
                float(
                    np.mean(
                        [
                            r['pillar5_lifecycle_management'][pm]['promotion_delay_frames']['mean']
                            for r in rows
                        ]
                    )
                ),
                3,
            ),
            'max_promotion_delay_frames': max(
                r['pillar5_lifecycle_management'][pm]['promotion_delay_frames']['max'] for r in rows
            ),
            'total_delayed_notifications_gt_0': sum(
                r['pillar5_lifecycle_management'][pm]['promotion_delay_frames']['n_delayed_gt_0']
                for r in rows
            ),
        }

    return {
        'version': 'cycle4_v4_smd_complete_evaluation',
        'auto_suppressed_anywhere': False,
        'resolution': {'decision': res.decision, 'reason': res.reason},
        'machines': [r['machine'] for r in rows],
        'totals': {
            'n_test_frames': sum(r['n_test'] for r in rows),
            'n_labeled_episodes': tot_lab,
            'pillar1_and_3_estimators': est_agg,
            'pillar2_wakeup_modes': wake_agg,
            'pillar2_budget_curve': curve_agg,
            'pillar4_observer_decomposition': p4_summary,
            'pillar5_lifecycle_management': p5_agg,
        },
        'per_machine': rows,
        'elapsed_s': round(elapsed_s, 2),
    }


def main() -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument('--machines', nargs='*', default=DEFAULT_MACHINES)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--cache-dir', type=str, default='/tmp/cycle4_smd_eval_cache')
    args = ap.parse_args()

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
                    f"cycle4={row['timing_s']['all_cycle4_analyses_s']}s",
                    flush=True,
                )

    rows = [json.loads((cache_dir / f'{m}.json').read_text()) for m in args.machines]
    summary = aggregate_all(rows, elapsed_s=time.perf_counter() - t0)
    OUT.write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == '__main__':
    s = main()
    print(json.dumps(s['totals'], indent=2))
