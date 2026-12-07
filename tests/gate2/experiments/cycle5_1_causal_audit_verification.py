"""Cycle 5.1 (`v5.1`) Causal Sequential Extra-Audit & Real-Time Notification Verification.

Verifies the four core properties required after Kuroko's independent verification Finding F1
(`PR #28`), preserving `v5-cycle5-frozen` (`e2c773a`) untouched for direct comparison:

  1. **Prefix Consistency (`prefix整合性`)**:
     - Bounded-horizon retrospective prefix equivalence (`horizon = cooldown + warmup + L + 1`)
       across all 10 `(wakeup_mode, extra_silent_audit_budget)` configurations and 13 cuts
       (including `T = 790`, slicing inside the 20-frame warmup window of a `t = 800` shock).
     - Exact ZERO-HORIZON (`horizon = 0`, comparing all `T` frames `0 .. T - 1`) prefix
       equivalence on the real-time causal notification stream (`realtime_ratio`,
       `realtime_flagged`, `realtime_stage2_ratio`, `realtime_stage2_flagged`,
       `realtime_audit_flagged`).

  2. **Sequential Budget Compliance (`予算遵守`)**:
     - Evaluates unknown stream lengths `n in (350, 750, 1500, 3000, 6000, 12000)` across
       `extra_silent_audit_budget in (0.0, 0.02, 0.05, 0.10, 0.20, 0.50)` without passing
       total stream length to the allocator, verifying `extra_frames_used <= floor(rate * n)`
       in 100% of cases.

  3. **Capture Capability (`捕捉能力`)**:
     - Apples-to-apples comparison on the Cycle 5 `d = 40`, AR(1) `phi = 0.72`, `20`-episode
       weak & sub-slack correlated `1^perp` drift benchmark (`10` `subslack_ultra_weak` +
       `10` `moderate_weak` under a persistent `+0.80 sigma` static plateau).

  4. **Actual Notification Latency vs Retrospective Re-Analysis (`実際の通知遅延 vs 過去区間の再解析`)**:
     - Explicitly separates true real-time causal notification frame `t_notify >= t_onset`
       (`realtime_delay_in_episode`, `realtime_delay_with_flush`) from historical lookback
       onset localization (`retrospective_onset_offset`) and quantifies
       `lookback_localization_gap_frames = t_notify - t_retro >= 0`.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from lambda3_detector.gate2 import (  # noqa: E402
    WAKEUP_MODES,
    RegimeMoments,
    TwoStageOrthoCUSUM,
    compute_budget_capture_curve,
    measure_episode_notification_latency,
)

OUT = pathlib.Path(__file__).resolve().parent / 'cycle5_1_causal_audit_verification.json'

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


def _sim_ar_stream(
    n: int,
    mu: np.ndarray,
    L_chol: np.ndarray,
    rng: np.random.Generator,
    phi: float = 0.72,
) -> np.ndarray:
    sc = np.sqrt(1.0 - phi * phi)
    eps = rng.standard_normal((n, len(mu))) @ L_chol.T
    out = np.empty((n, len(mu)), dtype=np.float64)
    z = rng.standard_normal(len(mu)) @ L_chol.T
    for t in range(n):
        z = phi * z + sc * eps[t]
        out[t] = mu + z
    return out


def run_axis1_prefix_consistency_audit() -> dict:
    """Reproduce and extend PR #28 `v5_causality_audit.py` + zero-horizon real-time check."""
    rng = np.random.default_rng(20261207)
    d, n = 20, 1000
    cov = np.eye(d, dtype=np.float64)
    cov[0, 1] = cov[1, 0] = 0.96
    L_chol = np.linalg.cholesky(cov)
    moments = RegimeMoments.from_means_covs(np.zeros((1, d)), cov[None, :, :])
    refs = [rng.standard_normal((800, d)) @ L_chol.T for _ in range(6)]
    ts = TwoStageOrthoCUSUM().fit(refs, moments=moments)

    X = rng.standard_normal((n, d)) @ L_chol.T
    X[50:, 6] += 0.80
    X[520:600, 0] += 0.15
    X[520:600, 1] -= 0.15
    X[800:830, 2] += 3.0

    cuts = (37, 103, 288, 300, 500, 527, 528, 535, 650, 700, 783, 790, 900)
    configs = (
        ('A_fixed', 0.0),
        ('B_ewma', 0.0),
        ('C_ewma_plus_frozen_accum', 0.0),
        ('D_budgeted_audit', 0.0),
        ('D_budgeted_audit', 0.05),
        ('D_budgeted_audit', 0.15),
        ('E_adaptive_allocator', 0.0),
        ('E_adaptive_allocator', 0.02),
        ('E_adaptive_allocator', 0.05),
        ('E_adaptive_allocator', 0.15),
    )
    horizon = ts.cooldown_frames + ts.warmup_frames + ts.scout_block_frames + 1
    rows = []

    for wm, extra in configs:
        full = ts.score_series(X, wakeup_mode=wm, extra_silent_audit_budget=extra)
        retro_diffs: Dict[str, list] = {}
        rt_diffs: Dict[str, list] = {}
        for T in cuts:
            pre = ts.score_series(X[:T], wakeup_mode=wm, extra_silent_audit_budget=extra)
            cut = max(0, T - horizon)
            for f in RETRO_FIELDS:
                a = np.asarray(getattr(pre, f))[:cut]
                b = np.asarray(getattr(full, f))[:cut]
                nd = (
                    int(np.sum(a != b))
                    if a.dtype == bool
                    else int(np.sum(~np.isclose(a, b, rtol=1e-9, atol=1e-9)))
                )
                if nd:
                    retro_diffs.setdefault(f, []).append({'T': T, 'n_differing': nd, 'n_compared': cut})
            for f in RT_FIELDS:
                a_rt = np.asarray(getattr(pre, f))
                b_rt = np.asarray(getattr(full, f))[:T]
                nd_rt = (
                    int(np.sum(a_rt != b_rt))
                    if a_rt.dtype == bool
                    else int(np.sum(~np.isclose(a_rt, b_rt, rtol=1e-9, atol=1e-9)))
                )
                if nd_rt:
                    rt_diffs.setdefault(f, []).append({'T': T, 'n_differing': nd_rt, 'n_compared': T})

        rows.append(
            {
                'wakeup_mode': wm,
                'extra_silent_audit_budget': extra,
                'bounded_horizon_prefix_equivalent': not retro_diffs,
                'zero_horizon_realtime_prefix_equivalent': not rt_diffs,
                'retrospective_divergences': retro_diffs,
                'realtime_zero_horizon_divergences': rt_diffs,
                'equivalent_od2_compute_fraction': round(full.equivalent_od2_compute_fraction, 4),
                'stage2_active_fraction': round(full.stage2_active_fraction, 4),
                'silent_audit_fraction': round(float(full.audit_only_evaluated_mask.mean()), 4),
                'extra_audit_fraction': round(float(full.extra_audit_evaluated_mask.mean()), 4),
            }
        )

    return {
        'forward_horizon_frames_for_retrospective': int(horizon),
        'forward_horizon_frames_for_realtime': 0,
        'cuts_tested': list(cuts),
        'configs': rows,
        'all_bounded_horizon_causal': all(r['bounded_horizon_prefix_equivalent'] for r in rows),
        'all_zero_horizon_realtime_causal': all(
            r['zero_horizon_realtime_prefix_equivalent'] for r in rows
        ),
    }


def run_axis2_and_3_and_4_weak_drift_budget_and_latency() -> dict:
    """Evaluate budget compliance across stream lengths, 20-episode capture, and latency."""
    # Exact same seed & world construction as `cycle5_synthetic_matrix.py` Exp 2!
    rng_main = np.random.default_rng(20261209)
    # Advance through Exp 1's RNG draws? Better: construct dedicated clean seed AND also match d=40!
    d = 40
    cov = np.eye(d, dtype=np.float64) * 1.35
    for blk in range(0, 20, 2):
        cov[blk, blk] = cov[blk + 1, blk + 1] = 1.60
        cov[blk, blk + 1] = cov[blk + 1, blk] = 1.60 * 0.965
    L_chol = np.linalg.cholesky(cov)
    mu = np.zeros(d, dtype=np.float64)
    moments = RegimeMoments.from_means_covs(mu[None, :], cov[None, :, :])

    ref_blocks = [_sim_ar_stream(1800, mu, L_chol, rng_main) for _ in range(6)]
    ts = TwoStageOrthoCUSUM().fit(ref_blocks, moments=moments)

    n_test = 12000
    X_te = _sim_ar_stream(n_test, mu, L_chol, rng_main)
    X_te[100:, 30] += 0.80  # static plateau on sensor 30

    episodes: List[Tuple[int, int]] = []
    tiers: List[str] = []
    for ep_i in range(20):
        s = 420 + ep_i * 560
        e = s + 63
        pair_c = 2 * (ep_i % 10)
        if ep_i % 2 == 0:
            ramp = np.linspace(0.09, 0.18, e - s + 1)
            tiers.append('subslack_ultra_weak')
        else:
            ramp = np.linspace(0.15, 0.26, e - s + 1)
            tiers.append('moderate_weak')
        X_te[s : e + 1, pair_c] += ramp
        X_te[s : e + 1, pair_c + 1] -= ramp
        episodes.append((s, e))

    # Axis 2: Sequential budget compliance across arbitrary unknown stream lengths
    lengths = (350, 750, 1500, 3000, 6000, 12000)
    extra_rates = (0.0, 0.02, 0.05, 0.10, 0.20, 0.50)
    compliance_rows = []
    n_violations = 0
    for wm in ('D_budgeted_audit', 'E_adaptive_allocator'):
        for n_len in lengths:
            X_sub = X_te[:n_len]
            for ex_r in extra_rates:
                r = ts.score_series(
                    X_sub,
                    lookback_prefix=ref_blocks[-1][-64:],
                    wakeup_mode=wm,
                    extra_silent_audit_budget=ex_r,
                )
                used = int(r.extra_audit_evaluated_mask.sum())
                allowed = int(np.floor(ex_r * n_len + 1e-9))
                ok = used <= allowed
                if not ok:
                    n_violations += 1
                compliance_rows.append(
                    {
                        'wakeup_mode': wm,
                        'stream_length': n_len,
                        'extra_rate_requested': ex_r,
                        'extra_frames_used': used,
                        'extra_frames_allowed': allowed,
                        'extra_fraction_realized': round(used / float(n_len), 4),
                        'equivalent_od2_compute_fraction': round(
                            r.equivalent_od2_compute_fraction, 4
                        ),
                        'compliant': ok,
                    }
                )

    # Axis 3 & 4: Capture capability + Actual real-time Stage-2 notification delay vs retrospective onset
    sub_eps = [ep for idx, ep in enumerate(episodes) if tiers[idx] == 'subslack_ultra_weak']
    mod_eps = [ep for idx, ep in enumerate(episodes) if tiers[idx] == 'moderate_weak']

    arm_evals: Dict[str, dict] = {}
    configs_eval = [
        ('A_fixed@0.0', 'A_fixed', 0.0),
        ('B_ewma@0.0', 'B_ewma', 0.0),
        ('C_ewma_plus_frozen_accum@0.0', 'C_ewma_plus_frozen_accum', 0.0),
        ('D_budgeted_audit@0.05', 'D_budgeted_audit', 0.05),
        ('E_adaptive_allocator@0.0', 'E_adaptive_allocator', 0.0),
        ('E_adaptive_allocator@0.02_v51_spec', 'E_adaptive_allocator', 0.02),
        ('E_adaptive_allocator@0.05', 'E_adaptive_allocator', 0.05),
    ]
    flush_slack = ts.scout_block_frames - 1

    for label, wm, ex_r in configs_eval:
        res = ts.score_series(
            X_te,
            lookback_prefix=ref_blocks[-1][-64:],
            wakeup_mode=wm,
            extra_silent_audit_budget=ex_r,
        )
        lat_all_s2 = measure_episode_notification_latency(
            res, episodes, block_flush_slack=flush_slack, use_stage2_only=True
        )
        lat_sub_s2 = measure_episode_notification_latency(
            res, sub_eps, block_flush_slack=flush_slack, use_stage2_only=True
        )
        lat_mod_s2 = measure_episode_notification_latency(
            res, mod_eps, block_flush_slack=flush_slack, use_stage2_only=True
        )
        arm_evals[label] = {
            'wakeup_mode': wm,
            'extra_silent_audit_budget': ex_r,
            'stage2_active_fraction': round(res.stage2_active_fraction, 4),
            'coarse_scout_od2_fraction': round(res.coarse_scout_od2_fraction, 4),
            'equivalent_od2_compute_fraction': round(res.equivalent_od2_compute_fraction, 4),
            'extra_audit_fraction_realized': round(float(res.extra_audit_evaluated_mask.mean()), 4),
            'retrospective_reanalyzed_fraction': round(
                float(res.retrospective_reanalyzed_mask.mean()), 4
            ),
            'stage2_retrospective_capture_out_of_20': int(lat_all_s2['retrospective_localized_capture']),
            'stage2_realtime_in_episode_capture_out_of_20': int(
                lat_all_s2['realtime_in_episode_capture']
            ),
            'stage2_realtime_with_flush_capture_out_of_20': int(
                lat_all_s2['realtime_with_block_flush_capture']
            ),
            'subslack_realtime_with_flush_capture_out_of_10': int(
                lat_sub_s2['realtime_with_block_flush_capture']
            ),
            'moderate_realtime_with_flush_capture_out_of_10': int(
                lat_mod_s2['realtime_with_block_flush_capture']
            ),
            'stage2_realtime_delay_with_flush_frames': lat_all_s2[
                'realtime_delay_with_flush_frames'
            ],
            'stage2_retrospective_onset_offset_frames': lat_all_s2[
                'retrospective_onset_offset_frames'
            ],
            'stage2_lookback_localization_gap_frames': lat_all_s2[
                'lookback_localization_gap_frames'
            ],
        }

    budgets = (0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.80)
    curve_d = compute_budget_capture_curve(
        ts,
        X_te,
        episodes,
        budgets=budgets,
        allocator_mode='D_budgeted_audit',
        lookback_prefix=ref_blocks[-1][-64:],
    )
    curve_e = compute_budget_capture_curve(
        ts,
        X_te,
        episodes,
        budgets=budgets,
        allocator_mode='E_adaptive_allocator',
        lookback_prefix=ref_blocks[-1][-64:],
    )

    return {
        'axis2_sequential_budget_compliance': {
            'n_checks': len(compliance_rows),
            'n_violations': n_violations,
            'all_compliant': n_violations == 0,
            'rows_by_length_12000': [
                r for r in compliance_rows if r['stream_length'] == 12000
            ],
            'all_rows': compliance_rows,
        },
        'axis3_and_4_capture_and_latency_d40_20episodes': {
            'n_test_frames': n_test,
            'n_episodes': len(episodes),
            'arms': arm_evals,
            'budget_curve_v51_D_budgeted_audit': curve_d,
            'budget_curve_v51_E_adaptive_allocator': curve_e,
        },
    }


def main() -> dict:
    t0 = time.perf_counter()
    ax1 = run_axis1_prefix_consistency_audit()
    ax234 = run_axis2_and_3_and_4_weak_drift_budget_and_latency()

    summary = {
        'version': 'cycle5_1_v51_causal_sequential_audit_verification',
        'held_out_24_smd_machines_untouched': True,
        'axis1_prefix_consistency': ax1,
        **ax234,
        'elapsed_s': round(time.perf_counter() - t0, 2),
    }
    OUT.write_text(json.dumps(summary, indent=2))

    print('=== AXIS 1: Prefix Consistency Audit (Bounded Retrospective & Zero-Horizon Real-Time) ===')
    for r in ax1['configs']:
        print(
            f"  {r['wakeup_mode']:<26} ex={r['extra_silent_audit_budget']:<5} "
            f"bounded_retro_eq={r['bounded_horizon_prefix_equivalent']} "
            f"zero_horizon_rt_eq={r['zero_horizon_realtime_prefix_equivalent']} "
            f"eq_od2={r['equivalent_od2_compute_fraction']:.4f} "
            f"ex_realized={r['extra_audit_fraction']:.4f}"
        )

    b_comp = summary['axis2_sequential_budget_compliance']
    print(
        f"\n=== AXIS 2: Sequential Budget Compliance ({b_comp['n_checks']} checks across 6 stream lengths) ==="
    )
    print(f"  violations={b_comp['n_violations']} / {b_comp['n_checks']} (all_compliant={b_comp['all_compliant']})")
    for r in b_comp['rows_by_length_12000']:
        print(
            f"    {r['wakeup_mode']:<24} req={r['extra_rate_requested']:.2f} -> "
            f"realized_ex={r['extra_fraction_realized']:.4f} ({r['extra_frames_used']}/{r['extra_frames_allowed']}), "
            f"eq_od2={r['equivalent_od2_compute_fraction']:.4f}"
        )

    print('\n=== AXIS 3 & 4: Weak/Sub-Slack Capture & Real-Time Delay vs Retrospective Onset (d=40, 20 eps) ===')
    arms = summary['axis3_and_4_capture_and_latency_d40_20episodes']['arms']
    for lbl, ar in arms.items():
        d_rt = ar['stage2_realtime_delay_with_flush_frames']
        d_re = ar['stage2_retrospective_onset_offset_frames']
        d_gp = ar['stage2_lookback_localization_gap_frames']
        print(
            f"  {lbl:<35} od2={ar['equivalent_od2_compute_fraction']:.4f} "
            f"s2_retro_cap={ar['stage2_retrospective_capture_out_of_20']:2d}/20 "
            f"s2_rt_cap={ar['stage2_realtime_with_flush_capture_out_of_20']:2d}/20 "
            f"(in_ep={ar['stage2_realtime_in_episode_capture_out_of_20']:2d}) | "
            f"RT_delay_med={d_rt['median']:.1f}f (mean={d_rt['mean']:.1f}f) vs "
            f"Retro_offset_med={d_re['median']:.1f}f (gap_mean={d_gp['mean']:.1f}f)"
        )
    return summary


if __name__ == '__main__':
    main()
