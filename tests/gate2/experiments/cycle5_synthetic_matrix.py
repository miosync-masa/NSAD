"""Cycle 5 Controlled Mechanism Matrix (Short-Dwell Causal Regime Ring & Adaptive Compute Allocator).

Evaluates the two core Cycle 5 (`v5`) mathematical mechanisms on controlled high-dimensional
(`d = 40 > W = 32`) synthetic benchmarks BEFORE running exploratory-4 SMD evaluation:

  1. **Short-Dwell Multi-Regime High-Dim Diagnosis (`d = 40`, `K = 3`, dwell `8–12` frames)**:
     Compares `A_fixed`, `B_shrinkage`, `C_adaptive_window`, `D_multiresolution` (`v4`),
     and `E_regime_ring_multiresolution` (`v5`, `CausalRegimeRingBuffer` / `CausalRegimeStreamIndex`)
     across 7 controlled probes:
       - `S0_healthy_short_dwell_switching` (transition-chord & cross-regime mixing false alarms)
       - `S1_post_fault_afterglow_immunity` (two-tier clean-ring self-poisoning defense)
       - `S2_intermittent_regime1_coupling_swap` (regime-specific coupling fault across disjoint visits)
       - `S3_single_visit_8frame_variance_burst` (anti-dilution of acute single-visit bursts)
       - `S4_single_visit_hf_chatter_splice_safe` (splice-safe 1-lag dynamics)
       - `S5_moderate_single_pair_decouple_short_dwell` (1/780 pair sensitivity under short dwell)
       - `S6_reverse_cov_mutation_short_dwell` (reverse cross-regime absorption defense `(mu_1, Sigma_2)`)

  2. **Weak & Sub-Slack Drift Adaptive Compute Allocation (`d = 40`, `20` weak `1^perp` episodes)**:
     Compares `A_fixed`, `B_ewma`, `C_ewma_plus_frozen_accum`, `D_budgeted_audit` (`v4`),
     and `E_adaptive_allocator` (`v5`, Coarse Block-Mean Exact Whitened Scout + Frozen Sub-Slack
     Multi-Block Integrator + Causal Token-Bucket Allocator) under AR(1) (`phi = 0.72`) and a
     static `+0.80 sigma` plateau offset, reporting honest `equivalent_od2_compute_fraction`
     (`stage2_active_fraction + coarse_scout_od2_fraction`) and head-to-head budget curves.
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
    CausalRegimeStreamIndex,
    RegimeMoments,
    SpatialMomentDiagnosis,
    TwoStageOrthoCUSUM,
    compute_budget_capture_curve,
)
from lambda3_detector.gate2.direct_structural import DEVIATION  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent / 'cycle5_synthetic_matrix.json'

SEED = 20261209
D_HIGH = 40
W_SHORT = 32
W_LONG = 80
AR_PHI = 0.72
N_TRIALS = 20


def _high_dim_cov(d: int, rho_even: float, rho_odd: float, scale: float) -> np.ndarray:
    """Block-Toeplitz covariance over 8 physical 5-sensor subsystems (`d = 40`)."""
    R = np.eye(d, dtype=np.float64)
    for blk in range(d // 5):
        rho = rho_even if (blk % 2 == 0) else rho_odd
        s0 = blk * 5
        for i in range(s0, s0 + 5):
            for j in range(s0, s0 + 5):
                if i != j:
                    R[i, j] = rho ** abs(i - j)
    return (scale * scale) * R


def _sim_ar_visit(
    n: int,
    mu: np.ndarray,
    L_chol: np.ndarray,
    rng: np.random.Generator,
    prev_end_x: np.ndarray | None = None,
    slew_frames: int = 2,
) -> np.ndarray:
    sc = np.sqrt(1.0 - AR_PHI * AR_PHI)
    eps = rng.standard_normal((n, len(mu))) @ L_chol.T
    out = np.empty((n, len(mu)), dtype=np.float64)
    z = rng.standard_normal(len(mu)) @ L_chol.T
    for t in range(n):
        z = AR_PHI * z + sc * eps[t]
        out[t] = mu + z
    if prev_end_x is not None and slew_frames > 0 and n > slew_frames + 2:
        for s in range(slew_frames):
            w_new = float(s + 1) / float(slew_frames + 1)
            out[s] = (1.0 - w_new) * prev_end_x + w_new * out[s]
    return out


def run_exp1_short_dwell_regime_ring(rng: np.random.Generator) -> dict:
    """Compare Estimators A, B, C, D (v4) vs E_regime_ring_multiresolution (v5) under 8-12f dwell."""
    d = D_HIGH
    means = np.vstack(
        [
            np.full(d, -2.2, dtype=np.float64),
            np.linspace(-0.6, 0.6, d, dtype=np.float64),
            np.full(d, +2.2, dtype=np.float64),
        ]
    )
    cov0 = _high_dim_cov(d, rho_even=0.86, rho_odd=0.78, scale=0.75)
    cov1 = _high_dim_cov(d, rho_even=0.82, rho_odd=-0.65, scale=1.05)
    cov2 = _high_dim_cov(d, rho_even=-0.60, rho_odd=0.84, scale=1.30)
    covs = np.stack([cov0, cov1, cov2], axis=0)
    chols = [np.linalg.cholesky(covs[k]) for k in range(3)]
    moments = RegimeMoments.from_means_covs(means, covs)

    def gen_switching_stream(
        n_visits: int,
        dwell_range: Tuple[int, int] = (9, 13),
        slew_frames: int = 2,
    ) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int, int]]]:
        xs: List[np.ndarray] = []
        rs: List[np.ndarray] = []
        visits: List[Tuple[int, int, int]] = []
        cur_t = 0
        prev_x = None
        for v in range(n_visits):
            k = v % 3
            dw = int(rng.integers(dwell_range[0], dwell_range[1] + 1))
            seg = _sim_ar_visit(dw, means[k], chols[k], rng, prev_end_x=prev_x, slew_frames=slew_frames)
            xs.append(seg)
            rs.append(np.full(dw, k, dtype=np.int32))
            visits.append((cur_t, cur_t + dw - 1, k))
            cur_t += dw
            prev_x = seg[-1].copy()
        return np.vstack(xs), np.concatenate(rs), visits

    # Build rapid-switching normal reference training stream (~3,600 frames across ~330 visits)
    X_tr, r_tr, _ = gen_switching_stream(330)
    ref_short = [X_tr[s : s + W_SHORT] for s in range(0, len(X_tr) - W_SHORT + 1, W_SHORT)]
    reg_short = [r_tr[s : s + W_SHORT] for s in range(0, len(r_tr) - W_SHORT + 1, W_SHORT)]
    ref_long = [X_tr[s : s + W_LONG] for s in range(0, len(X_tr) - W_LONG + 1, W_SHORT)]
    reg_long = [r_tr[s : s + W_LONG] for s in range(0, len(r_tr) - W_LONG + 1, W_SHORT)]

    models = {
        'A_fixed': SpatialMomentDiagnosis(
            moments=moments, estimator_mode='A_fixed', base_window_size=W_SHORT
        ).fit(ref_short, reference_regimes=reg_short),
        'B_shrinkage': SpatialMomentDiagnosis(
            moments=moments, estimator_mode='B_shrinkage', base_window_size=W_SHORT
        ).fit(ref_short, reference_regimes=reg_short),
        'C_adaptive_window': SpatialMomentDiagnosis(
            moments=moments, estimator_mode='C_adaptive_window', base_window_size=W_SHORT
        ).fit(ref_long, reference_regimes=reg_long),
        'D_multiresolution': SpatialMomentDiagnosis(
            moments=moments,
            estimator_mode='D_multiresolution',
            base_window_size=W_SHORT,
            long_window_size=W_LONG,
        ).fit(ref_short, reference_regimes=reg_short, long_reference_windows=ref_long, long_reference_regimes=reg_long),
        'E_regime_ring_multiresolution': SpatialMomentDiagnosis(
            moments=moments,
            estimator_mode='E_regime_ring_multiresolution',
            base_window_size=W_SHORT,
            long_window_size=W_LONG,
            ring_saddle_frames=2,
        ).fit([X_tr], reference_regimes=[r_tr]),
    }

    def evaluate_probe(build_trial_fn) -> dict:
        out = {
            m: {
                'any_dev': 0,
                'structural_vct_dev': 0,
                'mixed_window_count': 0,
                'path_b': {'location': 0, 'variance': 0, 'coupling': 0, 'temporal': 0},
            }
            for m in models
        }
        for tr_i in range(N_TRIALS):
            X_te, r_te, clean_bg, ep_a, eval_t, target_k, prev_k = build_trial_fn(tr_i, rng)
            ws = max(0, eval_t + 1 - W_SHORT)
            ls = max(0, eval_t + 1 - W_LONG)
            win32 = X_te[ws : eval_t + 1]
            reg32 = r_te[ws : eval_t + 1]
            win80 = X_te[ls : eval_t + 1]
            reg80 = r_te[ls : eval_t + 1]

            ring_idx = CausalRegimeStreamIndex(
                X_te,
                r_te,
                n_regimes=3,
                short_capacity=W_SHORT,
                long_capacity=W_LONG,
                clean_background_mask=clean_bg,
                saddle_frames=2,
            )
            rq = ring_idx.query_at(target_k, eval_t=eval_t, episode_start=ep_a, moments=moments)

            for m_name, sp in models.items():
                if m_name in ('A_fixed', 'B_shrinkage'):
                    v = sp.diagnose(win32, regimes=reg32, prev_stable_regime=prev_k)
                elif m_name == 'C_adaptive_window':
                    v = sp.diagnose(win80, regimes=reg80, prev_stable_regime=prev_k)
                elif m_name == 'D_multiresolution':
                    v = sp.diagnose(
                        win32,
                        regimes=reg32,
                        long_window=win80,
                        long_regimes=reg80,
                        prev_stable_regime=prev_k,
                    )
                else:
                    v = sp.diagnose(
                        win32,
                        regimes=reg32,
                        ring_query=rq,
                        prev_stable_regime=prev_k,
                    )

                if v.is_mixed_regime_window:
                    out[m_name]['mixed_window_count'] += 1
                if v.outcome == DEVIATION:
                    out[m_name]['any_dev'] += 1
                    all_c = set(v.deviated_components_a) | set(v.deviated_components_b)
                    if all_c & {'variance', 'coupling', 'temporal'}:
                        out[m_name]['structural_vct_dev'] += 1
                    for c in v.deviated_components_b:
                        out[m_name]['path_b'][c] += 1
        return out

    # S0: Healthy short-dwell switching (target: last visit to regime 1)
    def p_s0(i, g):
        X_s, r_s, vis = gen_switching_stream(36)
        v_s, v_e, k = [v for v in vis if v[2] == 1][-1]
        prev_k = vis[[idx for idx, v in enumerate(vis) if v[0] == v_s][0] - 1][2]
        return X_s, r_s, np.ones(len(X_s), dtype=bool), v_s, v_e, k, prev_k

    # S1: Post-fault afterglow immunity (prior regime-1 visit had severe fault & clean_bg=False;
    #     current regime-1 visit is completely healthy!)
    def p_s1(i, g):
        X_s, r_s, vis = gen_switching_stream(36)
        clean_bg = np.ones(len(X_s), dtype=bool)
        r1_vis = [v for v in vis if v[2] == 1]
        fa, fb, _ = r1_vis[-2]
        X_s[fa : fb + 1, 2] *= 6.0
        X_s[fa : fb + 1, [0, 10]] = X_s[fa : fb + 1, [10, 0]]
        clean_bg[fa : fb + 1] = False
        v_s, v_e, k = r1_vis[-1]
        return X_s, r_s, clean_bg, v_s, v_e, k, 0

    # S2: Intermittent regime-1 coupling swap (0 <-> 10 swapped ONLY during regime-1 visits)
    def p_s2(i, g):
        X_s, r_s, vis = gen_switching_stream(36)
        r1_vis = [v for v in vis if v[2] == 1]
        for va, vb, _ in r1_vis[-8:]:
            f0 = X_s[va : vb + 1, 0] - means[1, 0]
            f10 = X_s[va : vb + 1, 10] - means[1, 10]
            X_s[va : vb + 1, 0] = means[1, 0] + f10
            X_s[va : vb + 1, 10] = means[1, 10] + f0
        ep_a = r1_vis[-8][0]
        v_s, v_e, k = r1_vis[-1]
        return X_s, r_s, np.ones(len(X_s), dtype=bool), ep_a, v_e, k, 0

    # S3: Single-visit 8-frame acute variance burst on sensor 4 in final regime-1 visit
    def p_s3(i, g):
        X_s, r_s, vis = gen_switching_stream(36)
        v_s, v_e, k = [v for v in vis if v[2] == 1][-1]
        b_start = max(v_s + 2, v_e - 7)
        X_s[b_start : v_e + 1, 4] = means[1, 4] + 3.6 * (X_s[b_start : v_e + 1, 4] - means[1, 4])
        return X_s, r_s, np.ones(len(X_s), dtype=bool), v_s, v_e, k, 0

    # S4: Single-visit sign-alternating HF chatter on sensor 7 in final regime-1 visit
    def p_s4(i, g):
        X_s, r_s, vis = gen_switching_stream(36, dwell_range=(11, 13))
        v_s, v_e, k = [v for v in vis if v[2] == 1][-1]
        sl = slice(v_s + 2, v_e + 1)
        m7 = X_s[sl, 7].mean()
        X_s[sl, 7] = m7 + ((-1.0) ** np.arange(v_e - (v_s + 2) + 1)) * (X_s[sl, 7] - m7)
        return X_s, r_s, np.ones(len(X_s), dtype=bool), v_s, v_e, k, 0

    # S5: Single-pair decoupling (pair (0, 1) out of 780 pairs) during regime-1 visits
    def p_s5(i, g):
        X_s, r_s, vis = gen_switching_stream(36)
        r1_vis = [v for v in vis if v[2] == 1]
        for va, vb, _ in r1_vis[-8:]:
            m_len = vb - va + 1
            X_s[va : vb + 1, 1] = means[1, 1] + np.sqrt(cov1[1, 1]) * g.standard_normal(m_len)
        ep_a = r1_vis[-8][0]
        _, v_e, k = r1_vis[-1]
        return X_s, r_s, np.ones(len(X_s), dtype=bool), ep_a, v_e, k, 0

    # S6: Reverse covariance mutation in regime 1 (mean stays at mu_1, covariance mutates to cov_2!)
    def p_s6(i, g):
        X_s, r_s, vis = gen_switching_stream(36, dwell_range=(12, 15))
        r1_vis = [v for v in vis if v[2] == 1]
        for va, vb, _ in r1_vis[-3:]:
            m_len = vb - va + 1
            X_s[va : vb + 1] = _sim_ar_visit(m_len, means[1], chols[2], g)
        ep_a = r1_vis[-3][0]
        _, v_e, k = r1_vis[-1]
        return X_s, r_s, np.ones(len(X_s), dtype=bool), ep_a, v_e, k, 1

    probes = {
        'S0_healthy_short_dwell_switching': evaluate_probe(p_s0),
        'S1_post_fault_afterglow_immunity': evaluate_probe(p_s1),
        'S2_intermittent_regime1_coupling_swap': evaluate_probe(p_s2),
        'S3_single_visit_8frame_variance_burst': evaluate_probe(p_s3),
        'S4_single_visit_hf_chatter_splice_safe': evaluate_probe(p_s4),
        'S5_moderate_single_pair_decouple_short_dwell': evaluate_probe(p_s5),
        'S6_reverse_cov_mutation_short_dwell': evaluate_probe(p_s6),
    }
    return {
        'n_trials': N_TRIALS,
        'd': d,
        'K': 3,
        'dwell_frames_range': [9, 13],
        'W_short': W_SHORT,
        'W_long': W_LONG,
        'probes': probes,
    }


def run_exp2_adaptive_weak_drift_allocation(rng: np.random.Generator) -> dict:
    """Compare Wakeup Modes A–E and head-to-head D vs E compute-recall curves on 20 weak drifts."""
    d = D_HIGH
    cov = np.eye(d, dtype=np.float64) * 1.35
    for blk in range(0, 20, 2):
        cov[blk, blk] = cov[blk + 1, blk + 1] = 1.60
        cov[blk, blk + 1] = cov[blk + 1, blk] = 1.60 * 0.965
    L_chol = np.linalg.cholesky(cov)
    mu = np.zeros(d, dtype=np.float64)
    moments = RegimeMoments.from_means_covs(mu[None, :], cov[None, :, :])

    ref_blocks = [_sim_ar_visit(1800, mu, L_chol, rng, slew_frames=0) for _ in range(6)]
    ts = TwoStageOrthoCUSUM().fit(ref_blocks, moments=moments)

    n_test = 12000
    X_te = _sim_ar_visit(n_test, mu, L_chol, rng, slew_frames=0)
    # Persistent static baseline step offset on uncorrelated sensor 30
    X_te[100:, 30] += 0.80

    # Inject 20 weak correlated `1^perp` opposing drifts (10 moderate + 10 sub-slack)
    episodes: List[Tuple[int, int]] = []
    tiers: List[str] = []
    for ep_i in range(20):
        s = 420 + ep_i * 560
        e = s + 63  # 64-frame drift
        pair_c = 2 * (ep_i % 10)
        if ep_i % 2 == 0:
            # Sub-slack weak drift (marginal +0.09 -> +0.18 sigma)
            ramp = np.linspace(0.09, 0.18, e - s + 1)
            tiers.append('subslack_ultra_weak')
        else:
            # Moderate weak drift (marginal +0.15 -> +0.26 sigma)
            ramp = np.linspace(0.15, 0.26, e - s + 1)
            tiers.append('moderate_weak')
        X_te[s : e + 1, pair_c] += ramp
        X_te[s : e + 1, pair_c + 1] -= ramp
        episodes.append((s, e))

    mode_comparison: Dict[str, dict] = {}
    for wm in WAKEUP_MODES:
        res = ts.score_series(
            X_te,
            lookback_prefix=ref_blocks[-1][-64:],
            wakeup_mode=wm,
            extra_silent_audit_budget=0.05 if wm == 'D_budgeted_audit' else 0.0,
        )
        cap_all = sum(1 for a, b in episodes if bool(np.any(res.flagged[a : b + 1])))
        cap_sub = sum(
            1
            for idx, (a, b) in enumerate(episodes)
            if tiers[idx] == 'subslack_ultra_weak' and bool(np.any(res.flagged[a : b + 1]))
        )
        cap_mod = sum(
            1
            for idx, (a, b) in enumerate(episodes)
            if tiers[idx] == 'moderate_weak' and bool(np.any(res.flagged[a : b + 1]))
        )
        s2_cap = sum(1 for a, b in episodes if bool(np.any(res.stage2_flagged[a : b + 1])))
        mode_comparison[wm] = {
            'stage2_active_fraction': round(res.stage2_active_fraction, 4),
            'coarse_scout_od2_fraction': round(res.coarse_scout_od2_fraction, 4),
            'equivalent_od2_compute_fraction': round(res.equivalent_od2_compute_fraction, 4),
            'silent_audit_fraction': round(float(res.audit_only_evaluated_mask.mean()), 4),
            'stage2_capture': int(s2_cap),
            'subslack_weak_capture_out_of_10': int(cap_sub),
            'moderate_weak_capture_out_of_10': int(cap_mod),
            'total_capture_out_of_20': int(cap_all),
            'capture_rate': round(cap_all / 20.0, 4),
            'frozen_cumulative_ledger_end': round(float(res.frozen_cumulative_ledger[-1]), 2),
        }

    budgets = (0.0, 0.03, 0.06, 0.10, 0.15, 0.20, 0.30, 0.50, 0.80)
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
        'n_test_frames': n_test,
        'n_episodes': len(episodes),
        'n_subslack_ultra_weak': 10,
        'n_moderate_weak': 10,
        'wakeup_modes': mode_comparison,
        'budget_capture_curve_v4_D_budgeted_audit': curve_d,
        'budget_capture_curve_v5_E_adaptive_allocator': curve_e,
    }


def main() -> dict:
    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED)
    exp1 = run_exp1_short_dwell_regime_ring(rng)
    exp2 = run_exp2_adaptive_weak_drift_allocation(rng)
    summary = {
        'version': 'cycle5_v5_synthetic_mechanism_matrix',
        'exp1_short_dwell_regime_ring_d40': exp1,
        'exp2_adaptive_weak_drift_allocation': exp2,
        'elapsed_s': round(time.perf_counter() - t0, 2),
    }
    OUT.write_text(json.dumps(summary, indent=2))

    print('=== EXP 1: Short-Dwell Multi-Regime High-Dim Diagnosis (d=40, K=3, dwell=9..13f, 20 trials) ===')
    for p_name, p_res in exp1['probes'].items():
        parts = []
        for m in (
            'A_fixed',
            'B_shrinkage',
            'C_adaptive_window',
            'D_multiresolution',
            'E_regime_ring_multiresolution',
        ):
            r = p_res[m]
            b = r['path_b']
            short_m = m.split('_')[0]
            parts.append(
                f"{short_m}:dev={r['any_dev']:2d}(vct={r['structural_vct_dev']:2d},mix={r['mixed_window_count']:2d},"
                f"B={b['location']}/{b['variance']}/{b['coupling']}/{b['temporal']})"
            )
        print(f'  {p_name:<45} -> ' + ' | '.join(parts))

    print('\n=== EXP 2: Weak & Sub-Slack Drift Adaptive Compute Allocation (20 episodes) ===')
    for wm, wr in exp2['wakeup_modes'].items():
        print(
            f"  {wm:<28} -> s2_act={wr['stage2_active_fraction']:.4f}, "
            f"od2_equiv={wr['equivalent_od2_compute_fraction']:.4f}, "
            f"cap={wr['total_capture_out_of_20']}/20 "
            f"(subslack={wr['subslack_weak_capture_out_of_10']}/10, mod={wr['moderate_weak_capture_out_of_10']}/10), "
            f"ledger={wr['frozen_cumulative_ledger_end']}"
        )
    print('  Head-to-Head Budget Curves (v4 Mode D vs v5 Mode E):')
    for pd, pe in zip(
        exp2['budget_capture_curve_v4_D_budgeted_audit'],
        exp2['budget_capture_curve_v5_E_adaptive_allocator'],
    ):
        print(
            f"    extra={pd['extra_silent_budget_requested']:.2f} | "
            f"v4_D: od2={pd['realized_equivalent_od2_compute_fraction']:.4f} cap={pd['total_two_stage_capture']:2d}/20 | "
            f"v5_E: od2={pe['realized_equivalent_od2_compute_fraction']:.4f} (s2={pe['realized_stage2_active_fraction']:.4f}) "
            f"cap={pe['total_two_stage_capture']:2d}/20 (subslack_conf={pe['subslack_confirmed_capture']:2d})"
        )
    return summary


if __name__ == '__main__':
    main()
