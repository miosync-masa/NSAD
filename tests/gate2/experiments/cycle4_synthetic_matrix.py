"""Cycle 4 Controlled Mechanism Matrix (d=40 > W=32 High-Dim, Adaptive Wakeup, Multi-Reference).

Tests three core mathematical axes on controlled synthetic data BEFORE real-data evaluation:
  1. High-Dimensional Structural Diagnosis (`d = 40 > W = 32`, Estimators A / B / C / D):
     Separates covariance stabilization on clean/transition data from short-lived
     acute-anomaly dilution (`C_adaptive_window` W=80 vs `D_multiresolution` W_short=32, W_long=80)
     and shrinkage sensitivity trade-offs (`B_shrinkage` vs `A_fixed`).
  2. Adaptive Two-Stage CUSUM Wakeup Arms (A / B / C / D) & Budget-Recall Curve:
     Under a static `train -> test` baseline offset (+0.75 sigma on one channel,
     mimicking SMD plateau saturation), compares Stage-2 duty cycle and anomaly
     capture across A_fixed, B_ewma, C_ewma_plus_frozen_accum, and D_budgeted_audit,
     including silent-region recovery of correlated weak `1^perp` drifts.
  3. Multi-Reference Disagreement Ledger (Forward Hijack vs Reverse Absorption):
     Verifies that genuine coupling mutations toward another normal regime's
     covariance `(mu_0, Sigma_1)` are NEVER absorbed into CONSISTENT, while raw
     GMM deviations remain preserved without overwriting.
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
    RegimeMoments,
    SpatialMomentDiagnosis,
    TwoStageOrthoCUSUM,
    WAKEUP_MODES,
)
from lambda3_detector.gate2.direct_structural import DEVIATION  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent / 'cycle4_synthetic_matrix.json'

SEED = 20261208
D_HIGH = 40
W_SHORT = 32
W_LONG = 80  # 2 * D_HIGH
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


def _sim_ar(n: int, mu: np.ndarray, cov: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    L = np.linalg.cholesky(cov)
    sc = np.sqrt(1.0 - AR_PHI * AR_PHI)
    eps = rng.standard_normal((n, len(mu))) @ L.T
    out = np.empty((n, len(mu)), dtype=np.float64)
    z = rng.standard_normal(len(mu)) @ L.T
    for t in range(n):
        z = AR_PHI * z + sc * eps[t]
        out[t] = mu + z
    return out


def run_exp1_high_dim_estimators(rng: np.random.Generator) -> dict:
    """Compare A_fixed, B_shrinkage, C_adaptive_window, D_multiresolution at d=40 > W=32."""
    d = D_HIGH
    mu0 = np.full(d, -1.5, dtype=np.float64)
    mu1 = np.full(d, +1.5, dtype=np.float64)
    cov0 = _high_dim_cov(d, rho_even=0.85, rho_odd=0.80, scale=0.8)
    cov1 = _high_dim_cov(d, rho_even=0.82, rho_odd=-0.68, scale=1.0)
    moments = RegimeMoments.from_means_covs(
        np.vstack([mu0, mu1]), np.stack([cov0, cov1], axis=0)
    )

    # Generate 120 reference segments of length W_LONG (80) across both regimes
    ref_long: List[np.ndarray] = []
    ref_short: List[np.ndarray] = []
    for i in range(120):
        mu, cov = (mu0, cov0) if (i % 2 == 0) else (mu1, cov1)
        seg = _sim_ar(W_LONG, mu, cov, rng)
        ref_long.append(seg)
        ref_short.append(seg[-W_SHORT:])

    models = {
        'A_fixed': SpatialMomentDiagnosis(
            moments=moments, estimator_mode='A_fixed', base_window_size=W_SHORT
        ).fit(ref_short),
        'B_shrinkage': SpatialMomentDiagnosis(
            moments=moments, estimator_mode='B_shrinkage', base_window_size=W_SHORT
        ).fit(ref_short),
        'C_adaptive_window': SpatialMomentDiagnosis(
            moments=moments, estimator_mode='C_adaptive_window', base_window_size=W_SHORT
        ).fit(ref_long),
        'D_multiresolution': SpatialMomentDiagnosis(
            moments=moments,
            estimator_mode='D_multiresolution',
            base_window_size=W_SHORT,
            long_window_size=W_LONG,
        ).fit(ref_short, long_reference_windows=ref_long),
    }

    def eval_probe(probe_fn) -> dict:
        out = {
            m: {'any_dev': 0, 'path_a': {'location': 0, 'variance': 0, 'coupling': 0, 'temporal': 0},
                'path_b': {'location': 0, 'variance': 0, 'coupling': 0, 'temporal': 0}}
            for m in models
        }
        for tr_i in range(N_TRIALS):
            seg80, prev_k = probe_fn(tr_i, rng)
            win32 = seg80[-W_SHORT:]
            for m_name, diag in models.items():
                if m_name == 'C_adaptive_window':
                    v = diag.diagnose(seg80, prev_stable_regime=prev_k)
                elif m_name == 'D_multiresolution':
                    v = diag.diagnose(win32, long_window=seg80, prev_stable_regime=prev_k)
                else:
                    v = diag.diagnose(win32, prev_stable_regime=prev_k)
                out[m_name]['any_dev'] += int(v.outcome == DEVIATION)
                for c in v.deviated_components_a:
                    out[m_name]['path_a'][c] += 1
                for c in v.deviated_components_b:
                    out[m_name]['path_b'][c] += 1
        return out

    # H0: Clean stationary Regime 0 (false alarm check at d=40 > W=32)
    def p_h0_clean(i, rg):
        return _sim_ar(W_LONG, mu0, cov0, rg), 0

    # H1: Settled post-transition Regime 1 window (rank-deficiency over-detection test!)
    def p_h1_settled_post_transition(i, rg):
        return _sim_ar(W_LONG, mu1, cov1, rg), 0

    # H2: Sustained orthogonal sensor swap (0 <-> 5) across all 80 frames
    def p_h2_sustained_coupling_swap(i, rg):
        seg = _sim_ar(W_LONG, mu0, cov0, rg)
        f0 = seg[:, 0] - mu0[0]
        f5 = seg[:, 5] - mu0[5]
        seg[:, 0] = mu0[0] + f5
        seg[:, 5] = mu0[5] + f0
        return seg, 0

    # H3: Short-lived acute 8-frame variance burst on sensor 2 at end of 80-frame window
    #     (Tests long-window dilution in C_adaptive_window vs preservation in D_multiresolution!)
    def p_h3_acute_8frame_variance_burst(i, rg):
        seg = _sim_ar(W_LONG, mu0, cov0, rg)
        seg[-8:, 2] = mu0[2] + 3.8 * (seg[-8:, 2] - mu0[2])
        return seg, 0

    # H4: Short-lived acute 10-frame HF sign-alternating chatter on sensor 3
    def p_h4_acute_10frame_hf_chatter(i, rg):
        seg = _sim_ar(W_LONG, mu0, cov0, rg)
        alt = (-1.0) ** np.arange(10)
        seg[-10:, 3] = mu0[3] + alt * (seg[-10:, 3] - mu0[3])
        return seg, 0

    # H5: Moderate single-pair correlation weakening (pair (0,1) decoupled by mixing independent noise)
    #     (Separates B_shrinkage stabilization vs sensitivity attenuation!)
    def p_h5_moderate_single_pair_decouple(i, rg):
        seg = _sim_ar(W_LONG, mu0, cov0, rg)
        indep = rg.standard_normal(W_LONG) * np.sqrt(cov0[0, 0])
        seg[:, 0] = mu0[0] + 0.35 * (seg[:, 0] - mu0[0]) + np.sqrt(1.0 - 0.35**2) * indep
        return seg, 0

    return {
        'n_trials': N_TRIALS,
        'd': d,
        'W_short': W_SHORT,
        'W_long': W_LONG,
        'shrinkage_alpha_sample': {
            'B_alpha_a': round(models['B_shrinkage'].diagnose(ref_short[0]).shrinkage_alpha_a, 4),
            'B_alpha_b': round(models['B_shrinkage'].diagnose(ref_short[0]).shrinkage_alpha_b, 4),
        },
        'probes': {
            'H0_clean_stationary': eval_probe(p_h0_clean),
            'H1_settled_post_transition': eval_probe(p_h1_settled_post_transition),
            'H2_sustained_coupling_swap': eval_probe(p_h2_sustained_coupling_swap),
            'H3_acute_8frame_variance_burst': eval_probe(p_h3_acute_8frame_variance_burst),
            'H4_acute_10frame_hf_chatter': eval_probe(p_h4_acute_10frame_hf_chatter),
            'H5_moderate_single_pair_decouple': eval_probe(p_h5_moderate_single_pair_decouple),
        },
    }


def run_exp2_adaptive_wakeup_and_budget_curve(rng: np.random.Generator) -> dict:
    """Compare Wakeup Modes A/B/C/D under static train->test baseline offset + silent drift."""
    d = 12
    cov = np.eye(d, dtype=np.float64)
    # Tightly correlated pair (0, 1) with rho = 0.965 -> whitened Stage 2 has ~3.8x SNR gain!
    cov[0, 0] = cov[1, 1] = 1.0
    cov[0, 1] = cov[1, 0] = 0.965
    L = np.linalg.cholesky(cov)
    moments = RegimeMoments.from_means_covs(np.zeros((1, d)), cov[None, :, :])

    ref_blocks = [rng.standard_normal((800, d)) @ L.T for _ in range(6)]
    ts = TwoStageOrthoCUSUM().fit(ref_blocks, moments=moments)

    n_len = 1600
    fault_eps = [(320, 368), (680, 728), (1040, 1088), (1360, 1408)]
    n_reps = 5  # 5 * 4 = 20 independent episodes

    mode_stats = {
        wm: {'active_fracs': [], 'captured': 0, 'total_eps': n_reps * len(fault_eps),
             'ledger_final_mean': []}
        for wm in WAKEUP_MODES
    }
    budgets = [0.0, 0.03, 0.06, 0.10, 0.15, 0.20, 0.30, 0.50, 0.80]
    curve_accum = {
        b: {'active_fracs': [], 'audit_fracs': [], 'captured': 0, 'audit_only_captured': 0}
        for b in budgets
    }

    for _ in range(n_reps):
        X = rng.standard_normal((n_len, d)) @ L.T
        # Benign persistent baseline step on sensor 6 after t=80 (saturates fixed Stage-1!)
        X[80:, 6] += 0.80
        # Inject 4 subtle opposing drifts on correlated pair (0, 1) below O(d) wakeup!
        for a, e in fault_eps:
            ramp = np.linspace(0.10, 0.33, e - a + 1)
            X[a : e + 1, 0] += ramp
            X[a : e + 1, 1] -= ramp

        for wm in WAKEUP_MODES:
            res = ts.score_series(X, wakeup_mode=wm, extra_silent_audit_budget=0.10)
            mode_stats[wm]['active_fracs'].append(res.stage2_active_fraction)
            mode_stats[wm]['ledger_final_mean'].append(float(res.frozen_cumulative_ledger[-1]))
            # Measure Stage-2 precision capture inside the 4 correlated-pair episodes
            cap = sum(1 for a, e in fault_eps if bool(np.any(res.stage2_flagged[a : e + 1])))
            mode_stats[wm]['captured'] += cap

        for b in budgets:
            w_m = 'C_ewma_plus_frozen_accum' if b == 0.0 else 'D_budgeted_audit'
            res_b = ts.score_series(X, wakeup_mode=w_m, extra_silent_audit_budget=b)
            curve_accum[b]['active_fracs'].append(res_b.stage2_active_fraction)
            curve_accum[b]['audit_fracs'].append(float(res_b.audit_only_evaluated_mask.mean()))
            curve_accum[b]['captured'] += sum(
                1 for a, e in fault_eps if bool(np.any(res_b.stage2_flagged[a : e + 1]))
            )
            curve_accum[b]['audit_only_captured'] += sum(
                1 for a, e in fault_eps if bool(np.any(res_b.audit_only_flagged[a : e + 1]))
            )

    summary_modes = {}
    for wm, st in mode_stats.items():
        summary_modes[wm] = {
            'mean_stage2_active_fraction': round(float(np.mean(st['active_fracs'])), 4),
            'stage2_episode_capture': st['captured'],
            'total_episodes': st['total_eps'],
            'capture_rate': round(st['captured'] / float(st['total_eps']), 4),
            'mean_frozen_cumulative_ledger_end': round(float(np.mean(st['ledger_final_mean'])), 2),
        }

    curve_out = []
    tot_e = n_reps * len(fault_eps)
    for b in budgets:
        ca = curve_accum[b]
        curve_out.append({
            'extra_silent_budget': b,
            'mean_stage2_active_fraction': round(float(np.mean(ca['active_fracs'])), 4),
            'mean_silent_audit_fraction': round(float(np.mean(ca['audit_fracs'])), 4),
            'stage2_captured': ca['captured'],
            'audit_only_captured': ca['audit_only_captured'],
            'total_episodes': tot_e,
            'capture_rate': round(ca['captured'] / float(tot_e), 4),
        })

    return {'wakeup_modes': summary_modes, 'budget_capture_curve': curve_out}


def run_exp3_reverse_regime_absorption(rng: np.random.Generator) -> dict:
    """Verify forward location hijack vs reverse cross-regime covariance mutation."""
    d, W = 10, 40
    mu0 = np.full(d, -2.0, dtype=np.float64)
    mu1 = np.full(d, +2.0, dtype=np.float64)
    cov0 = _high_dim_cov(d, rho_even=0.85, rho_odd=0.80, scale=0.6)
    cov1 = _high_dim_cov(d, rho_even=0.82, rho_odd=-0.70, scale=0.75)
    moments = RegimeMoments.from_means_covs(
        np.vstack([mu0, mu1]), np.stack([cov0, cov1], axis=0)
    )

    refs = (
        [_sim_ar(W, mu0, cov0, rng) for _ in range(45)]
        + [_sim_ar(W, mu1, cov1, rng) for _ in range(45)]
    )
    sp = SpatialMomentDiagnosis(moments=moments, estimator_mode='B_shrinkage').fit(refs)

    res = {
        'R1_forward_location_hijack': {'dev': 0, 'loc_b': 0, 'coup_b': 0, 'gmm_preserved_coup': 0, 'types': {}},
        'R2_reverse_cov_mutation_with_prev0': {'dev': 0, 'loc_b': 0, 'coup_b': 0, 'types': {}},
        'R3_stateless_chimera_bullseye': {'dev': 0, 'loc_b': 0, 'coup_b': 0, 'types': {}},
    }

    for _ in range(N_TRIALS):
        # R1: Regime 0 data shifted into Regime 1's Voronoi cell (+3.6 * 1_d), prev_stable = 0
        X_r1 = (_sim_ar(W, mu0, cov0, rng)) + 3.6
        v1 = sp.diagnose(X_r1, prev_stable_regime=0)
        dt1 = v1.regime_disagreement.disagreement_type
        res['R1_forward_location_hijack']['dev'] += int(v1.outcome == DEVIATION)
        res['R1_forward_location_hijack']['loc_b'] += int('location' in v1.deviated_components_b)
        res['R1_forward_location_hijack']['coup_b'] += int('coupling' in v1.deviated_components_b)
        res['R1_forward_location_hijack']['gmm_preserved_coup'] += int(
            'coupling' in v1.regime_disagreement.gmm_uncorrected_deviated_b
        )
        res['R1_forward_location_hijack']['types'][dt1] = (
            res['R1_forward_location_hijack']['types'].get(dt1, 0) + 1
        )

        # R2 (Reverse Problem): Mean stays at mu0 (prev_stable = 0), covariance mutates to cov1!
        X_r2 = _sim_ar(W, mu0, cov1, rng)
        v2 = sp.diagnose(X_r2, prev_stable_regime=0)
        dt2 = v2.regime_disagreement.disagreement_type
        res['R2_reverse_cov_mutation_with_prev0']['dev'] += int(v2.outcome == DEVIATION)
        res['R2_reverse_cov_mutation_with_prev0']['loc_b'] += int('location' in v2.deviated_components_b)
        res['R2_reverse_cov_mutation_with_prev0']['coup_b'] += int('coupling' in v2.deviated_components_b)
        res['R2_reverse_cov_mutation_with_prev0']['types'][dt2] = (
            res['R2_reverse_cov_mutation_with_prev0']['types'].get(dt2, 0) + 1
        )

        # R3: Stateless chimera bullseye (mean exact mu1, covariance exact cov0, prev_stable=None)
        X_r3 = _sim_ar(W, mu1, cov0, rng)
        v3 = sp.diagnose(X_r3, prev_stable_regime=None)
        dt3 = v3.regime_disagreement.disagreement_type
        res['R3_stateless_chimera_bullseye']['dev'] += int(v3.outcome == DEVIATION)
        res['R3_stateless_chimera_bullseye']['loc_b'] += int('location' in v3.deviated_components_b)
        res['R3_stateless_chimera_bullseye']['coup_b'] += int('coupling' in v3.deviated_components_b)
        res['R3_stateless_chimera_bullseye']['types'][dt3] = (
            res['R3_stateless_chimera_bullseye']['types'].get(dt3, 0) + 1
        )

    return {'n_trials': N_TRIALS, 'cases': res}


def main() -> dict:
    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED)
    exp1 = run_exp1_high_dim_estimators(rng)
    exp2 = run_exp2_adaptive_wakeup_and_budget_curve(rng)
    exp3 = run_exp3_reverse_regime_absorption(rng)
    out = {
        'version': 'cycle4_v4_synthetic_mechanism_matrix',
        'exp1_high_dim_estimators_d40_W32': exp1,
        'exp2_adaptive_wakeup_and_budget_curve': exp2,
        'exp3_multi_reference_reverse_absorption': exp3,
        'elapsed_s': round(time.perf_counter() - t0, 2),
    }
    OUT.write_text(json.dumps(out, indent=2))
    return out


if __name__ == '__main__':
    res = main()
    print('=== EXP 1: High-Dimensional Estimators (d=40 > W=32, out of 20 trials) ===')
    for p_name, p_res in res['exp1_high_dim_estimators_d40_W32']['probes'].items():
        row_s = ' | '.join(
            f"{m}: any={d['any_dev']:2d} B(L/V/C/T)={d['path_b']['location']}/{d['path_b']['variance']}/{d['path_b']['coupling']}/{d['path_b']['temporal']}"
            for m, d in p_res.items()
        )
        print(f'  {p_name:34s} -> {row_s}')

    print('\n=== EXP 2: Adaptive Two-Stage CUSUM Wakeup Modes & Budget Curve ===')
    for wm, st in res['exp2_adaptive_wakeup_and_budget_curve']['wakeup_modes'].items():
        print(f"  {wm:28s} -> active={st['mean_stage2_active_fraction']:.4f}, cap={st['stage2_episode_capture']}/{st['total_episodes']} ({st['capture_rate']:.2%}), ledger={st['mean_frozen_cumulative_ledger_end']}")
    print('  Budget Curve:')
    for pt in res['exp2_adaptive_wakeup_and_budget_curve']['budget_capture_curve']:
        print(f"    extra={pt['extra_silent_budget']:.2f} -> stage2_active={pt['mean_stage2_active_fraction']:.4f} (audit={pt['mean_silent_audit_fraction']:.4f}) | cap={pt['stage2_captured']}/{pt['total_episodes']} (audit_only={pt['audit_only_captured']})")

    print('\n=== EXP 3: Multi-Reference Reverse Absorption Probe (out of 20 trials) ===')
    for k, v in res['exp3_multi_reference_reverse_absorption']['cases'].items():
        print(f'  {k:36s} -> {v}')
