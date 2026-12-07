"""Minimal Controlled Deformation Benchmark for NSAD Next-Generation Prototype.

Compares:
  1. Frozen Gate 1 (`FrozenNSAD` — `binary`, `unknown`, and all 6 individual scorers)
  2. Existing Gate 2a (`DirectStructuralDiagnosis` — temporal Gram 7 axes)
  3. New `SpatialMomentDiagnosis` (Path A whitened vs Path B sensor-coordinate)
  4. New `OrthogonalComplementCUSUM` (`sensor_aligned` O(d), `project_then_whiten`,
     and counterexample `whiten_then_project`)
  5. Episode-level Triage (`diagnose_episodes` — non-suppressing mechanism attribution)

Across 6 required controlled deformations + 1 reverse blind-spot probe:
  - D1: Sensor correlation structure rotation (eigenvalue-preserving Q in O(d))
  - D2: Zero-sum channel-mean-canceling slow drift (`sum_j delta_j == 0`)
  - D3: Single-sensor change (D3a variance inflation, D3b single-sensor mean shift)
  - D4: Common-mode location shift (`+c * 1_d`)
  - D5: Clean normal regime transitions (`k_0 <-> k_1`, fault-free)
  - D6: Simultaneous normal regime transition + structural coupling breakdown
  - D7: Reverse blind-spot probe (pure temporal permutation preserving spatial covariance)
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
    DirectStructuralDiagnosis,
    OrthogonalComplementCUSUM,
    RegimeMoments,
    SpatialMomentDiagnosis,
    TwoStageOrthoCUSUM,
    diagnose_episodes,
)
from lambda3_detector.gate2.direct_structural import DEVIATION  # noqa: E402
from tests.smd.nsad_wrapper import FrozenNSAD  # noqa: E402

SEED = 20261207
D = 10
W = 32
N_TRAIN = 4800
REGIME_DWELL = 400
AR_PHI = 0.75
N_TRIALS = 12       # >= 6 discordant-pair resolution floor

OUT = pathlib.Path(__file__).resolve().parent / 'nextgen_prototype_bench_v3.json'


def _block_corr_cov(d: int, rho_a: float, rho_b: float, rho_c: float, scales: np.ndarray) -> np.ndarray:
    """Block-Toeplitz covariance across 3 physical subsystems: (0..2), (3..5), (6..9)."""
    R = np.eye(d, dtype=np.float64)
    for grp, rho in (((0, 1, 2), rho_a), ((3, 4, 5), rho_b), ((6, 7, 8, 9), rho_c)):
        for a_idx, i in enumerate(grp):
            for b_idx, j in enumerate(grp):
                if i != j:
                    R[i, j] = rho ** abs(a_idx - b_idx)
    D_mat = np.diag(scales)
    return D_mat @ R @ D_mat


def _build_two_regime_world(rng: np.random.Generator):
    """Two distinct normal operating regimes with different means AND covariances."""
    mu0 = np.array([-1.5, -1.4, -1.6, -1.2, -1.3, -1.1, -0.8, -0.9, -0.7, -0.8])
    sc0 = np.array([0.45, 0.50, 0.45, 0.40, 0.45, 0.40, 0.35, 0.35, 0.40, 0.35])
    cov0 = _block_corr_cov(D, rho_a=0.88, rho_b=0.82, rho_c=0.75, scales=sc0)

    # Regime 1: higher load on subsystem A & C, inverted correlation in subsystem B!
    mu1 = np.array([+1.8, +1.7, +1.9, +0.9, +1.0, +0.8, +1.4, +1.3, +1.5, +1.4])
    sc1 = np.array([0.65, 0.60, 0.65, 0.50, 0.55, 0.50, 0.55, 0.50, 0.45, 0.50])
    cov1 = _block_corr_cov(D, rho_a=0.85, rho_b=-0.70, rho_c=0.78, scales=sc1)

    return (mu0, cov0), (mu1, cov1)


def _sim_ar_segment(n: int, mu: np.ndarray, cov: np.ndarray, rng: np.random.Generator,
                    prev_state: np.ndarray = None) -> np.ndarray:
    """Stationary AR(1) segment with marginal mean `mu` and marginal covariance `cov`."""
    L = np.linalg.cholesky(cov)
    innov_scale = np.sqrt(1.0 - AR_PHI * AR_PHI)
    eps = rng.standard_normal((n, len(mu))) @ L.T
    out = np.empty((n, len(mu)), dtype=np.float64)
    z = (rng.standard_normal(len(mu)) @ L.T) if prev_state is None else (prev_state - mu)
    for t in range(n):
        z = AR_PHI * z + innov_scale * eps[t]
        out[t] = mu + z
    return out


def _generate_bimodal_train(n_total: int, r0, r1, rng: np.random.Generator) -> np.ndarray:
    segs = []
    cur = None
    n_blocks = n_total // REGIME_DWELL
    for b in range(n_blocks):
        mu, cov = r0 if (b % 2 == 0) else r1
        seg = _sim_ar_segment(REGIME_DWELL, mu, cov, rng, prev_state=None)
        segs.append(seg)
        cur = seg[-1]
    return np.vstack(segs)


def _channel_swap_orthogonal(d: int, i: int = 0, j: int = 3) -> np.ndarray:
    """Exact orthogonal matrix `Q in O(d)` swapping sensor `i` and sensor `j`."""
    Q = np.eye(d, dtype=np.float64)
    Q[i, i] = 0.0
    Q[j, j] = 0.0
    Q[i, j] = 1.0
    Q[j, i] = 1.0
    return Q


def main() -> dict:
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    r0, r1 = _build_two_regime_world(rng)
    (mu0, cov0), (mu1, cov1) = r0, r1

    # 1. Fit Frozen Gate 1 on clean bimodal training data
    train_raw = _generate_bimodal_train(N_TRAIN, r0, r1, rng)
    g1 = FrozenNSAD().fit(train_raw)
    clean_mu, clean_sd = g1.det.clean_mu, g1.det.clean_sd
    train_std = (train_raw - clean_mu) / clean_sd

    # Extract fitted GMM moments in Gate 1's standardized coordinate space
    moments = RegimeMoments.from_means_covs(
        g1.det.gmm.means_,
        g1.det.gmm.covariances_,
        g1.det.gmm.weights_,
        reg_lambda=1e-3,
    )

    # Build clean non-overlapping reference windows inside each homogeneous train block
    ref_windows: List[np.ndarray] = []
    for b_start in range(0, N_TRAIN, REGIME_DWELL):
        blk = train_std[b_start : b_start + REGIME_DWELL]
        for s in range(0, len(blk) - W + 1, W):
            ref_windows.append(blk[s : s + W])

    # 2. Fit Existing Gate 2a & New SpatialMomentDiagnosis
    g2a = DirectStructuralDiagnosis(min_reference_windows=30, z_threshold=4.0).fit(ref_windows)
    sp_diag = SpatialMomentDiagnosis(
        moments=moments, min_reference_windows=30, z_threshold=4.0
    ).fit(ref_windows)

    # 3. Fit OrthogonalComplementCUSUM (all 3 modes for direct comparison)
    train_blocks = [
        train_std[b : b + REGIME_DWELL] for b in range(0, N_TRAIN, REGIME_DWELL)
    ]
    cusum_aligned = OrthogonalComplementCUSUM(mode='sensor_aligned').fit(
        train_blocks, moments=moments
    )
    cusum_proj_whiten = OrthogonalComplementCUSUM(mode='project_then_whiten').fit(
        train_blocks, moments=moments
    )
    cusum_whiten_proj = OrthogonalComplementCUSUM(mode='whiten_then_project').fit(
        train_blocks, moments=moments
    )
    cusum_two_stage = TwoStageOrthoCUSUM().fit(train_blocks, moments=moments)

    # --- Direct algebraic proof probe: exact Q in O(d) invariance on standardized window ---
    X_probe = ref_windows[0].copy()
    Q_swap = _channel_swap_orthogonal(D, 0, 3)
    v_g2a_orig = g2a.diagnose(X_probe)
    v_g2a_rot = g2a.diagnose(X_probe @ Q_swap)
    g2a_rot_max_diff = max(
        abs(v_g2a_orig.axes[k] - v_g2a_rot.axes[k]) for k in v_g2a_orig.axes
    )
    v_sp_rot = sp_diag.diagnose(X_probe @ Q_swap)

    # --- Controlled Scenario Evaluation over N_TRIALS independent episodes each ---
    # Each trial runs a clean prefix (200 frames in r0), a 64-frame target interval
    # [200, 264), and a 136-frame post-interval (total 400 frames).
    EP_START, EP_LEN, SEG_LEN = 200, 64, 400

    def evaluate_scenario(name: str, builder_fn) -> dict:
        g1_bin_hits = 0
        g1_unk_hits = 0
        g1_any_hits = 0
        g1_scorer_hits = {s.name: 0 for s in g1.det.scorers}
        g2a_hits = 0
        sp_any_hits = 0
        sp_hijack_hits = 0
        sp_a_comp = {'location': 0, 'variance': 0, 'coupling': 0, 'temporal': 0}
        sp_b_comp = {'location': 0, 'variance': 0, 'coupling': 0, 'temporal': 0}
        cusum_hits = {
            'sensor_aligned': 0,
            'two_stage': 0,
            'project_then_whiten': 0,
            'whiten_then_project': 0,
        }
        two_stage_fracs: List[float] = []
        triage_mechanisms: Dict[str, int] = {}
        triage_supp_candidates = 0
        triage_total_overlapping = 0
        sample_localization = {}

        for trial in range(N_TRIALS):
            raw_seq = builder_fn(trial, rng)
            std_seq = (raw_seq - clean_mu) / clean_sd

            pred = g1.predict(raw_seq, lookback=640)
            b_ep = pred['binary'][EP_START : EP_START + EP_LEN]
            u_ep = pred['unknown_mask'][EP_START : EP_START + EP_LEN]
            g1_bin_hits += int(np.any(b_ep > 0))
            g1_unk_hits += int(np.any(u_ep))
            g1_any_hits += int(np.any((b_ep > 0) | u_ep))

            regs = pred['regimes']
            unk = pred['unknown_mask']
            for s_name, s_arr in pred['per_scorer'].items():
                fired = any(
                    s_arr[t] >= g1.det.thresholds_per_regime[int(regs[t])].get(s_name, float('inf'))
                    for t in range(EP_START, EP_START + EP_LEN)
                )
                g1_scorer_hits[s_name] += int(fired)

            win_end = std_seq[EP_START + EP_LEN - W : EP_START + EP_LEN]
            reg_end = regs[EP_START + EP_LEN - W : EP_START + EP_LEN]
            win_beg = std_seq[EP_START : EP_START + W]

            v2a_beg = g2a.diagnose(win_beg)
            v2a_end = g2a.diagnose(win_end)
            g2a_hits += int(DEVIATION in (v2a_beg.outcome, v2a_end.outcome))

            vsp = sp_diag.diagnose(win_end, regimes=reg_end)
            sp_any_hits += int(vsp.outcome == DEVIATION)
            sp_hijack_hits += int(vsp.regime_hijack_detected)
            for c in vsp.deviated_components_a:
                sp_a_comp[c] += 1
            for c in vsp.deviated_components_b:
                sp_b_comp[c] += 1

            if trial == 0:
                sample_localization = {
                    'top_location_sensors': vsp.top_location_sensors,
                    'top_variance_sensors': vsp.top_variance_sensors,
                    'top_coupling_pairs': vsp.top_coupling_pairs,
                    'top_temporal_sensors': vsp.top_temporal_sensors,
                    'top_temporal_pairs': vsp.top_temporal_pairs,
                    'common_mode_ratio': round(vsp.common_mode_energy_ratio, 4),
                    'regime_counts_in_window': vsp.regime_counts,
                    'covariance_matched_regime': vsp.covariance_matched_regime,
                    'regime_hijack_detected': vsp.regime_hijack_detected,
                    'path_a_z': {k: round(v, 2) for k, v in vsp.path_a_z.items()},
                    'path_b_z': {k: round(v, 2) for k, v in vsp.path_b_z.items()},
                }

            for m_name, c_obj in (
                ('sensor_aligned', cusum_aligned),
                ('project_then_whiten', cusum_proj_whiten),
                ('whiten_then_project', cusum_whiten_proj),
            ):
                cres = c_obj.score_series(std_seq, regimes=regs, unknown_mask=unk)
                cusum_hits[m_name] += int(np.any(cres.flagged[EP_START : EP_START + EP_LEN]))

            ts_res = cusum_two_stage.score_series(std_seq, regimes=regs, unknown_mask=unk)
            cusum_hits['two_stage'] += int(np.any(ts_res.flagged[EP_START : EP_START + EP_LEN]))
            two_stage_fracs.append(ts_res.stage2_active_fraction)

            ep_input = dict(pred)
            ep_input['thresholds_per_regime'] = g1.det.thresholds_per_regime
            ep_records = diagnose_episodes(std_seq, ep_input, sp_diag, ts_res)
            for rec in ep_records:
                if rec.end_frame >= EP_START and rec.start_frame < EP_START + EP_LEN:
                    triage_total_overlapping += 1
                    triage_mechanisms[rec.primary_mechanism] = (
                        triage_mechanisms.get(rec.primary_mechanism, 0) + 1
                    )
                    if rec.suppression_candidate:
                        triage_supp_candidates += 1

        return {
            'n_trials': N_TRIALS,
            'gate1_capture': {
                'binary': g1_bin_hits,
                'unknown': g1_unk_hits,
                'either': g1_any_hits,
                'per_scorer': g1_scorer_hits,
            },
            'gate2a_capture': g2a_hits,
            'spatial_moment_capture': {
                'any_deviation': sp_any_hits,
                'regime_hijack_detected': sp_hijack_hits,
                'path_a_components': sp_a_comp,
                'path_b_components': sp_b_comp,
            },
            'ortho_cusum_capture': {
                **cusum_hits,
                'two_stage_mean_active_fraction': round(float(np.mean(two_stage_fracs)), 4),
            },
            'episode_triage': {
                'overlapping_episodes': triage_total_overlapping,
                'mechanisms': triage_mechanisms,
                'suppression_candidates': triage_supp_candidates,
            },
            'trial0_localization': sample_localization,
        }

    # --- Define the scenarios ---

    def build_d0_clean(trial, rg):
        return _sim_ar_segment(SEG_LEN, mu0, cov0, rg)

    def build_d1_rotation(trial, rg):
        seq = _sim_ar_segment(SEG_LEN, mu0, cov0, rg)
        sub = seq[EP_START : EP_START + EP_LEN].copy()
        fluct0 = (sub[:, 0] - mu0[0]) / np.sqrt(cov0[0, 0])
        fluct3 = (sub[:, 3] - mu0[3]) / np.sqrt(cov0[3, 3])
        sub[:, 0] = mu0[0] + fluct3 * np.sqrt(cov0[0, 0])
        sub[:, 3] = mu0[3] + fluct0 * np.sqrt(cov0[3, 3])
        seq[EP_START : EP_START + EP_LEN] = sub
        return seq

    def build_d2a_subtle_canceling_drift(trial, rg):
        seq = _sim_ar_segment(SEG_LEN, mu0, cov0, rg)
        ramp = np.linspace(0.0, 0.32, EP_LEN)
        delta_std = np.zeros((EP_LEN, D), dtype=np.float64)
        delta_std[:, 0] = +ramp
        delta_std[:, 3] = -ramp
        seq[EP_START : EP_START + EP_LEN] += delta_std * clean_sd
        return seq

    def build_d2_canceling_drift(trial, rg):
        seq = _sim_ar_segment(SEG_LEN, mu0, cov0, rg)
        ramp = np.linspace(0.0, 0.85, EP_LEN)
        delta_std = np.zeros((EP_LEN, D), dtype=np.float64)
        delta_std[:, 0] = +ramp
        delta_std[:, 3] = -ramp
        seq[EP_START : EP_START + EP_LEN] += delta_std * clean_sd
        return seq

    def build_d3a_single_var(trial, rg):
        seq = _sim_ar_segment(SEG_LEN, mu0, cov0, rg)
        fluct2 = seq[EP_START : EP_START + EP_LEN, 2] - mu0[2]
        seq[EP_START : EP_START + EP_LEN, 2] = mu0[2] + 3.2 * fluct2
        return seq

    def build_d3b_single_shift(trial, rg):
        seq = _sim_ar_segment(SEG_LEN, mu0, cov0, rg)
        seq[EP_START : EP_START + EP_LEN, 2] += 1.4 * clean_sd[2]
        return seq

    def build_d4_common_mode(trial, rg):
        seq = _sim_ar_segment(SEG_LEN, mu0, cov0, rg)
        seq[EP_START : EP_START + EP_LEN] += 1.5 * clean_sd[None, :]
        return seq

    def build_d5_clean_transition(trial, rg):
        pre = _sim_ar_segment(EP_START, mu0, cov0, rg)
        post = _sim_ar_segment(SEG_LEN - EP_START, mu1, cov1, rg)
        return np.vstack([pre, post])

    def build_d6_transition_plus_coupling(trial, rg):
        pre = _sim_ar_segment(EP_START, mu0, cov0, rg)
        post = _sim_ar_segment(SEG_LEN - EP_START, mu1, cov1, rg)
        sub = post[:EP_LEN].copy()
        f0 = (sub[:, 0] - mu1[0]) / np.sqrt(cov1[0, 0])
        f6 = (sub[:, 6] - mu1[6]) / np.sqrt(cov1[6, 6])
        sub[:, 0] = mu1[0] + f6 * np.sqrt(cov1[0, 0])
        sub[:, 6] = mu1[6] + f0 * np.sqrt(cov1[6, 6])
        post[:EP_LEN] = sub
        return np.vstack([pre, post])

    def build_d7_time_shuffle(trial, rg):
        seq = _sim_ar_segment(SEG_LEN, mu0, cov0, rg)
        perm = rg.permutation(EP_LEN)
        seq[EP_START : EP_START + EP_LEN] = seq[EP_START : EP_START + EP_LEN][perm]
        return seq

    # D8: Single-sensor high-frequency sign-alternating phase flip on sensor 2
    # (preserves exact marginal mean mu0[2] and exact marginal variance cov0[2,2],
    # testing whether v3 1-lag Path B catches AND localizes sensor 2!)
    def build_d8_single_sensor_hf_chatter(trial, rg):
        seq = _sim_ar_segment(SEG_LEN, mu0, cov0, rg)
        alt = ((-1.0) ** np.arange(EP_LEN))
        fluct2 = seq[EP_START : EP_START + EP_LEN, 2] - mu0[2]
        seq[EP_START : EP_START + EP_LEN, 2] = mu0[2] + alt * fluct2
        return seq

    scenarios = {
        'D0_clean_control': build_d0_clean,
        'D1_correlation_rotation': build_d1_rotation,
        'D2a_subtle_canceling_drift': build_d2a_subtle_canceling_drift,
        'D2b_moderate_canceling_drift': build_d2_canceling_drift,
        'D3a_single_sensor_variance': build_d3a_single_var,
        'D3b_single_sensor_shift': build_d3b_single_shift,
        'D4_common_mode_shift': build_d4_common_mode,
        'D5_normal_regime_transition': build_d5_clean_transition,
        'D6_transition_plus_coupling': build_d6_transition_plus_coupling,
        'D7_time_shuffle_1lag_recovery': build_d7_time_shuffle,
        'D8_single_sensor_hf_chatter': build_d8_single_sensor_hf_chatter,
    }

    results = {}
    for s_name, fn in scenarios.items():
        results[s_name] = evaluate_scenario(s_name, fn)

    summary = {
        'version': 'v3_cycle3_1lag_temporal_and_twostage_cusum',
        'params': {
            'D': D, 'W': W, 'N_TRAIN': N_TRAIN, 'N_TRIALS': N_TRIALS, 'AR_PHI': AR_PHI,
        },
        'exact_orthogonal_rotation_probe': {
            'gate2a_max_axis_diff_under_Q_in_Od': g2a_rot_max_diff,
            'gate2a_outcome_on_rotated': v_g2a_rot.outcome,
            'spatial_moment_outcome_on_rotated': v_sp_rot.outcome,
            'spatial_moment_path_a_deviated': v_sp_rot.deviated_components_a,
            'spatial_moment_path_b_deviated': v_sp_rot.deviated_components_b,
            'spatial_moment_top_pairs': v_sp_rot.top_coupling_pairs,
        },
        'scenarios': results,
        'elapsed_s': round(time.time() - t0, 2),
    }
    OUT.write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == '__main__':
    res = main()
    print('=== Algebraic Orthogonal Rotation Probe ===')
    print(json.dumps(res['exact_orthogonal_rotation_probe'], indent=2))
    print('\n=== Scenario Capture Summary (out of 12 trials) ===')
    for k, v in res['scenarios'].items():
        g1c = v['gate1_capture']
        sp = v['spatial_moment_capture']
        oc = v['ortho_cusum_capture']
        tr = v['episode_triage']
        pa = sp['path_a_components']
        pb = sp['path_b_components']
        print(
            f"{k:34s} | G1(bin={g1c['binary']:2d}, unk={g1c['unknown']:2d}, any={g1c['either']:2d}) "
            f"| G2a={v['gate2a_capture']:2d} "
            f"| SpMom={sp['any_deviation']:2d} A(L/V/C/T)={pa['location']}/{pa['variance']}/{pa['coupling']}/{pa['temporal']} "
            f"B(L/V/C/T)={pb['location']}/{pb['variance']}/{pb['coupling']}/{pb['temporal']} "
            f"| Ortho(align={oc['sensor_aligned']:2d}, 2stg={oc['two_stage']:2d}@{oc['two_stage_mean_active_fraction']:.2f}, "
            f"P->W={oc['project_then_whiten']:2d}, W->P={oc['whiten_then_project']:2d}) "
            f"| Triage={tr['mechanisms']} supp_cand={tr['suppression_candidates']}"
        )
