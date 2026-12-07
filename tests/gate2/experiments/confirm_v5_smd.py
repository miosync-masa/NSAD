"""Independent confirmation of v5 on the 24 held-out SMD machines.

Pre-registration: doc/explorations/v5_independent_confirmation.md, written and
committed before this ran. Pinned versions: v4 = 38f442c, v5 = e2c773a.

GOVERNANCE: hard-locked to the complement of Carbon's exploratory four. Passing
one of those four raises before any data is read.

Arms (section 3 of the pre-registration):
    M0  frozen Gate 1, native binary
    M1  frozen Gate 1, binary | unknown
    M2  v4 frozen architecture   (D_multiresolution + C_ewma_plus_frozen_accum)
    M3  v5 frozen architecture   (E ring + E allocator, spec extra budget 0.02)
    M4  v5 estimator, Stage 2 always on (A_fixed wakeup) -- always-precise control
    M5  v5 adaptive allocation, extra budget 0.0 -- the causal-safe allocator

M3 and M5 differ ONLY in extra_silent_audit_budget (0.02 vs 0.0). That is
deliberate: this verification found that the extra-budget pass ranks candidate
blocks over the whole series, so 0.02 is not an online-causal setting while 0.0
is. Both are reported.

Run (shard):  PYTHONPATH=. python tests/gate2/experiments/confirm_v5_smd.py machine-1-1 ...
Run (aggregate): PYTHONPATH=. python tests/gate2/experiments/confirm_v5_smd.py
"""

from __future__ import annotations

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import json  # noqa: E402
import pathlib  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from typing import Dict, List, Tuple  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from lambda3_detector.gate2 import (  # noqa: E402
    RegimeMoments,
    SpatialMomentDiagnosis,
    TwoStageOrthoCUSUM,
    diagnose_episodes,
    simulate_episode_management,
)
from lambda3_detector.gate2.power import check_resolution  # noqa: E402
from lambda3_detector.gate2.power import independent_episodes  # noqa: E402
from tests.smd import smd_datasets as data  # noqa: E402
from tests.smd.phase2a.block_nsad import BlockNSAD  # noqa: E402

EXPLORATORY_FOUR = frozenset({'machine-1-4', 'machine-2-3', 'machine-2-8', 'machine-3-4'})

# ---------------------------------------------- pre-registration, fixed before running
W_SHORT = 32
MAX_REF_WINDOWS = 200
MIN_REF_WINDOWS = 30
Z_THRESHOLD = 4.0
RING_SADDLE = 2
CUSUM_BLOCK_LEN = 2000
EPISODE_GAP = 0
SPEC_EXTRA_BUDGET = 0.02        # the v5 spec value
NI_MARGIN = 0.05                # section 6: non-inferiority margin, absolute

OUT = pathlib.Path(__file__).resolve().parent / 'confirm_v5_smd.json'
CKPT = (pathlib.Path(__file__).resolve().parents[3]
        / 'results' / 'v5_confirmation' / 'per_machine')
CKPT.mkdir(parents=True, exist_ok=True)
G1C = pathlib.Path('/tmp/confirm_v5_gate1_cache')


def confirmation_machines() -> List[str]:
    return [m for m in data.machine_ids() if m not in EXPLORATORY_FOUR]


def _guard(machine: str) -> None:
    if machine in EXPLORATORY_FOUR:
        raise RuntimeError(
            f'GOVERNANCE BLOCK: {machine!r} is one of Carbon\'s exploratory four and is '
            f'excluded from the confirmation set by the pre-registration.')


def _captured(ep: Tuple[int, int], mask: np.ndarray) -> bool:
    a, b = ep
    return bool(np.any(mask[a : b + 1]))


def _gate1(machine: str, tr: np.ndarray, te: np.ndarray):
    """Frozen Gate 1 once per machine, cached. Also returns its measured CPU time."""
    _guard(machine)
    G1C.mkdir(parents=True, exist_ok=True)
    npz, meta_p = G1C / f'{machine}.npz', G1C / f'{machine}.json'
    if npz.exists() and meta_p.exists():
        meta = json.loads(meta_p.read_text())
        z = np.load(npz)
        pred = {
            'binary': z['binary'], 'unknown_mask': z['unknown_mask'], 'score': z['score'],
            'regimes': z['regimes'], 'severity_margin': z['severity_margin'],
            'per_scorer': {sn: z[f'ps_{sn}'] for sn in meta['scorer_names']},
        }
        return ({'pred': pred, 'train_regimes': z['train_regimes'],
                 'clean_mu': z['clean_mu'], 'clean_sd': z['clean_sd'],
                 'gmm_means': z['gmm_means'], 'gmm_covs': z['gmm_covs'],
                 'gmm_weights': z['gmm_weights'], 'K_eff': int(meta['K_eff']),
                 'thresholds_per_regime': {int(k): v for k, v in
                                           meta['thresholds_per_regime'].items()}},
                float(meta['t_gate1']))

    t0 = time.process_time()
    g1 = BlockNSAD().fit_blocks([tr], lookback_train=tr)
    pred = g1.predict(te)
    t_g1 = time.process_time() - t0
    Ztr_g1 = (tr - g1.det.clean_mu) / g1.det.clean_sd
    tr_reg = g1.det.gmm.predict(Ztr_g1).astype(np.int32)
    names = list(pred['per_scorer'].keys())
    kw = {'binary': np.asarray(pred['binary']), 'unknown_mask': np.asarray(pred['unknown_mask']),
          'score': np.asarray(pred['score']), 'regimes': np.asarray(pred['regimes']),
          'severity_margin': np.asarray(pred['severity_margin']), 'train_regimes': tr_reg,
          'clean_mu': g1.det.clean_mu, 'clean_sd': g1.det.clean_sd,
          'gmm_means': g1.det.gmm.means_, 'gmm_covs': g1.det.gmm.covariances_,
          'gmm_weights': g1.det.gmm.weights_}
    for sn in names:
        kw[f'ps_{sn}'] = np.asarray(pred['per_scorer'][sn])
    np.savez_compressed(npz, **kw)
    meta_p.write_text(json.dumps({
        'K_eff': int(g1.det.K_eff), 't_gate1': round(t_g1, 3), 'scorer_names': names,
        'thresholds_per_regime': {str(k): {sn: float(v) for sn, v in dk.items()}
                                  for k, dk in g1.det.thresholds_per_regime.items()}}))
    return _gate1(machine, tr, te)


def evaluate(machine: str) -> dict:
    _guard(machine)
    tr, te = data.load_train(machine), data.load_test(machine)
    n_test, d = te.shape
    w_long = max(64, 2 * d)
    lab = np.asarray(data.load_labels(machine), dtype=float)
    lab_eps, _ = independent_episodes(lab, gap_tolerance=EPISODE_GAP)

    bundle, t_g1 = _gate1(machine, tr, te)
    pred = bundle['pred']
    tr_reg = np.asarray(bundle['train_regimes'], dtype=np.int32)
    clean_mu, clean_sd = bundle['clean_mu'], bundle['clean_sd']
    dead = tr.std(axis=0) <= 1e-8
    safe_sd = np.where(dead, 1.0, clean_sd)
    Ztr, Zte = (tr - clean_mu) / safe_sd, (te - clean_mu) / safe_sd
    covs = bundle['gmm_covs'].copy()
    if np.any(dead):
        fix = np.where(dead, clean_sd / safe_sd, 1.0)
        covs = covs * (fix[None, :, None] * fix[None, None, :])
    moments = RegimeMoments.from_means_covs(
        bundle['gmm_means'] * np.where(dead, clean_sd / safe_sd, 1.0)[None, :],
        covs, bundle['gmm_weights'], reg_lambda=1e-3)

    binary = np.asarray(pred['binary'], dtype=int) > 0
    unknown = np.asarray(pred['unknown_mask'], dtype=bool)
    regimes = np.asarray(pred['regimes'], dtype=np.int32)

    row: dict = {
        'machine': machine, 'n_train': int(len(tr)), 'n_test': int(n_test),
        'n_features': int(d), 'K_selected': int(bundle['K_eff']),
        'n_labeled_episodes': len(lab_eps),
        'arms': {}, 'timing_s': {'frozen_gate1_cpu_s': round(t_g1, 3)},
    }

    # ---------------------------------------------------------------- M0 and M1
    row['arms']['M0_gate1_binary'] = {
        'n_alarm_frames': int(binary.sum()),
        'capture': sum(1 for e in lab_eps if _captured(e, binary)),
    }
    m1_mask = binary | unknown
    row['arms']['M1_gate1_binary_or_unknown'] = {
        'n_alarm_frames': int(m1_mask.sum()),
        'n_unknown_frames': int(unknown.sum()),
        'capture': sum(1 for e in lab_eps if _captured(e, m1_mask)),
        'capture_unknown_only': sum(1 for e in lab_eps if _captured(e, unknown)),
    }

    # ------------------------------------------------- the two-stage CUSUM arms
    tb = [Ztr[b : b + CUSUM_BLOCK_LEN] for b in range(0, len(Ztr), CUSUM_BLOCK_LEN)]
    rb = [tr_reg[b : b + CUSUM_BLOCK_LEN] for b in range(0, len(tr_reg), CUSUM_BLOCK_LEN)]
    t0 = time.process_time()
    ts = TwoStageOrthoCUSUM().fit(tb, moments=moments, reference_regimes=rb)
    t_fit_cusum = time.process_time() - t0

    cusum_cfg = {
        'M2_v4': ('C_ewma_plus_frozen_accum', 0.0),
        'M3_v5_spec': ('E_adaptive_allocator', SPEC_EXTRA_BUDGET),
        'M4_v5_always_precise': ('A_fixed', 0.0),
        'M5_v5_adaptive_causal': ('E_adaptive_allocator', 0.0),
    }
    cusum_res = {}
    for arm, (wm, extra) in cusum_cfg.items():
        t0 = time.process_time()
        r = ts.score_series(
            Zte, regimes=regimes, lookback_prefix=Ztr[-64:], lookback_regimes=tr_reg[-64:],
            unknown_mask=unknown, nonfire_exclude_mask=binary,
            wakeup_mode=wm, extra_silent_audit_budget=extra)
        dt = time.process_time() - t0
        cusum_res[arm] = r
        row['arms'].setdefault(arm, {}).update({
            'wakeup_mode': wm, 'extra_silent_audit_budget': extra,
            'stage2_active_fraction': round(r.stage2_active_fraction, 4),
            'coarse_scout_od2_fraction': round(r.coarse_scout_od2_fraction, 4),
            'equivalent_od2_compute_fraction': round(r.equivalent_od2_compute_fraction, 4),
            'silent_audit_fraction': round(float(r.audit_only_evaluated_mask.mean()), 4),
            'n_candidate_spans': int(r.n_candidate_spans),
            'capture_stage1_only': sum(1 for e in lab_eps if _captured(e, r.stage1_ratio >= 1.0)),
            'capture_stage2': sum(1 for e in lab_eps if _captured(e, r.stage2_flagged)),
            'capture_combined': sum(1 for e in lab_eps if _captured(e, r.flagged)),
            'capture_audit_only': sum(1 for e in lab_eps if _captured(e, r.audit_only_flagged)),
            # additional capture credited ONLY where Gate 1's own paths had nothing
            'additional_capture_over_m1': sum(
                1 for e in lab_eps
                if _captured(e, r.flagged) and not _captured(e, m1_mask)),
            'cpu_s': round(dt, 3),
        })
    row['timing_s']['cusum_fit_cpu_s'] = round(t_fit_cusum, 3)

    # --------------------------------------------- the spatial estimator arms
    stride_s = max(W_SHORT, len(Ztr) // MAX_REF_WINDOWS)
    refs_s = [Ztr[s : s + W_SHORT] for s in range(0, len(Ztr) - W_SHORT + 1, stride_s)][:MAX_REF_WINDOWS]
    regs_s = [tr_reg[s : s + W_SHORT] for s in range(0, len(tr_reg) - W_SHORT + 1, stride_s)][:MAX_REF_WINDOWS]
    stride_l = max(w_long, len(Ztr) // MAX_REF_WINDOWS)
    refs_l = [Ztr[s : s + w_long] for s in range(0, len(Ztr) - w_long + 1, stride_l)][:MAX_REF_WINDOWS]
    regs_l = [tr_reg[s : s + w_long] for s in range(0, len(tr_reg) - w_long + 1, stride_l)][:MAX_REF_WINDOWS]

    t0 = time.process_time()
    sp_v4 = SpatialMomentDiagnosis(
        moments=moments, min_reference_windows=MIN_REF_WINDOWS, z_threshold=Z_THRESHOLD,
        estimator_mode='D_multiresolution', base_window_size=W_SHORT,
        long_window_size=w_long,
    ).fit(refs_s, reference_regimes=regs_s,
          long_reference_windows=refs_l, long_reference_regimes=regs_l)
    t_fit_v4 = time.process_time() - t0
    t0 = time.process_time()
    sp_v5 = SpatialMomentDiagnosis(
        moments=moments, min_reference_windows=MIN_REF_WINDOWS, z_threshold=Z_THRESHOLD,
        estimator_mode='E_regime_ring_multiresolution', base_window_size=W_SHORT,
        long_window_size=w_long, ring_saddle_frames=RING_SADDLE,
    ).fit([Ztr], reference_regimes=[tr_reg])
    t_fit_v5 = time.process_time() - t0
    row['timing_s']['spatial_fit_v4_cpu_s'] = round(t_fit_v4, 3)
    row['timing_s']['spatial_fit_v5_cpu_s'] = round(t_fit_v5, 3)

    ep_in = dict(pred)
    ep_in['thresholds_per_regime'] = bundle['thresholds_per_regime']

    for arm, sp, cu in (('M2_v4', sp_v4, cusum_res['M2_v4']),
                        ('M3_v5_spec', sp_v5, cusum_res['M3_v5_spec'])):
        t0 = time.process_time()
        recs = diagnose_episodes(Zte, ep_in, sp, cu,
                                 lookback_X=Ztr[-512:], lookback_regimes=tr_reg[-512:])
        t_diag = time.process_time() - t0
        mech: Dict[str, int] = {}
        dis: Dict[str, int] = {}
        n_mixed = n_ring = n_supp = n_supp_ov = 0
        kept = np.zeros(n_test, dtype=bool)
        n_uncomputable = 0
        for r in recs:
            mech[r.primary_mechanism] = mech.get(r.primary_mechanism, 0) + 1
            rc = r.diagnostic_grounds.get('regime_context', {})
            ec = r.diagnostic_grounds.get('estimator_context', {})
            n_ring += bool(ec.get('ring_buffer_used', False))
            if r.spatial_verdict is not None:
                n_mixed += bool(r.spatial_verdict.is_mixed_regime_window)
                n_uncomputable += bool(r.spatial_verdict.outcome == 'UNCOMPUTABLE')
            dt_ = rc.get('disagreement_type', 'none')
            dis[dt_] = dis.get(dt_, 0) + 1
            ov = any(r.end_frame >= a and r.start_frame <= b for a, b in lab_eps)
            if r.suppression_candidate:
                n_supp += 1
                n_supp_ov += bool(ov)
            else:
                kept[r.start_frame : r.end_frame + 1] = True
        row['arms'][arm].update({
            'n_candidate_episodes': len(recs),
            'n_mixed_regime_windows': n_mixed, 'n_ring_buffer_used': n_ring,
            'n_uncomputable_verdicts': n_uncomputable,
            'mechanism_counts': mech, 'disagreement_types': dis,
            'n_suppression_candidates': n_supp,
            'suppression_candidates_overlapping_labeled': n_supp_ov,
            'kept_labeled_episode_capture': sum(1 for e in lab_eps if _captured(e, kept)),
            'diagnose_episodes_cpu_s': round(t_diag, 3),
        })

        lc = {}
        for pm in ('online_causal', 'ex_post'):
            t0 = time.process_time()
            sim = simulate_episode_management(
                recs, ep_in, X_std=Zte, spatial_diag=sp, policy_mode=pm,
                lookback_X=Ztr[-512:], lookback_regimes=tr_reg[-512:])
            dt_s = time.process_time() - t0
            mm = np.zeros(n_test, dtype=bool)
            for fr in sim['active_managed_frames']:
                mm[int(fr)] = True
            dstat = sim['promotion_delay_frames']
            lc[pm] = {
                'n_raw_episodes': sim['n_raw_episodes'],
                'n_emitted_notifications': sim['n_emitted_notifications'],
                'n_held_resolved_quietly': sim['n_held_resolved_quietly'],
                'n_aggregated_followup_updates': sim['n_aggregated_followup_updates'],
                'notification_reduction_ratio': sim['notification_reduction_ratio'],
                'action_counts': sim['action_counts'],
                'delay_frames_mean': float(dstat['mean']),
                'delay_frames_median': float(dstat['median']),
                'delay_frames_p95': float(dstat['p95']),
                'delay_frames_max': int(dstat['max']),
                'n_delayed_gt_0': int(dstat['n_delayed_gt_0']),
                'managed_labeled_episode_capture': sum(1 for e in lab_eps if _captured(e, mm)),
                'cpu_s': round(dt_s, 3),
            }
        row['arms'][arm]['lifecycle'] = lc

    row['timing_s']['peak_rss_mb'] = round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    return row


# --------------------------------------------------------------- aggregation

def _cp_upper(k: int, n: int, conf: float = 0.95) -> float:
    """One-sided Clopper-Pearson upper bound for a binomial proportion."""
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(200):                      # bisection on the exact tail
        mid = 0.5 * (lo + hi)
        # P(X <= k | p = mid) = 1 - conf  at the upper bound
        tail = sum(_binom_pmf(i, n, mid) for i in range(0, k + 1))
        if tail > 1.0 - conf:
            lo = mid
        else:
            hi = mid
    return hi


def _binom_pmf(k: int, n: int, p: float) -> float:
    from math import comb
    if p <= 0.0:
        return 1.0 if k == 0 else 0.0
    if p >= 1.0:
        return 1.0 if k == n else 0.0
    return comb(n, k) * (p ** k) * ((1.0 - p) ** (n - k))


def aggregate(rows: List[dict], elapsed_s: float) -> dict:
    res = check_resolution({r['machine']: r['n_labeled_episodes'] for r in rows})
    N = sum(r['n_labeled_episodes'] for r in rows)

    arms = ('M0_gate1_binary', 'M1_gate1_binary_or_unknown', 'M2_v4',
            'M3_v5_spec', 'M4_v5_always_precise', 'M5_v5_adaptive_causal')

    def s(arm: str, key: str) -> int:
        return int(sum(r['arms'][arm].get(key, 0) for r in rows))

    def m(arm: str, key: str) -> float:
        v = [r['arms'][arm][key] for r in rows if key in r['arms'][arm]]
        return round(float(np.mean(v)), 4) if v else 0.0

    totals: Dict[str, dict] = {}
    for a in arms:
        t: Dict[str, object] = {'capture': s(a, 'capture') or s(a, 'capture_combined')}
        if a.startswith(('M2', 'M3', 'M4', 'M5')):
            t.update({
                'capture_combined': s(a, 'capture_combined'),
                'capture_stage1_only': s(a, 'capture_stage1_only'),
                'capture_stage2': s(a, 'capture_stage2'),
                'capture_audit_only': s(a, 'capture_audit_only'),
                'additional_capture_over_m1': s(a, 'additional_capture_over_m1'),
                'mean_stage2_active_fraction': m(a, 'stage2_active_fraction'),
                'mean_coarse_scout_od2_fraction': m(a, 'coarse_scout_od2_fraction'),
                'mean_equivalent_od2_compute_fraction': m(a, 'equivalent_od2_compute_fraction'),
                'mean_silent_audit_fraction': m(a, 'silent_audit_fraction'),
                'total_cpu_s': round(float(sum(r['arms'][a]['cpu_s'] for r in rows)), 2),
            })
        totals[a] = t

    for a in ('M2_v4', 'M3_v5_spec'):
        totals[a].update({
            'n_candidate_episodes': s(a, 'n_candidate_episodes'),
            'n_mixed_regime_windows': s(a, 'n_mixed_regime_windows'),
            'n_ring_buffer_used': s(a, 'n_ring_buffer_used'),
            'n_uncomputable_verdicts': s(a, 'n_uncomputable_verdicts'),
            'n_suppression_candidates': s(a, 'n_suppression_candidates'),
            'suppression_candidates_overlapping_labeled':
                s(a, 'suppression_candidates_overlapping_labeled'),
            'kept_labeled_episode_capture': s(a, 'kept_labeled_episode_capture'),
        })
        lc_agg = {}
        for pm in ('online_causal', 'ex_post'):
            raw = int(sum(r['arms'][a]['lifecycle'][pm]['n_raw_episodes'] for r in rows))
            emit = int(sum(r['arms'][a]['lifecycle'][pm]['n_emitted_notifications'] for r in rows))
            lc_agg[pm] = {
                'n_raw_episodes': raw, 'n_emitted_notifications': emit,
                'notification_reduction_ratio': round(1.0 - emit / max(raw, 1), 4),
                'n_held_resolved_quietly': int(sum(
                    r['arms'][a]['lifecycle'][pm]['n_held_resolved_quietly'] for r in rows)),
                'managed_labeled_episode_capture': int(sum(
                    r['arms'][a]['lifecycle'][pm]['managed_labeled_episode_capture']
                    for r in rows)),
                'delay_frames_mean': round(float(np.mean(
                    [r['arms'][a]['lifecycle'][pm]['delay_frames_mean'] for r in rows])), 3),
                'delay_frames_max': int(max(
                    r['arms'][a]['lifecycle'][pm]['delay_frames_max'] for r in rows)),
            }
        totals[a]['lifecycle'] = lc_agg

    # ------------------------------------------- non-inferiority, section 6
    b = int(sum(max(0, r['arms']['M2_v4']['capture_combined']
                    - r['arms']['M3_v5_spec']['capture_combined']) for r in rows))
    c = int(sum(max(0, r['arms']['M3_v5_spec']['capture_combined']
                    - r['arms']['M2_v4']['capture_combined']) for r in rows))
    diff = (b - c) / max(N, 1)
    ub = _cp_upper(b, max(N, 1)) if b >= c else _cp_upper(b, max(N, 1))
    ni = {
        'margin': NI_MARGIN, 'n_episodes': N,
        'v4_only_captured_lower_bound_count': b,
        'v5_only_captured_lower_bound_count': c,
        'point_difference_v4_minus_v5': round(diff, 4),
        'one_sided_95_upper_bound_on_v4_advantage': round(ub, 4),
        'non_inferiority_claimed': bool(ub < NI_MARGIN and res.decision == 'GO'),
        'note': ('per-machine capture counts bound the per-episode discordance; the bound is '
                 'conservative. A claim needs the upper bound below the margin AND a GO from '
                 'check_resolution -- absence of a significant difference is not accepted.'),
    }

    return {
        'version': 'v5_independent_confirmation',
        'pinned': {'v4': '38f442c', 'v5': 'e2c773a'},
        'pre_registration': 'doc/explorations/v5_independent_confirmation.md',
        'exploratory_four_excluded': sorted(EXPLORATORY_FOUR),
        'machines_run': [r['machine'] for r in rows],
        'resolution': {'decision': res.decision, 'reason': res.reason},
        'n_labeled_episodes': N,
        'n_test_frames': int(sum(r['n_test'] for r in rows)),
        'totals': totals,
        'non_inferiority': ni,
        'timing_s': {
            'total_gate1_cpu_s': round(float(sum(
                r['timing_s']['frozen_gate1_cpu_s'] for r in rows)), 1),
            'max_peak_rss_mb': max(r['timing_s']['peak_rss_mb'] for r in rows),
            'wall_s': round(elapsed_s, 1),
        },
        'per_machine': rows,
    }


def main() -> dict:
    t0 = time.time()
    rows = []
    for mach in confirmation_machines():
        ck = CKPT / f'{mach}.json'
        if not ck.exists():
            print(f'  {mach}: MISSING checkpoint', flush=True)
            continue
        rows.append(json.loads(ck.read_text()))
    if not rows:
        raise RuntimeError('no checkpoints; run the shards first')
    out = aggregate(rows, time.time() - t0)
    OUT.write_text(json.dumps(out, indent=2))
    return out


if __name__ == '__main__':
    if len(sys.argv) > 1:
        tt = time.time()
        for mm_ in sys.argv[1:]:
            ckp = CKPT / f'{mm_}.json'
            if ckp.exists():
                print(f'  {mm_}: from checkpoint', flush=True)
                continue
            ckp.write_text(json.dumps(evaluate(mm_), indent=2))
            print(f'  {mm_}: done ({round(time.time() - tt, 1)}s)', flush=True)
        raise SystemExit(0)
    sm = main()
    print(json.dumps({k: v for k, v in sm.items()
                      if k not in ('per_machine',)}, indent=2)[:4000])
