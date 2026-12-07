"""Final independent confirmation of v5.1 on the 24 SMD confirmation machines.

Pre-registration: doc/explorations/v51_final_confirmation.md, written and
committed before any v5.1 number was read. Pinned: v5.1 = 2356556, tag
`v5.1-causal-sequential`, ortho_cusum.py digest 73502639a52be83b, asserted
before any data is read.

This harness ADDS arms M6 and M7. It does not touch, re-run or overwrite the
v5 confirmation (M0-M5), whose per-machine checkpoints and aggregate stay
exactly as committed. The frozen Gate 1 output is reused from the v5 run and
every cache file is verified against its SHA256 manifest first; a single
mismatch aborts.

The 24 confirmation machines were already read once, during the v5
confirmation. No v5.1 parameter or threshold is adjusted here, but this is not
a held-out evaluation and is not reported as one.

GOVERNANCE: hard-locked to the complement of Carbon's exploratory four. Passing
one of those four raises before any data is read.

Arms (section 3 of the pre-registration):
    M0  frozen Gate 1, native binary
    M1  frozen Gate 1, binary | unknown
    M6  v5.1 causal sequential allocator, spec extra budget 0.02
    M7  v5.1 causal sequential allocator, extra budget 0.0

M6 and M7 differ ONLY in extra_silent_audit_budget. Under v5 those two settings
were a correctness boundary (F1); under v5.1 both are online-causal, verified
in tests/gate2/test_v51_causal_sequential.py and
tests/gate2/experiments/v51_end_to_end_causality.py, so the pair now measures
only what the extra budget buys.

Also measures, for the commercial PoC question: per-frame processing latency
distribution, measured CPU seconds, peak RSS, and compute-budget adherence.

Run (shard):  PYTHONPATH=. python tests/gate2/experiments/confirm_v51_smd.py machine-1-1 ...
Run (aggregate): PYTHONPATH=. python tests/gate2/experiments/confirm_v51_smd.py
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

OUT = pathlib.Path(__file__).resolve().parent / 'confirm_v51_smd.json'
V51_DIGEST = '73502639a52be83b'
MANIFEST = pathlib.Path(__file__).resolve().parent / 'confirm_gate1_cache_manifest.json'
V5_CKPT = (pathlib.Path(__file__).resolve().parents[3]
           / 'results' / 'v5_confirmation' / 'per_machine')
CKPT = (pathlib.Path(__file__).resolve().parents[3]
        / 'results' / 'v51_confirmation' / 'per_machine')
CKPT.mkdir(parents=True, exist_ok=True)
G1C = (pathlib.Path(__file__).resolve().parents[3]
       / 'results' / 'v5_confirmation' / 'gate1_cache')


def _assert_pinned_v51() -> str:
    import hashlib
    mod = (pathlib.Path(__file__).resolve().parents[3]
           / 'lambda3_detector' / 'gate2' / 'ortho_cusum.py')
    dg = hashlib.sha256(mod.read_bytes()).hexdigest()
    if dg[:16] != V51_DIGEST:
        raise RuntimeError(
            f'ortho_cusum.py digest {dg[:16]} is not the pinned v5.1 digest {V51_DIGEST}; '
            f'refusing to label the result v5.1.')
    return dg


def _verify_gate1_cache(machine: str) -> None:
    """Reuse Gate 1 only on proof that the cached bytes are the v5 run's own."""
    import hashlib
    man = json.loads(MANIFEST.read_text())['files']
    for name in (f'{machine}.npz', f'{machine}.json'):
        if name not in man:
            raise RuntimeError(f'{name} is not in the Gate 1 cache manifest')
        p = G1C / name
        if not p.exists():
            raise RuntimeError(f'Gate 1 cache file missing: {p}')
        dg = hashlib.sha256(p.read_bytes()).hexdigest()
        if dg != man[name]['sha256']:
            raise RuntimeError(
                f'Gate 1 cache {name} digest {dg[:16]} != manifest {man[name]["sha256"][:16]}; '
                f'refusing to reuse it.')


_assert_pinned_v51()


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
    _verify_gate1_cache(machine)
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

    raise RuntimeError(
        'the v5.1 confirmation reuses the frozen Gate 1 cache and never refits it; '
        f'no verified cache for {machine!r}')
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
        'M6_v51_spec': ('E_adaptive_allocator', SPEC_EXTRA_BUDGET),
        'M7_v51_zero': ('E_adaptive_allocator', 0.0),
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
            'extra_audit_fraction': round(float(np.asarray(
                r.extra_audit_evaluated_mask).mean()), 4)
            if r.extra_audit_evaluated_mask is not None else 0.0,
            'capture_realtime': sum(
                1 for e in lab_eps
                if r.realtime_flagged is not None and _captured(e, np.asarray(r.realtime_flagged))),
            'n_retrospective_reanalyzed_frames': int(np.asarray(
                r.retrospective_reanalyzed_mask).sum())
            if r.retrospective_reanalyzed_mask is not None else 0,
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
    sp_v5 = SpatialMomentDiagnosis(
        moments=moments, min_reference_windows=MIN_REF_WINDOWS, z_threshold=Z_THRESHOLD,
        estimator_mode='E_regime_ring_multiresolution', base_window_size=W_SHORT,
        long_window_size=w_long, ring_saddle_frames=RING_SADDLE,
    ).fit([Ztr], reference_regimes=[tr_reg])
    t_fit_v5 = time.process_time() - t0
    row['timing_s']['spatial_fit_v51_cpu_s'] = round(t_fit_v5, 3)

    ep_in = dict(pred)
    ep_in['thresholds_per_regime'] = bundle['thresholds_per_regime']

    for arm, sp, cu in (('M6_v51_spec', sp_v5, cusum_res['M6_v51_spec']),
                        ('M7_v51_zero', sp_v5, cusum_res['M7_v51_zero'])):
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

    # ------------------------------- PoC: per-frame online latency distribution
    chunk = 64
    lat_ms: List[float] = []
    for st in range(0, n_test, chunk):
        en = min(n_test, st + chunk)
        t0 = time.perf_counter()
        ts.score_series(
            Zte[:en], regimes=regimes[:en],
            lookback_prefix=Ztr[-64:], lookback_regimes=tr_reg[-64:],
            unknown_mask=unknown[:en], nonfire_exclude_mask=binary[:en],
            wakeup_mode='E_adaptive_allocator',
            extra_silent_audit_budget=SPEC_EXTRA_BUDGET)
        lat_ms.append(1000.0 * (time.perf_counter() - t0) / float(en - st))
        if st > 8 * chunk and len(lat_ms) >= 64:
            break                      # 64 prefixes is enough for a distribution
    la = np.asarray(lat_ms, dtype=float)
    row['poc_latency_ms_per_frame'] = {
        'n_chunks': int(la.size), 'chunk_frames': chunk,
        'mean': round(float(la.mean()), 4), 'p50': round(float(np.percentile(la, 50)), 4),
        'p95': round(float(np.percentile(la, 95)), 4),
        'p99': round(float(np.percentile(la, 99)), 4), 'max': round(float(la.max()), 4),
        'note': 'prefix-replay cost per frame of the whole Gate 2 pass, not an '
                'incremental-update cost; it is an upper bound on online latency.',
    }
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

    arms = ('M0_gate1_binary', 'M1_gate1_binary_or_unknown',
            'M6_v51_spec', 'M7_v51_zero')

    def s(arm: str, key: str) -> int:
        return int(sum(r['arms'][arm].get(key, 0) for r in rows))

    def m(arm: str, key: str) -> float:
        v = [r['arms'][arm][key] for r in rows if key in r['arms'][arm]]
        return round(float(np.mean(v)), 4) if v else 0.0

    totals: Dict[str, dict] = {}
    for a in arms:
        t: Dict[str, object] = {'capture': s(a, 'capture') or s(a, 'capture_combined')}
        if a.startswith(('M6', 'M7')):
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
                'mean_extra_audit_fraction': m(a, 'extra_audit_fraction'),
                'capture_realtime': s(a, 'capture_realtime'),
                'n_retrospective_reanalyzed_frames': s(a, 'n_retrospective_reanalyzed_frames'),
                'total_cpu_s': round(float(sum(r['arms'][a]['cpu_s'] for r in rows)), 2),
            })
        totals[a] = t

    for a in ('M6_v51_spec', 'M7_v51_zero'):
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

    # ---------------- non-inferiority, pre-registered: v5.1 vs the v5 arms
    v5_rows = {}
    for r in rows:
        ck = V5_CKPT / f"{r['machine']}.json"
        if ck.exists():
            v5_rows[r['machine']] = json.loads(ck.read_text())

    def _ni(comparator_arm: str, v51_arm: str) -> dict:
        b = c = 0
        n_paired = 0
        for r in rows:
            prev = v5_rows.get(r['machine'])
            if prev is None:
                continue
            n_paired += r['n_labeled_episodes']
            k_old = int(prev['arms'][comparator_arm]['capture_combined'])
            k_new = int(r['arms'][v51_arm]['capture_combined'])
            b += max(0, k_old - k_new)
            c += max(0, k_new - k_old)
        ub = _cp_upper(b, max(n_paired, 1))
        return {
            'comparator': comparator_arm, 'v51_arm': v51_arm,
            'margin': NI_MARGIN, 'n_paired_episodes': n_paired,
            'comparator_only_captured_lower_bound_count': b,
            'v51_only_captured_lower_bound_count': c,
            'point_difference_comparator_minus_v51': round((b - c) / max(n_paired, 1), 4),
            'one_sided_95_upper_bound_on_comparator_advantage': round(ub, 4),
            'non_inferiority_claimed': bool(ub < NI_MARGIN and res.decision == 'GO'),
            'note': ('per-machine capture counts bound the per-episode discordance; the bound '
                     'is conservative. A claim needs the upper bound below the margin AND a GO '
                     'from check_resolution -- absence of a significant difference is not '
                     'accepted as evidence either way.'),
        }

    ni = {
        'v51_zero_vs_v5_causal_safe': _ni('M5_v5_adaptive_causal', 'M7_v51_zero'),
        'v51_spec_vs_v5_spec': _ni('M3_v5_spec', 'M6_v51_spec'),
        'v51_spec_vs_v4': _ni('M2_v4', 'M6_v51_spec'),
    }

    poc = {
        'latency_ms_per_frame_mean_over_machines': round(float(np.mean(
            [r['poc_latency_ms_per_frame']['mean'] for r in rows])), 4),
        'latency_ms_per_frame_p95_max_over_machines': round(float(max(
            r['poc_latency_ms_per_frame']['p95'] for r in rows)), 4),
        'latency_ms_per_frame_p99_max_over_machines': round(float(max(
            r['poc_latency_ms_per_frame']['p99'] for r in rows)), 4),
        'latency_ms_per_frame_worst_single_chunk': round(float(max(
            r['poc_latency_ms_per_frame']['max'] for r in rows)), 4),
        'compute_budget_target': 0.40,
        'compute_budget_met_M6': bool(
            totals['M6_v51_spec']['mean_equivalent_od2_compute_fraction'] < 0.40),
        'compute_budget_met_M7': bool(
            totals['M7_v51_zero']['mean_equivalent_od2_compute_fraction'] < 0.40),
    }

    return {
        'version': 'v51_final_independent_confirmation',
        'pinned': {'v4': '38f442c', 'v5': 'e2c773a', 'v51': '2356556'},
        'ortho_cusum_digest_prefix': V51_DIGEST,
        'gate1_reused_from': 'results/v5_confirmation/gate1_cache (SHA256-verified)',
        'data_already_read': ('the 24 confirmation machines were read during the v5 '
                              'confirmation; this is not a held-out evaluation'),
        'poc': poc,
        'pre_registration': 'doc/explorations/v51_final_confirmation.md',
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
