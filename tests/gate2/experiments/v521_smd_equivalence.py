"""Section 2.6 of the V5.2.1 pre-registration: F10 on real data, 24 SMD machines.

Re-run of the PR #33 real-data arm against V5.2.1. The V5.2 results are NOT
overwritten: this harness writes to results/v521_confirmation/ and to
v521_smd_equivalence.json, and reads the same SHA256-verified Gate 1 cache so
Gate 1 is not recomputed from different bytes.

Three comparisons are kept DISTINCT, because they answer different questions:
  * fixed-vs-oracle  -- does a fixed chunking reproduce the V5.1 batch result
  * random-vs-oracle -- does an adversarial chunking reproduce it
  * fixed-vs-random  -- is the streaming result chunk-invariant in its own right,
                        with no oracle involved
PR #33 found the first two held for fixed64 (24/24) but not for fixed500 (6/24)
or random (6/24); those are the counter-examples this run must clear.

Original V5.2 docstring follows.

Section 7 of the V5.2 pre-registration: implementation equivalence on real data.

For each of the 24 SMD confirmation machines this harness
  1. verifies the frozen Gate 1 cache against its SHA256 manifest,
  2. REFITS Gate 1 with the same entry point and checks the refit reproduces
     the verified cache bit-for-bit -- a mismatch is itself a finding, not a
     reason to continue,
  3. builds the V5.1 batch pipeline from the refit model and runs it
     (`score_series` -> `diagnose_episodes` -> `simulate_episode_management`
     with `policy_mode='online_causal'`) as the oracle,
  4. runs the identical data through `NSADStreamingEngine` in chunks, and
  5. compares the observation arrays, the retrospective triage channel and the
     notification decisions.

This is an implementation-equivalence check under the already-reported V5.1
evaluation conditions. It is NOT a detection-performance evaluation on new
data, and no threshold or parameter is adjusted here.

Writes per-machine checkpoints to results/v521_confirmation/per_machine/ (which
is gitignored) and the aggregate to v521_smd_equivalence.json. It never writes
into results/v5_confirmation/ or results/v51_confirmation/, and it never
rewrites the Gate 1 cache.

Run (shard):     PYTHONPATH=. python tests/gate2/experiments/v52_smd_equivalence.py machine-1-1 ...
Run (aggregate): PYTHONPATH=. python tests/gate2/experiments/v52_smd_equivalence.py
"""

from __future__ import annotations

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import hashlib  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from typing import Dict, List  # noqa: E402

import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.gate2.experiments._v52_fixture import (  # noqa: E402
    CUSUM_BLOCK_LEN, EXTRA_BUDGET, FLOAT_ATOL, FLOAT_RTOL, MIN_REF_WINDOWS,
    RING_SADDLE, W_SHORT, WAKEUP, Z_THRESHOLD,
)
from tests.gate2.experiments._v521_fixture import (  # noqa: E402
    RETRO_LAG, assert_v521_pinned as assert_pinned,
)
from lambda3_detector.gate2 import (  # noqa: E402
    RegimeMoments, SpatialMomentDiagnosis, TwoStageOrthoCUSUM,
    diagnose_episodes, simulate_episode_management,
)
from lambda3_detector.gate2.streaming_engine import NSADStreamingEngine  # noqa: E402
from tests.smd import smd_datasets as data  # noqa: E402
from tests.smd.phase2a.block_nsad import BlockNSAD  # noqa: E402

EXPLORATORY_FOUR = frozenset({'machine-1-4', 'machine-2-3', 'machine-2-8', 'machine-3-4'})
G1C = ROOT / 'results' / 'v5_confirmation' / 'gate1_cache'
MANIFEST = pathlib.Path(__file__).resolve().parent / 'confirm_gate1_cache_manifest.json'
PM = ROOT / 'results' / 'v521_confirmation' / 'per_machine'
OUT = pathlib.Path(__file__).resolve().parent / 'v521_smd_equivalence.json'

# chunk schedules exercised on real data (section 7); independent of Carbon's
CHUNK_SCHEDULES = ('fixed64', 'fixed500', 'random')
OBS_FIELDS = ('stage1_ratio', 'realtime_ratio', 'realtime_stage2_ratio',
              'realtime_flagged', 'realtime_stage2_flagged', 'realtime_audit_flagged',
              'frozen_cumulative_ledger', 'stabilized_regimes',
              'dominant_sensor', 'dominant_sign')


def _guard(m: str) -> None:
    if m in EXPLORATORY_FOUR:
        raise RuntimeError(f'GOVERNANCE BLOCK: {m!r} is one of the exploratory four.')


def confirmation_machines() -> List[str]:
    return [m for m in data.machine_ids() if m not in EXPLORATORY_FOUR]


def _verify_cache(m: str) -> Dict[str, str]:
    man = json.loads(MANIFEST.read_text())['files']
    got = {}
    for name in (f'{m}.npz', f'{m}.json'):
        if name not in man:
            raise RuntimeError(f'{name} is not in the Gate 1 cache manifest')
        p = G1C / name
        dg = hashlib.sha256(p.read_bytes()).hexdigest()
        if dg != man[name]['sha256']:
            raise RuntimeError(f'Gate 1 cache {name} digest != manifest; refusing to reuse.')
        got[name] = dg[:16]
    return got


def _cached_gate1(m: str) -> dict:
    z = np.load(G1C / f'{m}.npz')
    meta = json.loads((G1C / f'{m}.json').read_text())
    return {'binary': z['binary'], 'unknown_mask': z['unknown_mask'], 'score': z['score'],
            'regimes': z['regimes'], 'severity_margin': z['severity_margin'],
            'per_scorer': {sn: z[f'ps_{sn}'] for sn in meta['scorer_names']},
            'train_regimes': z['train_regimes'],
            'thresholds_per_regime': {int(k): v for k, v in
                                      meta['thresholds_per_regime'].items()},
            'K_eff': int(meta['K_eff']), 'scorer_names': meta['scorer_names']}


def _refit_matches_cache(pred, cached) -> dict:
    """Bit-for-bit comparison of the Gate 1 refit against the verified cache."""
    rep = {}
    for k in ('binary', 'unknown_mask', 'score', 'regimes', 'severity_margin'):
        a = np.asarray(pred[k])
        b = np.asarray(cached[k])
        if a.shape != b.shape:
            rep[k] = {'shape_mismatch': [list(a.shape), list(b.shape)]}
            continue
        af, bf = a.astype(float), b.astype(float)
        nb = int(np.sum(~np.isclose(af, bf, rtol=0.0, atol=0.0, equal_nan=True)))
        nt = int(np.sum(~np.isclose(af, bf, rtol=FLOAT_RTOL, atol=FLOAT_ATOL,
                                    equal_nan=True)))
        if nb or nt:
            rep[k] = {'n_not_bit_identical': nb, 'n_outside_tolerance': nt,
                      'max_abs_difference': float(np.nanmax(np.abs(af - bf)))}
    for sn in cached['scorer_names']:
        if sn not in pred['per_scorer']:
            rep[f'per_scorer::{sn}'] = {'missing_in_refit': True}
            continue
        a = np.asarray(pred['per_scorer'][sn], dtype=float)
        b = np.asarray(cached['per_scorer'][sn], dtype=float)
        nt = int(np.sum(~np.isclose(a, b, rtol=FLOAT_RTOL, atol=FLOAT_ATOL, equal_nan=True)))
        nb = int(np.sum(~np.isclose(a, b, rtol=0.0, atol=0.0, equal_nan=True)))
        if nb or nt:
            rep[f'per_scorer::{sn}'] = {
                'n_not_bit_identical': nb, 'n_outside_tolerance': nt,
                'max_abs_difference': float(np.nanmax(np.abs(a - b)))}
    return rep


def _schedule(name: str, n: int, seed: int) -> List[int]:
    if name == 'fixed64':
        return [64] * (n // 64) + ([n % 64] if n % 64 else [])
    if name == 'fixed500':
        return [500] * (n // 500) + ([n % 500] if n % 500 else [])
    if name == 'random':
        rng = np.random.default_rng(seed)
        out, s = [], 0
        while s < n:
            k = int(min(rng.integers(1, 400), n - s))
            out.append(k)
            s += k
        return out
    raise ValueError(name)


def _dec_key(d) -> str:
    return (f'{int(d.start_frame)}|{int(d.end_frame)}|{d.primary_mechanism}|{d.action}|'
            f'{int(d.emits_notification)}|{d.notification_frame}')


def _ep_key(r) -> str:
    return f'{int(r.start_frame)}|{int(r.end_frame)}|{r.primary_mechanism}'


def evaluate(machine: str) -> dict:
    _guard(machine)
    digests = _verify_cache(machine)
    cached = _cached_gate1(machine)

    tr, te = data.load_train(machine), data.load_test(machine)
    n_test, d = te.shape

    t0 = time.process_time()
    g1 = BlockNSAD().fit_blocks([tr], lookback_train=tr)
    pred = g1.predict(te)
    t_g1 = time.process_time() - t0
    refit_report = _refit_matches_cache(pred, cached)

    det = g1.det
    dead = tr.std(axis=0) <= 1e-8
    safe_sd = np.where(dead, 1.0, det.clean_sd)
    Ztr, Zte = (tr - det.clean_mu) / safe_sd, (te - det.clean_mu) / safe_sd
    tr_reg = det.gmm.predict((tr - det.clean_mu) / det.clean_sd).astype(np.int32)
    covs = np.asarray(det.gmm.covariances_).copy()
    if np.any(dead):
        fix = np.where(dead, det.clean_sd / safe_sd, 1.0)
        covs = covs * (fix[None, :, None] * fix[None, None, :])
    mom = RegimeMoments.from_means_covs(
        np.asarray(det.gmm.means_) * np.where(dead, det.clean_sd / safe_sd, 1.0)[None, :],
        covs, np.asarray(det.gmm.weights_), reg_lambda=1e-3)
    w_long = max(64, 2 * d)
    sp = SpatialMomentDiagnosis(
        moments=mom, min_reference_windows=MIN_REF_WINDOWS, z_threshold=Z_THRESHOLD,
        estimator_mode='E_regime_ring_multiresolution', base_window_size=W_SHORT,
        long_window_size=w_long, ring_saddle_frames=RING_SADDLE,
    ).fit([Ztr], reference_regimes=[tr_reg])
    blocks = [Ztr[b:b + CUSUM_BLOCK_LEN] for b in range(0, len(Ztr), CUSUM_BLOCK_LEN)]
    breg = [tr_reg[b:b + CUSUM_BLOCK_LEN] for b in range(0, len(tr_reg), CUSUM_BLOCK_LEN)]
    ts = TwoStageOrthoCUSUM().fit(blocks, moments=mom, reference_regimes=breg)

    # -------------------------------------------------------- V5.1 batch oracle
    binary = np.asarray(pred['binary'], dtype=int) > 0
    unknown = np.asarray(pred['unknown_mask'], dtype=bool)
    regimes = np.asarray(pred['regimes'], dtype=np.int32)
    t0 = time.process_time()
    oc = ts.score_series(
        Zte, regimes=regimes, lookback_prefix=Ztr[-64:], lookback_regimes=tr_reg[-64:],
        unknown_mask=unknown, nonfire_exclude_mask=binary,
        wakeup_mode=WAKEUP, extra_silent_audit_budget=EXTRA_BUDGET)
    ep_in = dict(pred)
    ep_in['thresholds_per_regime'] = cached['thresholds_per_regime']
    recs = diagnose_episodes(Zte, ep_in, sp, oc,
                             lookback_X=Ztr[-512:], lookback_regimes=tr_reg[-512:])
    sim = simulate_episode_management(
        recs, ep_in, X_std=Zte, spatial_diag=sp, policy_mode='online_causal',
        lookback_X=Ztr[-512:], lookback_regimes=tr_reg[-512:])
    t_batch = time.process_time() - t0
    batch_eps = sorted(_ep_key(r) for r in recs)
    batch_decs = sorted(_dec_key(dd) for dd in sim['decisions'])

    # ------------------------------------------------------ V5.2 streaming runs
    rows = []
    for si, sname in enumerate(CHUNK_SCHEDULES):
        eng = NSADStreamingEngine(
            g1, ts, sp, wakeup_mode=WAKEUP, extra_silent_audit_budget=EXTRA_BUDGET,
            gate2_mu=det.clean_mu, gate2_sd=safe_sd,
            cusum_lookback_X=Ztr[-64:], cusum_lookback_regimes=tr_reg[-64:],
            ring_lookback_X=Ztr[-512:], ring_lookback_regimes=tr_reg[-512:])
        outs, s = [], 0
        t0 = time.process_time()
        for k in _schedule(sname, n_test, 90_000 + si):
            outs.append(eng.process_chunk(te[s:s + k]))
            s += k
        flush = eng.flush()
        t_stream = time.process_time() - t0

        def catf(f):
            return np.concatenate([np.asarray(getattr(o, f)) for o in outs])

        obs_bad = {}
        pairs = {'stage1_ratio': oc.stage1_ratio, 'realtime_ratio': oc.realtime_ratio,
                 'realtime_stage2_ratio': oc.realtime_stage2_ratio,
                 'realtime_flagged': oc.realtime_flagged,
                 'realtime_stage2_flagged': oc.realtime_stage2_flagged,
                 'realtime_audit_flagged': oc.realtime_audit_flagged,
                 'frozen_cumulative_ledger': oc.frozen_cumulative_ledger,
                 'stabilized_regimes': oc.regimes,
                 'dominant_sensor': oc.dominant_sensor, 'dominant_sign': oc.dominant_sign}
        max_err = 0.0
        for f, ref in pairs.items():
            if ref is None:
                continue
            a = catf(f).astype(float)
            b = np.asarray(ref).astype(float)
            m = min(len(a), len(b))
            bad = int(np.sum(~np.isclose(a[:m], b[:m], rtol=FLOAT_RTOL, atol=FLOAT_ATOL,
                                         equal_nan=True)))
            err = float(np.nanmax(np.abs(a[:m] - b[:m]))) if m else 0.0
            max_err = max(max_err, err)
            if bad or len(a) != len(b):
                obs_bad[f] = {'n_outside_tolerance': bad, 'max_abs_difference': err,
                              'len_streaming': int(len(a)), 'len_batch': int(len(b))}

        st_eps = sorted([_ep_key(r) for o in outs for r in o.retrospective_v51_episodes]
                        + [_ep_key(r) for r in flush.get('retrospective_v51_episodes', [])])
        st_decs = sorted([_dec_key(dd) for o in outs for dd in o.retrospective_v51_decisions]
                         + [_dec_key(dd) for dd in
                            flush.get('retrospective_v51_decisions', [])])
        rt_notif = [dd for o in outs for dd in o.emitted_notifications]
        rt_keys = sorted(f'{int(dd.start_frame)}|{dd.action}|{dd.notification_frame}'
                         for dd in rt_notif)
        # the maturation clock, read on the engine's own valid-frame counter
        early = []
        vq = 0
        for o in outs:
            vq += int(np.sum(np.asarray(o.observable_mask)))
            for r in o.retrospective_v51_episodes:
                if vq - 1 < int(r.end_frame) + RETRO_LAG:
                    early.append(_ep_key(r))
            for dd in o.retrospective_v51_decisions:
                if vq - 1 < int(dd.end_frame) + RETRO_LAG:
                    early.append(_dec_key(dd))
        rows.append({
            'schedule': sname, 'n_chunks': len(outs),
            'observation_field_diffs': obs_bad,
            'observation_max_abs_error': max_err,
            'observations_equivalent': not obs_bad,
            'retro_episodes_batch': len(batch_eps), 'retro_episodes_streaming': len(st_eps),
            'retro_episodes_only_batch': sorted(set(batch_eps) - set(st_eps))[:20],
            'retro_episodes_only_streaming': sorted(set(st_eps) - set(batch_eps))[:20],
            'retro_decisions_batch': len(batch_decs),
            'retro_decisions_streaming': len(st_decs),
            'retro_decisions_only_batch': sorted(set(batch_decs) - set(st_decs))[:20],
            'retro_decisions_only_streaming': sorted(set(st_decs) - set(batch_decs))[:20],
            'retro_channel_equivalent': (st_eps == batch_eps and st_decs == batch_decs),
            'n_realtime_notifications': len(rt_notif),
            'n_batch_notifications': int(sim['n_emitted_notifications']),
            'streaming_cpu_s': round(t_stream, 3),
            'state_memory_bytes': int(eng.state_memory_bytes()),
            'realtime_notification_keys': rt_keys,
            'retro_episode_keys': st_eps,
            'retro_decision_keys': st_decs,
            'released_before_maturation': sorted(set(early)),
        })

    # fixed-vs-random: chunk invariance with no oracle involved
    base = rows[0]
    cross = []
    for r in rows[1:]:
        cross.append({
            'schedule': r['schedule'], 'against': base['schedule'],
            'retro_episodes_identical':
                r['retro_episode_keys'] == base['retro_episode_keys'],
            'retro_decisions_identical':
                r['retro_decision_keys'] == base['retro_decision_keys'],
            'realtime_notifications_identical':
                r['realtime_notification_keys'] == base['realtime_notification_keys'],
        })

    return {
        'machine': machine, 'n_train': int(len(tr)), 'n_test': int(n_test),
        'n_features': int(d), 'K_selected': int(cached['K_eff']),
        'gate1_cache_digests': digests,
        'gate1_refit_cpu_s': round(t_g1, 3),
        'gate1_refit_vs_verified_cache': refit_report,
        'gate1_refit_reproduces_cache': not refit_report,
        'v51_batch_cpu_s': round(t_batch, 3),
        'schedules': rows,
        'fixed_vs_random': cross,
        'n_batch_notifications': int(sim['n_emitted_notifications']),
    }


def main() -> dict:
    pinned = assert_pinned()
    machines = confirmation_machines()
    rows, missing = [], []
    for m in machines:
        p = PM / f'{m}.json'
        if p.exists():
            rows.append(json.loads(p.read_text()))
        else:
            missing.append(m)
    agg = {
        'pinned': pinned,
        'pre_registration': 'doc/explorations/v521_release_qa.md section 2.6',
        'scope': ('implementation equivalence under the already-reported V5.1 '
                  'evaluation conditions; not a detection-performance evaluation '
                  'on new data'),
        'chunk_schedules': list(CHUNK_SCHEDULES),
        'float_tolerance': {'atol': FLOAT_ATOL, 'rtol': FLOAT_RTOL},
        'n_machines_expected': len(machines),
        'n_machines_done': len(rows),
        'machines_missing': missing,
        'per_machine': rows,
    }
    if rows:
        agg['summary'] = {
            'n_machines': len(rows),
            'gate1_refit_reproduces_cache_all': all(
                r['gate1_refit_reproduces_cache'] for r in rows),
            'machines_where_gate1_refit_differs': [
                r['machine'] for r in rows if not r['gate1_refit_reproduces_cache']],
            'observations_equivalent_all': all(
                s['observations_equivalent'] for r in rows for s in r['schedules']),
            'max_observation_abs_error': max(
                s['observation_max_abs_error'] for r in rows for s in r['schedules']),
            'retro_channel_equivalent_all': all(
                s['retro_channel_equivalent'] for r in rows for s in r['schedules']),
            'machines_where_retro_channel_diverges': sorted({
                r['machine'] for r in rows for s in r['schedules']
                if not s['retro_channel_equivalent']}),
            'n_schedule_runs': sum(len(r['schedules']) for r in rows),
            'n_schedule_runs_retro_divergent': sum(
                1 for r in rows for s in r['schedules'] if not s['retro_channel_equivalent']),
            'fixed_vs_oracle_equivalent': sum(
                1 for r in rows for s in r['schedules']
                if s['schedule'].startswith('fixed') and s['retro_channel_equivalent']),
            'fixed_vs_oracle_runs': sum(
                1 for r in rows for s in r['schedules']
                if s['schedule'].startswith('fixed')),
            'random_vs_oracle_equivalent': sum(
                1 for r in rows for s in r['schedules']
                if s['schedule'] == 'random' and s['retro_channel_equivalent']),
            'random_vs_oracle_runs': sum(
                1 for r in rows for s in r['schedules'] if s['schedule'] == 'random'),
            'fixed_vs_random_chunk_invariant_all': all(
                c['retro_episodes_identical'] and c['retro_decisions_identical']
                and c['realtime_notifications_identical']
                for r in rows for c in r.get('fixed_vs_random', [])),
            'machines_not_chunk_invariant': sorted({
                r['machine'] for r in rows for c in r.get('fixed_vs_random', [])
                if not (c['retro_episodes_identical']
                        and c['retro_decisions_identical']
                        and c['realtime_notifications_identical'])}),
            'realtime_notifications_streaming_total': sum(
                len(r['schedules'][0]['realtime_notification_keys']) for r in rows),
            'batch_notifications_total': sum(
                int(r['n_batch_notifications']) for r in rows),
            'n_released_before_maturation': sum(
                len(s['released_before_maturation'])
                for r in rows for s in r['schedules']),
        }
    OUT.write_text(json.dumps(agg, indent=2) + '\n')
    return agg


if __name__ == '__main__':
    assert_pinned()
    args = [a for a in sys.argv[1:] if not a.startswith('-')]
    if args:
        PM.mkdir(parents=True, exist_ok=True)
        for mm in args:
            ckp = PM / f'{mm}.json'
            if ckp.exists():
                print(f'{mm}: checkpoint exists, skipping')
                continue
            t = time.time()
            ckp.write_text(json.dumps(evaluate(mm), indent=2))
            print(f'{mm}: done in {time.time() - t:.0f}s')
        raise SystemExit(0)
    a = main()
    print(json.dumps(a.get('summary', {'n_machines_done': a['n_machines_done']}), indent=2))
