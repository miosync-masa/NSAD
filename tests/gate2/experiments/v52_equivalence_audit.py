"""Sections 2-4 of the V5.2 pre-registration: equivalence, notification time, causality.

Independent of Carbon's tests: my own chunk schedules, seeds and anomaly
placements (doc/explorations/v52_final_qa.md section 2). The V5.1 batch
pipeline on the same frozen models is the oracle.

Writes v52_equivalence_audit.json beside this file. Nothing frozen is modified.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

import numpy as np  # noqa: E402

from tests.gate2.experiments._v52_fixture import (  # noqa: E402
    EXTRA_BUDGET, L_BLK, RT_FIELDS_ALL, assert_pinned, cat, chunk_schedule, compare,
    fit_models, make_world, new_engine, realtime_sets, run_streaming, v51_oracle,
)

OUT = pathlib.Path(__file__).resolve().parent / 'v52_equivalence_audit.json'

SCHEDULES = ('one', 'fixed7', 'fixed13', 'fixed16', 'fixed64', 'fixed97', 'fixed112',
             'fixed128', 'fixed333', 'fixed900', 'random1', 'random2', 'random3',
             'random4', 'random5', 'boundary_in_every_anomaly')


def equivalence_matrix() -> dict:
    tr, te, truth = make_world(20261207)
    M = fit_models(tr)
    ora = v51_oracle(M, te)
    rows, rt_ref = [], None
    for sch in SCHEDULES:
        lens = chunk_schedule(sch, len(te), truth)
        t0 = time.perf_counter()
        eng, outs, deliveries = run_streaming(M, te, lens)
        fl = eng.flush()
        dt = time.perf_counter() - t0
        rep = compare(outs, ora, flush_out=fl)

        # real-time channel invariance across schedules, judged against 1-frame
        rt_eps, rt_decs = realtime_sets(outs, fl)
        rt_arrays = {f: cat(outs, f) for f in RT_FIELDS_ALL}
        if rt_ref is None:
            rt_ref = (rt_eps, rt_decs, rt_arrays, sch)
            rt_cmp = {'reference': True}
        else:
            arr_bad = {}
            for f in RT_FIELDS_ALL:
                a, b = rt_arrays[f], rt_ref[2][f]
                if a.dtype == bool or np.issubdtype(a.dtype, np.integer):
                    n = int(np.sum(a != b))
                else:
                    n = int(np.sum(~np.isclose(a, b, rtol=0.0, atol=0.0, equal_nan=True)))
                if n:
                    arr_bad[f] = n
            rt_cmp = {
                'reference': False,
                'array_fields_differing_from_one_frame': arr_bad,
                'episodes_differ': sorted(map(str, rt_eps ^ rt_ref[0])),
                'decisions_differ': sorted(map(str, rt_decs ^ rt_ref[1])),
                'identical_to_one_frame': (not arr_bad) and rt_eps == rt_ref[0]
                                          and rt_decs == rt_ref[1],
            }

        # recorded vs delivered notification time
        early = [d for d in deliveries if d['notification_frame'] is not None
                 and d['delivery_last_index'] < d['notification_frame']]
        lag = [d['delivery_last_index'] - d['notification_frame'] for d in deliveries
               if d['notification_frame'] is not None]
        rows.append({
            'schedule': sch, 'n_chunks': len(lens), 'max_chunk': int(max(lens)),
            'wall_s': round(dt, 2),
            'batch_equivalent_retrospective_channel': rep['equivalent'],
            'max_float_error': rep['max_float_error'],
            'observation_field_diffs': rep['field_diffs'],
            'retro_episodes_streaming': rep['n_episodes_streaming'],
            'retro_episodes_batch': rep['n_episodes_batch'],
            'retro_episodes_only_streaming': [list(e) for e in rep['episodes_only_streaming']],
            'retro_episodes_only_batch': [list(e) for e in rep['episodes_only_batch']],
            'retro_decisions_only_streaming': rep['decisions_only_streaming'],
            'retro_decisions_only_batch': rep['decisions_only_batch'],
            'realtime_channel': rt_cmp,
            'n_emitted_notifications': len(deliveries),
            'n_delivered_before_recorded_frame': len(early),
            'delivery_lag_frames': {
                'mean': round(float(np.mean(lag)), 2) if lag else None,
                'max': int(max(lag)) if lag else None,
                'min': int(min(lag)) if lag else None,
            },
        })
    return {'truth_episodes': [list(t) for t in truth], 'rows': rows}


def kernel_contraction_drift() -> dict:
    """The degree-3 polynomial kernel moment contraction, isolated.

    An incremental contraction is where an algebraic rewrite is most likely to
    be only approximately equal, so this measures whether the error grows with
    frame count rather than only checking one length.
    """
    out = []
    for d, n_test in ((8, 100_000), (38, 20_000)):
        tr, te, _ = make_world(20261207 + d, d=d, n_train=3000, n_test=n_test,
                               onsets=[(n_test // 2, 64, 1, 3.0)])
        M = fit_models(tr)
        pred = M['g1'].predict(te)
        name = next(k for k in pred['per_scorer'] if 'Kernel' in k)
        b = np.asarray(pred['per_scorer'][name], dtype=float)
        eng = new_engine(M)
        chunks, s = [], 0
        rng = np.random.default_rng(52_777)
        while s < n_test:
            k = min(int(rng.integers(1, 98)), n_test - s)
            chunks.append(eng.process_chunk(te[s:s + k]).gate1_per_scorer[name])
            s += k
        a = np.concatenate(chunks)
        err = np.abs(a - b)
        q = max(1, n_test // 10)
        out.append({
            'd': d, 'n_frames': n_test, 'scorer': name,
            'max_abs_error': float(np.nanmax(err)),
            'mean_abs_error': float(np.nanmean(err)),
            'max_rel_error': float(np.nanmax(err / np.maximum(np.abs(b), 1e-12))),
            'max_abs_error_first_decile': float(np.nanmax(err[:q])),
            'max_abs_error_last_decile': float(np.nanmax(err[-q:])),
            'error_grows_with_frame_count': bool(
                np.nanmax(err[-q:]) > 10.0 * max(np.nanmax(err[:q]), 1e-18)),
        })
    return {'cases': out}


def counterfactual_futures() -> dict:
    """Section 4: one prefix, five futures, through the streaming engine."""
    T, d = 512, 12
    tr, _, _ = make_world(20261207, d=d, n_train=2500, n_test=16)
    M = fit_models(tr)
    rng = np.random.default_rng(20261207 + 99)
    pre = rng.standard_normal((T, d))
    pre[:, 0] += 0.4 * np.sin(np.arange(T) / 40.0)
    pre[300:360, 1] += 0.4
    mid = rng.standard_normal((488, d))
    mid[100:400, 3] += 4.0
    suffixes = {
        'benign': rng.standard_normal((488, d)),
        'violent': rng.standard_normal((488, d)) + 9.0,
        'constant_hold': np.tile(pre[-1], (488, 1)),
        'reversed_prefix': pre[::-1][:488].copy(),
        'mid_anomaly': mid,
    }
    ref, rows = None, []
    for name, sfx in suffixes.items():
        X = np.vstack([pre, sfx])
        eng, outs, deliveries = run_streaming(M, X, chunk_schedule('fixed64', len(X)))
        arrays = {f: cat(outs, f)[:T].copy() for f in RT_FIELDS_ALL}
        notes = {(d_['start_frame'], d_['action'], d_['notification_frame'])
                 for d_ in deliveries
                 if d_['notification_frame'] is not None and d_['notification_frame'] < T}
        if ref is None:
            ref = (arrays, notes, name)
            continue
        bad = {}
        for f in RT_FIELDS_ALL:
            a, b = arrays[f], ref[0][f]
            if a.dtype == bool or np.issubdtype(a.dtype, np.integer):
                n = int(np.sum(a != b))
            else:
                n = int(np.sum(~np.isclose(a, b, rtol=0.0, atol=0.0, equal_nan=True)))
            if n:
                bad[f] = n
        rows.append({'suffix': name, 'reference_suffix': ref[2],
                     'array_fields_differing': bad,
                     'notifications_differing': sorted(map(str, notes ^ ref[1])),
                     'identical_in_shared_prefix': (not bad) and notes == ref[1]})
    return {'prefix_frames': T, 'rows': rows}


def prefix_truncation() -> dict:
    """Horizon-0 prefix consistency of the real-time channel, streaming engine."""
    tr, te, truth = make_world(20261207 + 5)
    M = fit_models(tr)
    eng, outs, _ = run_streaming(M, te, chunk_schedule('fixed64', len(te)))
    full = {f: cat(outs, f) for f in RT_FIELDS_ALL}
    rows = []
    for T in (160, 320, 448, 640, 800):
        eng2, outs2, _ = run_streaming(M, te[:T], chunk_schedule('fixed64', T))
        bad = {}
        for f in RT_FIELDS_ALL:
            a, b = cat(outs2, f)[:T], full[f][:T]
            if a.dtype == bool or np.issubdtype(a.dtype, np.integer):
                n = int(np.sum(a != b))
            else:
                n = int(np.sum(~np.isclose(a, b, rtol=0.0, atol=0.0, equal_nan=True)))
            if n:
                bad[f] = n
        rows.append({'T': T, 'horizon': 0, 'fields_differing': bad, 'identical': not bad})
    return {'rows': rows}


def main() -> dict:
    t0 = time.time()
    res = {
        'pinned': assert_pinned(),
        'pre_registration': 'doc/explorations/v52_final_qa.md sections 2-4',
        'oracle': 'V5.1 batch: RegimeAwareDetector.predict + score_series + '
                  'diagnose_episodes + simulate_episode_management(online_causal)',
        'extra_silent_audit_budget': EXTRA_BUDGET,
        'scout_block_frames': L_BLK,
        'equivalence': equivalence_matrix(),
        'kernel_contraction': kernel_contraction_drift(),
        'counterfactual_futures': counterfactual_futures(),
        'prefix_truncation': prefix_truncation(),
    }
    rows = res['equivalence']['rows']
    res['summary'] = {
        'n_schedules': len(rows),
        'n_schedules_with_observation_field_diffs': sum(
            1 for r in rows if r['observation_field_diffs']),
        'max_float_error_over_all_schedules': max(r['max_float_error'] for r in rows),
        'n_schedules_realtime_identical_to_one_frame': sum(
            1 for r in rows if r['realtime_channel'].get('identical_to_one_frame')
            or r['realtime_channel'].get('reference')),
        'n_schedules_retrospective_channel_equal_to_batch': sum(
            1 for r in rows if r['batch_equivalent_retrospective_channel']),
        'schedules_where_retrospective_channel_diverges': [
            r['schedule'] for r in rows if not r['batch_equivalent_retrospective_channel']],
        'n_notifications_delivered_before_their_recorded_frame': sum(
            r['n_delivered_before_recorded_frame'] for r in rows),
        'counterfactual_all_identical': all(
            r['identical_in_shared_prefix'] for r in res['counterfactual_futures']['rows']),
        'prefix_truncation_all_identical': all(
            r['identical'] for r in res['prefix_truncation']['rows']),
    }
    res['elapsed_s'] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(res, indent=2, default=str) + '\n')
    return res


if __name__ == '__main__':
    r = main()
    print(json.dumps(r['summary'], indent=2))
    print(json.dumps(r['kernel_contraction'], indent=2))
