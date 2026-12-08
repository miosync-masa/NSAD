"""Section 6 of the V5.2 pre-registration: operational robustness, counter-example search.

Covers OS-process restarts at hostile points (mid-anomaly, mid-scout-block,
mid-notification-hold) via real `subprocess` relaunches, checkpoint corruption
and truncation, model/config mismatch, input pathologies (NaN, missing chunks,
communication loss, duplicates, reordering), and the distinction between
SHA256 corruption detection and authenticity.

Writes v52_fault_tolerance.json beside this file. Nothing frozen is modified,
and no defect found here is patched.

Child-process mode: `python v52_fault_tolerance.py --child <ckpt> <npy> <out>`
resumes from a checkpoint, processes the frames in <npy>, and writes its
outputs to <out>.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import pickle
import subprocess
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

import numpy as np  # noqa: E402

from tests.gate2.experiments._v52_fixture import (  # noqa: E402
    EXTRA_BUDGET, L_BLK, RT_FIELDS_ALL, assert_pinned, cat, chunk_schedule,
    fit_models, make_world, new_engine, run_streaming,
)
from lambda3_detector.gate2.streaming_engine import NSADStreamingEngine  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent / 'v52_fault_tolerance.json'
SELF = pathlib.Path(__file__).resolve()
CHUNK = 32


def _fingerprint(outs, deliveries) -> dict:
    fp = {}
    for f in RT_FIELDS_ALL:
        a = cat(outs, f)
        fp[f] = hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:32]
    fp['_notifications'] = sorted(
        f"{d['start_frame']}|{d['action']}|{d['notification_frame']}" for d in deliveries)
    return fp


def _run_child(ckpt: pathlib.Path, frames: np.ndarray, tmp: pathlib.Path) -> dict:
    npy = tmp / 'frames.npy'
    np.save(npy, frames)
    out = tmp / 'child_out.pkl'
    cp = subprocess.run(
        [sys.executable, str(SELF), '--child', str(ckpt), str(npy), str(out)],
        capture_output=True, text=True, timeout=1800)
    if cp.returncode != 0:
        raise RuntimeError(f'child failed rc={cp.returncode}: {cp.stderr[-2000:]}')
    return pickle.loads(out.read_bytes())


def _child_main(ckpt: str, npy: str, out: str) -> None:
    frames = np.load(npy)
    eng = NSADStreamingEngine.load_checkpoint(ckpt)
    outs, deliveries, seen = [], [], 0
    for s in range(0, len(frames), CHUNK):
        o = eng.process_chunk(frames[s:s + CHUNK])
        seen += len(frames[s:s + CHUNK])
        outs.append(o)
        for dec in o.emitted_notifications:
            deliveries.append({'start_frame': int(dec.start_frame),
                               'action': str(dec.action),
                               'notification_frame': (None if dec.notification_frame is None
                                                      else int(dec.notification_frame)),
                               'delivery_last_index': int(seen - 1)})
    pathlib.Path(out).write_bytes(pickle.dumps(
        {'arrays': {f: cat(outs, f) for f in RT_FIELDS_ALL},
         'deliveries': deliveries,
         'state_bytes': int(eng.state_memory_bytes())}))


def restart_equivalence(M, te, truth) -> dict:
    """Restart the OS process at three hostile cut points."""
    n = len(te)
    eng, outs_full, dl_full = run_streaming(M, te, chunk_schedule(f'fixed{CHUNK}', n))
    full_fp = _fingerprint(outs_full, dl_full)

    a0, b0 = truth[0]
    cuts = {
        'mid_anomaly': a0 + max(2, (b0 - a0) // 2),
        'mid_scout_block': (a0 // L_BLK) * L_BLK + L_BLK // 2 + L_BLK * 3,
        'mid_notification_hold': a0 + 1,
    }
    rows = []
    for name, cut in cuts.items():
        cut = int(cut - (cut % CHUNK)) if cut % CHUNK else int(cut)
        cut = max(CHUNK, min(cut, n - CHUNK))
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            eng2 = new_engine(M)
            pre_outs, pre_dl, seen = [], [], 0
            for s in range(0, cut, CHUNK):
                o = eng2.process_chunk(te[s:s + CHUNK])
                seen += len(te[s:s + CHUNK])
                pre_outs.append(o)
                for dec in o.emitted_notifications:
                    pre_dl.append({'start_frame': int(dec.start_frame),
                                   'action': str(dec.action),
                                   'notification_frame': (None if dec.notification_frame is None
                                                          else int(dec.notification_frame)),
                                   'delivery_last_index': int(seen - 1)})
            ck = tmp / 'ckpt.pkl'
            digest = eng2.save_checkpoint(ck)
            del eng2
            child = _run_child(ck, te[cut:], tmp)

            arrays = {f: np.concatenate([cat(pre_outs, f), child['arrays'][f]])
                      for f in RT_FIELDS_ALL}
            bad = {}
            for f in RT_FIELDS_ALL:
                dg = hashlib.sha256(np.ascontiguousarray(arrays[f]).tobytes()).hexdigest()[:32]
                if dg != full_fp[f]:
                    a, b = arrays[f], cat(outs_full, f)
                    bad[f] = int(np.sum(~np.isclose(a.astype(float), b.astype(float),
                                                    rtol=0.0, atol=0.0, equal_nan=True)))
            notes = sorted(f"{d['start_frame']}|{d['action']}|{d['notification_frame']}"
                           for d in pre_dl + [dict(d, delivery_last_index=0)
                                              for d in child['deliveries']])
            ref = full_fp['_notifications']
            rows.append({
                'cut_point': name, 'cut_frame': cut, 'checkpoint_sha256_prefix': digest[:16],
                'fields_differing': bad,
                'arrays_bit_identical': not bad,
                'n_notifications_uninterrupted': len(ref),
                'n_notifications_with_restart': len(notes),
                'notifications_duplicated': sorted(
                    x for x in set(notes) if notes.count(x) > ref.count(x)),
                'notifications_lost': sorted(set(ref) - set(notes)),
                'notifications_spurious': sorted(set(notes) - set(ref)),
                'notification_sets_equal': notes == ref,
            })
    return {'chunk_frames': CHUNK, 'rows': rows}


def checkpoint_integrity(M, te) -> dict:
    rows = []
    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        eng = new_engine(M)
        eng.process_chunk(te[:256])
        ck = tmp / 'c.pkl'
        eng.save_checkpoint(ck)
        good = ck.read_bytes()

        def attempt(name, data):
            p = tmp / f'{name}.pkl'
            p.write_bytes(data)
            try:
                NSADStreamingEngine.load_checkpoint(p)
                rows.append({'case': name, 'raised': False,
                             'outcome': 'LOADED SILENTLY — see classification'})
            except Exception as exc:
                rows.append({'case': name, 'raised': True,
                             'error': f'{type(exc).__name__}: {str(exc)[:160]}'})

        env = pickle.loads(good)
        flipped = bytearray(env['payload_bytes'])
        flipped[len(flipped) // 2] ^= 0xFF
        attempt('flipped_payload_byte',
                pickle.dumps({**env, 'payload_bytes': bytes(flipped)}))
        attempt('truncated_file', good[: len(good) // 2])
        attempt('empty_file', b'')
        attempt('wrong_format_version',
                pickle.dumps({**env, 'format_version': 'NSAD-V0.0-BOGUS'}))
        attempt('not_a_checkpoint_at_all', pickle.dumps({'hello': 'world'}))

        # authenticity: a deliberate change WITH a recomputed digest
        tampered_payload = pickle.loads(env['payload_bytes'])
        tampered_payload['state']['init_kwargs']['extra_silent_audit_budget'] = 0.95
        raw = pickle.dumps(tampered_payload, protocol=pickle.HIGHEST_PROTOCOL)
        forged = pickle.dumps({'format_version': env['format_version'],
                               'sha256': hashlib.sha256(raw).hexdigest(),
                               'payload_bytes': raw})
        p = tmp / 'forged.pkl'
        p.write_bytes(forged)
        try:
            e2 = NSADStreamingEngine.load_checkpoint(p)
            rows.append({
                'case': 'deliberately_altered_with_recomputed_digest',
                'raised': False,
                'loaded_extra_silent_audit_budget': float(
                    e2._init_kwargs['extra_silent_audit_budget']),
                'outcome': 'accepted — SHA256 detects corruption, not tampering',
            })
        except Exception as exc:
            rows.append({'case': 'deliberately_altered_with_recomputed_digest',
                         'raised': True, 'error': f'{type(exc).__name__}: {str(exc)[:160]}'})
    return {'rows': rows,
            'note': 'the digest is stored inside the same envelope as the payload and the '
                    'file is loaded with pickle, so it is an integrity check against '
                    'accidental corruption and not an authenticity guarantee; a '
                    'checkpoint from an untrusted path is arbitrary code execution.'}


def model_config_mismatch(M, te) -> dict:
    rows = []
    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        eng = new_engine(M)
        eng.process_chunk(te[:256])
        ck = tmp / 'c.pkl'
        eng.save_checkpoint(ck, include_fitted_models=False)

        # a different fitted Gate 1 (different training world)
        tr2, _, _ = make_world(777_001, d=te.shape[1], n_train=2500, n_test=16)
        M2 = fit_models(tr2)
        for name, models in (
            ('different_gate1_model', (M2['g1'], M['ts'], M['sp'])),
            ('different_cusum_model', (M['g1'], M2['ts'], M['sp'])),
            ('different_spatial_model', (M['g1'], M['ts'], M2['sp'])),
            ('no_models_supplied', None),
        ):
            try:
                e2 = NSADStreamingEngine.load_checkpoint(ck, fitted_models=models)
                o = e2.process_chunk(te[256:320])
                rows.append({'case': name, 'raised': False,
                             'processed_chunk': True,
                             'n_alarm_frames': int(np.asarray(o.gate1_binary).sum()),
                             'outcome': 'loaded and continued — silent acceptance'})
            except Exception as exc:
                rows.append({'case': name, 'raised': True,
                             'error': f'{type(exc).__name__}: {str(exc)[:160]}'})

        # a different feature count
        tr3, _, _ = make_world(777_002, d=te.shape[1] + 4, n_train=2500, n_test=16)
        M3 = fit_models(tr3)
        try:
            e3 = NSADStreamingEngine.load_checkpoint(
                ck, fitted_models=(M3['g1'], M3['ts'], M3['sp']))
            e3.process_chunk(te[256:320])
            rows.append({'case': 'different_feature_count', 'raised': False,
                         'outcome': 'loaded and continued — silent acceptance'})
        except Exception as exc:
            rows.append({'case': 'different_feature_count', 'raised': True,
                         'error': f'{type(exc).__name__}: {str(exc)[:160]}'})

        # a different extra budget in init_kwargs vs the live engine
        try:
            e4 = NSADStreamingEngine.load_checkpoint(
                ck, fitted_models=(M['g1'], M['ts'], M['sp']))
            rows.append({'case': 'config_roundtrip',
                         'raised': False,
                         'restored_extra_budget': float(
                             e4._init_kwargs['extra_silent_audit_budget']),
                         'expected': EXTRA_BUDGET,
                         'outcome': 'config carried in the checkpoint, not re-supplied'})
        except Exception as exc:
            rows.append({'case': 'config_roundtrip', 'raised': True,
                         'error': f'{type(exc).__name__}: {str(exc)[:160]}'})
    return {'rows': rows}


def input_pathologies(M, te) -> dict:
    """NaN, missing chunks, comm loss, duplicates, reordering, and recovery."""
    d = te.shape[1]
    n = 640
    X = te[:n].copy()
    rows = []

    # (a) unobservable rows must never be reported normal, and must not advance state
    Xb = X.copy()
    bad_rows = np.array([100, 101, 102, 303, 500])
    Xb[bad_rows[:3]] = np.nan
    Xb[bad_rows[3]] = np.inf
    Xb[bad_rows[4], 0] = np.nan
    eng = new_engine(M)
    outs, s = [], 0
    while s < n:
        outs.append(eng.process_chunk(Xb[s:s + CHUNK]))
        s += CHUNK
    obs = cat(outs, 'observable_mask')
    norm = cat(outs, 'normal_confirmed_mask')
    hold = cat(outs, 'hold_mask')
    rows.append({
        'case': 'nan_inf_rows',
        'n_unobservable': int((~obs).sum()),
        'unobservable_indices': sorted(map(int, np.flatnonzero(~obs))),
        'any_unobservable_marked_normal': bool(np.any(norm & ~obs)),
        'any_held_marked_normal': bool(np.any(norm & hold)),
    })

    # the same stream with the bad rows simply absent must give identical state
    keep = np.ones(n, dtype=bool)
    keep[bad_rows] = False
    eng_a = new_engine(M)
    s = 0
    outs_a = []
    while s < n:
        outs_a.append(eng_a.process_chunk(Xb[s:s + CHUNK]))
        s += CHUNK
    eng_b = new_engine(M)
    Xc = Xb[keep]
    s = 0
    outs_b = []
    while s < len(Xc):
        outs_b.append(eng_b.process_chunk(Xc[s:s + CHUNK]))
        s += CHUNK
    bad_fields = {}
    for f in ('stage1_ratio', 'realtime_ratio', 'realtime_flagged', 'frozen_cumulative_ledger'):
        a = cat(outs_a, f)[keep]
        b = cat(outs_b, f)
        m = min(len(a), len(b))
        nd = int(np.sum(~np.isclose(a[:m].astype(float), b[:m].astype(float),
                                    rtol=0.0, atol=1e-12, equal_nan=True)))
        if nd:
            bad_fields[f] = nd
    rows.append({'case': 'rejected_rows_do_not_poison_state',
                 'fields_differing_vs_stream_without_them': bad_fields,
                 'equivalent': not bad_fields})

    # (b) communication loss: a long timestamp gap, then recovery
    eng = new_engine(M, expected_sampling_interval=1.0)
    o1 = eng.process_chunk(X[:200], frame_ids=np.arange(200),
                           timestamps=np.arange(200, dtype=float))
    gap_ts = np.arange(400, 400 + 200, dtype=float)
    o2 = eng.process_chunk(X[200:400], frame_ids=np.arange(200, 400), timestamps=gap_ts)
    o3 = eng.process_chunk(X[400:600], frame_ids=np.arange(400, 600),
                           timestamps=np.arange(600, 800, dtype=float))
    rows.append({'case': 'communication_gap_then_recovery',
                 'comm_loss_events': len(o1.comm_loss_events) + len(o2.comm_loss_events)
                                     + len(o3.comm_loss_events),
                 'statuses_after_gap': sorted(set(o2.operational_status[:4])),
                 'observable_after_recovery': float(np.mean(o3.observable_mask)),
                 'any_unobservable_marked_normal': bool(np.any(
                     o2.normal_confirmed_mask & ~o2.observable_mask))})

    # (c) duplicate frame ids and out-of-order ids
    eng = new_engine(M)
    eng.process_chunk(X[:64], frame_ids=np.arange(64),
                      timestamps=np.arange(64, dtype=float))
    dup = eng.process_chunk(X[32:96], frame_ids=np.arange(32, 96),
                            timestamps=np.arange(32, 96, dtype=float))
    rev = eng.process_chunk(X[96:160], frame_ids=np.arange(159, 95, -1),
                            timestamps=np.arange(159, 95, -1).astype(float))
    rows.append({'case': 'duplicate_and_out_of_order_ids',
                 'duplicate_statuses': sorted(set(dup.operational_status)),
                 'n_duplicate_rejected': int((~dup.observable_mask).sum()),
                 'reversed_statuses': sorted(set(rev.operational_status)),
                 'n_reversed_rejected': int((~rev.observable_mask).sum()),
                 'any_unobservable_marked_normal': bool(
                     np.any(dup.normal_confirmed_mask & ~dup.observable_mask)
                     or np.any(rev.normal_confirmed_mask & ~rev.observable_mask))})

    # (d) a whole missing chunk, announced through the API
    eng = new_engine(M)
    eng.process_chunk(X[:128], frame_ids=np.arange(128),
                      timestamps=np.arange(128, dtype=float))
    ev = eng.notify_comm_loss(400.0, reason='heartbeat_timeout')
    after = eng.process_chunk(X[256:320], frame_ids=np.arange(256, 320),
                              timestamps=np.arange(500, 564, dtype=float))
    rows.append({'case': 'explicit_comm_loss_notification',
                 'event': {k: str(v) for k, v in ev.items()},
                 'resumed_observable_fraction': float(np.mean(after.observable_mask)),
                 'any_unobservable_marked_normal': bool(np.any(
                     after.normal_confirmed_mask & ~after.observable_mask))})
    return {'rows': rows}


def main() -> dict:
    tr, te, truth = make_world(20261207 + 11, n_test=1024)
    M = fit_models(tr)
    res = {'pinned': assert_pinned(),
           'pre_registration': 'doc/explorations/v52_final_qa.md section 6',
           'restart': restart_equivalence(M, te, truth),
           'checkpoint_integrity': checkpoint_integrity(M, te),
           'model_config_mismatch': model_config_mismatch(M, te),
           'input_pathologies': input_pathologies(M, te)}
    res['summary'] = {
        'restart_all_bit_identical': all(r['arrays_bit_identical']
                                         for r in res['restart']['rows']),
        'restart_all_notification_sets_equal': all(r['notification_sets_equal']
                                                   for r in res['restart']['rows']),
        'n_corruption_cases_raising': sum(1 for r in res['checkpoint_integrity']['rows']
                                          if r.get('raised')),
        'n_corruption_cases': len(res['checkpoint_integrity']['rows']),
        'tamper_with_recomputed_digest_accepted': any(
            r['case'] == 'deliberately_altered_with_recomputed_digest' and not r.get('raised')
            for r in res['checkpoint_integrity']['rows']),
        'any_unobservable_marked_normal': any(
            r.get('any_unobservable_marked_normal') for r in res['input_pathologies']['rows']),
        'mismatch_cases_silently_accepted': [
            r['case'] for r in res['model_config_mismatch']['rows'] if not r.get('raised')],
    }
    OUT.write_text(json.dumps(res, indent=2, default=str) + '\n')
    return res


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--child':
        _child_main(sys.argv[2], sys.argv[3], sys.argv[4])
        raise SystemExit(0)
    r = main()
    print(json.dumps(r['summary'], indent=2))
