"""Supplement to section 6: restarts at cut points that are NOT chunk-aligned.

v52_fault_tolerance.py rounded each cut point down to a chunk boundary, and two
of its three cuts collapsed onto the same frame (192). This script restarts at
frames chosen to fall inside a chunk, inside a scout block, and inside a
notification hold, each at a distinct frame, and additionally varies the chunk
length across the restart (the resumed process reads a different chunk size from
the one that wrote the checkpoint).

Writes v52_restart_unaligned.json; overwrites nothing else.

Harness note, recorded so it is not repeated: the first version of this script
passed explicit `frame_ids` before the restart and let the resumed process use
automatic ids. `_auto_seq_counter` only advances when `frame_ids is None`, so the
resumed process restarted its ids at 0, below the restored `_last_frame_id`, and
the engine correctly rejected every frame as duplicate or out-of-order. The
resulting mass "divergence" was the harness lying about frame identity, not an
engine defect. Both sides now supply the same explicit, continuous ids.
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
    L_BLK, RT_FIELDS_ALL, assert_pinned, cat, chunk_schedule, fit_models,
    make_world, new_engine, run_streaming,
)
from lambda3_detector.gate2.streaming_engine import NSADStreamingEngine  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent / 'v52_restart_unaligned.json'
SELF = pathlib.Path(__file__).resolve()
CHUNK_AFTER = 13


def _child_main(ckpt: str, npy: str, start: str, out: str) -> None:
    """Resume from a checkpoint and continue with EXPLICIT, continuous frame ids."""
    frames = np.load(npy)
    off = int(start)
    eng = NSADStreamingEngine.load_checkpoint(ckpt)
    outs, deliveries = [], []
    for s in range(0, len(frames), CHUNK_AFTER):
        blk = frames[s:s + CHUNK_AFTER]
        ids = np.arange(off + s, off + s + len(blk))
        o = eng.process_chunk(blk, frame_ids=ids, timestamps=ids.astype(float))
        outs.append(o)
        for dec in o.emitted_notifications:
            deliveries.append({'start_frame': int(dec.start_frame),
                               'action': str(dec.action),
                               'notification_frame': (None if dec.notification_frame is None
                                                      else int(dec.notification_frame))})
    pathlib.Path(out).write_bytes(pickle.dumps(
        {'arrays': {f: cat(outs, f) for f in RT_FIELDS_ALL},
         'deliveries': deliveries,
         'n_rows': int(sum(len(o.observable_mask) for o in outs)),
         'statuses': sorted({s for o in outs for s in o.operational_status})}))


def _notes(deliveries):
    return sorted(f"{d['start_frame']}|{d['action']}|{d['notification_frame']}"
                  for d in deliveries)


def main() -> dict:
    tr, te, truth = make_world(20261207 + 23, n_test=1024)
    M = fit_models(tr)
    n = len(te)
    a0, b0 = truth[0]

    # continuous reference: one engine, the same explicit ids, chunk 32 then 13
    # (so the reference sees exactly the chunk lengths a restarted run sees)
    def _continuous(cut: int):
        eng = new_engine(M)
        outs, dl, s = [], [], 0
        while s < cut:
            m = min(32, cut - s)
            ids = np.arange(s, s + m)
            o = eng.process_chunk(te[s:s + m], frame_ids=ids,
                                  timestamps=ids.astype(float))
            s += m
            outs.append(o)
            for d in o.emitted_notifications:
                dl.append({'start_frame': int(d.start_frame), 'action': str(d.action),
                           'notification_frame': (None if d.notification_frame is None
                                                  else int(d.notification_frame))})
        while s < n:
            m = min(CHUNK_AFTER, n - s)
            ids = np.arange(s, s + m)
            o = eng.process_chunk(te[s:s + m], frame_ids=ids,
                                  timestamps=ids.astype(float))
            s += m
            outs.append(o)
            for d in o.emitted_notifications:
                dl.append({'start_frame': int(d.start_frame), 'action': str(d.action),
                           'notification_frame': (None if d.notification_frame is None
                                                  else int(d.notification_frame))})
        return outs, dl


    cuts = {
        'inside_a_chunk': int(a0 + (b0 - a0) // 2) + 5,
        'inside_a_scout_block': int((a0 // L_BLK) * L_BLK + L_BLK // 2),
        'one_frame_after_onset': int(a0 + 1),
        'one_frame_before_onset': int(a0 - 1),
    }
    rows = []
    for name, cut in cuts.items():
        cut = max(8, min(int(cut), n - 8))
        ref_outs, ref_dl = _continuous(cut)
        ref_fp = {f: hashlib.sha256(
            np.ascontiguousarray(cat(ref_outs, f)).tobytes()).hexdigest()[:32]
            for f in RT_FIELDS_ALL}
        ref_notes = _notes(ref_dl)
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            # write side: chunk 32, but the final partial chunk ends exactly at `cut`
            eng = new_engine(M)
            pre_outs, pre_dl, s, seen = [], [], 0, 0
            while s < cut:
                m = min(32, cut - s)
                o = eng.process_chunk(te[s:s + m], frame_ids=np.arange(s, s + m),
                                     timestamps=np.arange(s, s + m, dtype=float))
                s += m
                seen += m
                pre_outs.append(o)
                for dec in o.emitted_notifications:
                    pre_dl.append({'start_frame': int(dec.start_frame),
                                   'action': str(dec.action),
                                   'notification_frame': (None if dec.notification_frame is None
                                                          else int(dec.notification_frame))})
            ck = tmp / 'c.pkl'
            digest = eng.save_checkpoint(ck)
            del eng

            # read side: a DIFFERENT chunk length (13), in a fresh OS process
            npy = tmp / 'f.npy'
            np.save(npy, te[cut:])
            outp = tmp / 'o.pkl'
            cp = subprocess.run([sys.executable, str(SELF), '--child',
                                 str(ck), str(npy), str(cut), str(outp)],
                                capture_output=True, text=True, timeout=3600)
            if cp.returncode != 0:
                rows.append({'cut_point': name, 'cut_frame': cut,
                             'error': cp.stderr[-600:]})
                continue
            child = pickle.loads(outp.read_bytes())

            bad = {}
            for f in RT_FIELDS_ALL:
                merged = np.concatenate([cat(pre_outs, f), child['arrays'][f]])
                dg = hashlib.sha256(np.ascontiguousarray(merged).tobytes()).hexdigest()[:32]
                if dg != ref_fp[f]:
                    b = cat(ref_outs, f)
                    m = min(len(merged), len(b))
                    bad[f] = {
                        'n_frames_not_bit_identical': int(np.sum(
                            ~np.isclose(merged[:m].astype(float), b[:m].astype(float),
                                        rtol=0.0, atol=0.0, equal_nan=True))),
                        'n_frames_outside_1e-9': int(np.sum(
                            ~np.isclose(merged[:m].astype(float), b[:m].astype(float),
                                        rtol=1e-9, atol=1e-9, equal_nan=True))),
                        'max_abs_difference': float(np.nanmax(np.abs(
                            merged[:m].astype(float) - b[:m].astype(float)))),
                    }
            got = _notes(pre_dl + child['deliveries'])
            rows.append({
                'cut_point': name, 'cut_frame': cut,
                'chunk_before_restart': 32, 'chunk_after_restart': CHUNK_AFTER,
                'resumed_rows': int(child['n_rows']),
                'resumed_operational_statuses': child['statuses'],
                'checkpoint_sha256_prefix': digest[:16],
                'fields_not_bit_identical': bad,
                'all_fields_within_1e-9': all(
                    v['n_frames_outside_1e-9'] == 0 for v in bad.values()),
                'n_notifications_reference': len(ref_notes),
                'n_notifications_with_restart': len(got),
                'notifications_lost': sorted(set(ref_notes) - set(got)),
                'notifications_spurious': sorted(set(got) - set(ref_notes)),
                'notifications_duplicated': sorted(
                    x for x in set(got) if got.count(x) > ref_notes.count(x)),
                'notification_sets_equal': got == ref_notes,
            })
    res = {'pinned': assert_pinned(),
           'pre_registration': 'doc/explorations/v52_final_qa.md section 6',
           'truth_episodes': [[int(a), int(b)] for a, b, _, _ in
                              [(t[0], t[1], 0, 0) for t in truth]],
           'reference': 'one continuous engine, chunk 32, same data and models',
           'distinct_cut_frames': sorted({r['cut_frame'] for r in rows}),
           'rows': rows}
    res['summary'] = {
        'n_cuts': len(rows),
        'n_distinct_cut_frames': len(res['distinct_cut_frames']),
        'all_within_1e-9': all(r.get('all_fields_within_1e-9', False) for r in rows),
        'all_bit_identical': all(not r.get('fields_not_bit_identical', {'x': 1}) for r in rows),
        'all_notification_sets_equal': all(r.get('notification_sets_equal', False)
                                           for r in rows),
    }
    OUT.write_text(json.dumps(res, indent=2) + '\n')
    return res


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--child':
        _child_main(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
        raise SystemExit(0)
    print(json.dumps(main()['summary'], indent=2))
