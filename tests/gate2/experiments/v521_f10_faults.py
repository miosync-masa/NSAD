"""Section 2.5 of the V5.2.1 pre-registration: F10 under input faults.

The faults are placed INSIDE the 56-frame maturation window that follows an
anomaly's last frame, which is the only region where the V5.2 ring-eviction
path could lose an observation or substitute an implicit zero.

Pass condition. A fault that removes or rejects rows legitimately changes the
answer, so equivalence to the clean-data oracle is NOT the criterion here.
The criterion is the F10 property itself: for one and the same faulted stream,
the retrospective output must not depend on how that stream was cut into
chunks. Each scenario is therefore replayed under several schedules and
compared against its own 1-frame run, which is the reference granularity.
Separately, `RETRO_MATURATION_LAG` must still be honoured on the valid clock
(no release before `end_frame + 56`), and the V5.2.1 eviction guard must not
fire -- an exception in place of a silent zero is still a release blocker.

Cross-process restarts are real `subprocess` relaunches through a checkpoint,
cut at t+1, t+28 and t+55 after an anomaly's end frame -- i.e. inside the
maturation window -- and must reproduce the uninterrupted run exactly.

Writes v521_f10_faults.json beside this file. Nothing is modified.

Child mode: `python v521_f10_faults.py --child <ckpt> <npy> <out>`.
"""

from __future__ import annotations

import json
import pathlib
import pickle
import subprocess
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

import numpy as np  # noqa: E402

from tests.gate2.experiments._v52_fixture import (  # noqa: E402
    EXTRA_BUDGET, WAKEUP, fit_models, make_world, new_engine,
)
from tests.gate2.experiments._v521_fixture import (  # noqa: E402
    RETRO_LAG, _dec_key, _ep_key, assert_v521_pinned, run_tracked,
)

OUT = pathlib.Path(__file__).resolve().parent / 'v521_f10_faults.json'
SELF = pathlib.Path(__file__).resolve()

SCHEDULES = {'one': 1, 'fixed7': 7, 'fixed16': 16, 'fixed64': 64,
             'fixed128': 128, 'fixed333': 333}


def _lengths(n: int, k: int):
    out = []
    s = 0
    while s < n:
        out.append(min(k, n - s))
        s += k
    return out


def _item_view(tr: dict) -> dict:
    """The schedule-independent part of a tracked run: which items came out, and
    at which valid frame they were released. Chunk indices are deliberately
    excluded -- they are granularity, not behaviour."""
    return {
        'episodes': sorted(tr['episodes']),
        'decisions': sorted(tr['decisions']),
        'notifications': sorted(
            f"{d['start_frame']}|{d['action']}|{d['notification_frame']}"
            for d in tr['realtime_notifications']),
        'n_valid_frames': tr['n_valid_frames'],
    }


def _early(tr: dict) -> list:
    bad = []
    for kind in ('episodes', 'decisions'):
        for key, info in tr[kind].items():
            if info['released_by'] == 'flush':
                continue
            if int(info['valid_at_release']) - 1 < int(info['end_frame']) + RETRO_LAG:
                bad.append({'kind': kind, 'key': key,
                            'last_valid_index': int(info['valid_at_release']) - 1,
                            'required_at_least': int(info['end_frame']) + RETRO_LAG})
    return bad


# --------------------------------------------------------------- fault builders

def _window(truth, offset: int) -> int:
    """A frame `offset` rows after the first anomaly's last frame, i.e. inside
    that anomaly's maturation window when 0 <= offset < RETRO_LAG."""
    return int(truth[0][1]) + offset


def build_faults(te: np.ndarray, truth):
    """Each entry: (name, frames, frame_ids, comm_loss_at, note)."""
    n = len(te)
    ids = np.arange(n, dtype=np.int64)
    out = []

    out.append(('clean', te, ids, None, 'no fault; the reference for the others'))

    for off in (1, 28, 55):
        t = _window(truth, off)
        # a dropped chunk: 8 rows vanish from the stream, ids keep their gap
        keep = np.ones(n, dtype=bool)
        keep[t:t + 8] = False
        out.append((f'missing_rows_at_lag{off}', te[keep], ids[keep], None,
                    f'8 rows dropped at frame {t}, {off} rows into the window'))

        # NaN and inf rows: ingested, must be rejected as unobservable
        f = te.copy()
        f[t] = np.nan
        f[t + 1] = np.inf
        out.append((f'nan_inf_at_lag{off}', f, ids, None,
                    f'NaN at {t} and +inf at {t + 1}, inside the window'))

        # communication loss declared inside the window
        out.append((f'comm_loss_at_lag{off}', te, ids, t,
                    f'notify_comm_loss() at frame {t}, inside the window'))

        # duplicate ids: the second copy must be rejected, not matured twice
        f = np.concatenate([te[:t + 4], te[t:t + 4], te[t + 4:]])
        fid = np.concatenate([ids[:t + 4], ids[t:t + 4], ids[t + 4:]])
        out.append((f'duplicate_ids_at_lag{off}', f, fid, None,
                    f'rows {t}..{t + 3} repeated at {t + 4}, inside the window'))

        # out-of-order ids: a backwards jump inside the window
        f = te.copy()
        fid = ids.copy()
        fid[t:t + 6] = fid[t:t + 6][::-1]
        f[t:t + 6] = f[t:t + 6][::-1]
        out.append((f'out_of_order_at_lag{off}', f, fid, None,
                    f'rows {t}..{t + 5} reversed, inside the window'))
    return out


def run_fault(M, frames, ids, comm_at, sched_name: str, k: int) -> dict:
    """One (fault, schedule) cell. A declared communication loss has to be
    injected between chunks, so the stream is fed in two halves around it."""
    eng = new_engine(M, extra=EXTRA_BUDGET, wakeup=WAKEUP)
    if comm_at is None:
        return run_tracked(M, frames, _lengths(len(frames), k),
                           engine=eng, frame_ids=list(ids))
    # feed up to comm_at, declare the loss, then continue with a gap in the ids.
    # run_tracked() flushes, and a flushed engine is terminal, so this path
    # drains the chunk results itself instead of calling it twice.
    head = int(comm_at)
    lens_a = _lengths(head, k)
    lens_b = _lengths(len(frames) - head, k)
    shifted = np.asarray(ids, dtype=np.int64).copy()
    shifted[head:] += 500          # the gap the loss leaves behind
    ts = np.asarray(ids, dtype=float).copy()
    ts[head:] += 500.0
    outs, s = [], 0
    ep, dec, rtn = {}, {}, []

    def _drain(o, ci, rows):
        v = int(eng.cusum.cumulative_valid_frames)
        for r in o.retrospective_v51_episodes:
            ep.setdefault(_ep_key(r),
                          {'chunk_index': ci, 'valid_at_release': v,
                           'start_frame': int(r.start_frame),
                           'end_frame': int(r.end_frame),
                           'released_by': 'process_chunk'})
        for d in o.retrospective_v51_decisions:
            dec.setdefault(_dec_key(d),
                           {'chunk_index': ci, 'valid_at_release': v,
                            'start_frame': int(d.start_frame),
                            'end_frame': int(d.end_frame),
                            'released_by': 'process_chunk'})
        for d in o.emitted_notifications:
            rtn.append({'start_frame': int(d.start_frame), 'action': str(d.action),
                        'notification_frame': (None if d.notification_frame is None
                                               else int(d.notification_frame))})

    ci = 0
    for kk in lens_a:
        _drain(eng.process_chunk(frames[s:s + kk],
                                 frame_ids=list(shifted[s:s + kk]),
                                 timestamps=list(ts[s:s + kk])), ci, s + kk)
        s += kk
        ci += 1
    eng.notify_comm_loss(float(ts[head]), reason='heartbeat_timeout')
    for kk in lens_b:
        _drain(eng.process_chunk(frames[s:s + kk],
                                 frame_ids=list(shifted[s:s + kk]),
                                 timestamps=list(ts[s:s + kk])), ci, s + kk)
        s += kk
        ci += 1
    fl = eng.flush()
    v = int(eng.cusum.cumulative_valid_frames)
    for r in fl.get('retrospective_v51_episodes', []) or []:
        ep.setdefault(_ep_key(r),
                      {'chunk_index': ci, 'valid_at_release': v,
                       'start_frame': int(r.start_frame), 'end_frame': int(r.end_frame),
                       'released_by': 'flush'})
    for d in fl.get('retrospective_v51_decisions', []) or []:
        dec.setdefault(_dec_key(d),
                       {'chunk_index': ci, 'valid_at_release': v,
                        'start_frame': int(d.start_frame), 'end_frame': int(d.end_frame),
                        'released_by': 'flush'})
    return {'engine': eng, 'outs': outs, 'flush': fl, 'episodes': ep,
            'decisions': dec, 'realtime_notifications': rtn,
            'n_valid_frames': v, 'n_rows': s}


# -------------------------------------------------- cross-process restart cases

def _run_child(ckpt: pathlib.Path, frames: np.ndarray, ids, tmp: pathlib.Path) -> dict:
    npy = tmp / 'frames.npz'
    np.savez(npy, frames=frames, ids=np.asarray(ids, dtype=np.int64))
    out = tmp / 'child.pkl'
    cp = subprocess.run([sys.executable, str(SELF), '--child', str(ckpt),
                         str(npy), str(out)],
                        capture_output=True, text=True, timeout=1800)
    if cp.returncode != 0:
        raise RuntimeError(f'child rc={cp.returncode}: {cp.stderr[-2000:]}')
    with open(out, 'rb') as fh:
        return pickle.load(fh)


def _child_main(ckpt: str, npz: str, out: str) -> None:
    from lambda3_detector.gate2.streaming_engine import NSADStreamingEngine
    z = np.load(npz)
    frames, ids = z['frames'], z['ids']
    eng = NSADStreamingEngine.load_checkpoint(ckpt)
    ep, dec, rtn = {}, {}, []
    s, ci = 0, 0
    while s < len(frames):
        kk = min(32, len(frames) - s)
        o = eng.process_chunk(frames[s:s + kk], frame_ids=list(ids[s:s + kk]))
        s += kk
        v = int(eng.cusum.cumulative_valid_frames)
        for r in o.retrospective_v51_episodes:
            ep.setdefault(_ep_key(r),
                          {'valid_at_release': v, 'end_frame': int(r.end_frame),
                           'released_by': 'process_chunk'})
        for d in o.retrospective_v51_decisions:
            dec.setdefault(_dec_key(d),
                           {'valid_at_release': v, 'end_frame': int(d.end_frame),
                            'released_by': 'process_chunk'})
        for d in o.emitted_notifications:
            rtn.append({'start_frame': int(d.start_frame), 'action': str(d.action),
                        'notification_frame': (None if d.notification_frame is None
                                               else int(d.notification_frame))})
        ci += 1
    fl = eng.flush()
    v = int(eng.cusum.cumulative_valid_frames)
    for r in fl.get('retrospective_v51_episodes', []) or []:
        ep.setdefault(_ep_key(r),
                      {'valid_at_release': v, 'end_frame': int(r.end_frame),
                       'released_by': 'flush'})
    for d in fl.get('retrospective_v51_decisions', []) or []:
        dec.setdefault(_dec_key(d),
                       {'valid_at_release': v, 'end_frame': int(d.end_frame),
                        'released_by': 'flush'})
    with open(out, 'wb') as fh:
        pickle.dump({'episodes': ep, 'decisions': dec,
                     'realtime_notifications': rtn, 'n_valid_frames': v}, fh)


def restart_cases(M, te, truth) -> list:
    """Cut the stream inside the maturation window and resume in a NEW OS
    process from a checkpoint. Both halves use explicit continuous frame ids:
    PR #33 recorded that mixing explicit ids before a cut with auto ids after
    it makes the resumed engine correctly reject every frame, which was a
    harness defect and not an engine defect."""
    ids = list(range(len(te)))
    rows = []
    for off in (1, 28, 55):
        cut = _window(truth, off)
        whole = run_tracked(M, te, _lengths(len(te), 32), frame_ids=ids)
        eng = new_engine(M, extra=EXTRA_BUDGET, wakeup=WAKEUP)
        s = 0
        while s < cut:
            kk = min(32, cut - s)
            eng.process_chunk(te[s:s + kk], frame_ids=ids[s:s + kk])
            s += kk
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            ck = tmp / 'ck.pkl'
            eng.save_checkpoint(str(ck))
            child = _run_child(ck, te[cut:], ids[cut:], tmp)
        # the resumed process can only emit what was still pending, so compare
        # the union of (parent before cut) and (child after cut) against `whole`
        eng2 = new_engine(M, extra=EXTRA_BUDGET, wakeup=WAKEUP)
        s, parent_ep, parent_dec, parent_rtn = 0, set(), set(), []
        while s < cut:
            kk = min(32, cut - s)
            o = eng2.process_chunk(te[s:s + kk], frame_ids=ids[s:s + kk])
            for r in o.retrospective_v51_episodes:
                parent_ep.add(_ep_key(r))
            for d in o.retrospective_v51_decisions:
                parent_dec.add(_dec_key(d))
            for d in o.emitted_notifications:
                parent_rtn.append(f'{int(d.start_frame)}|{d.action}|'
                                  f'{d.notification_frame}')
            s += kk
        got_ep = parent_ep | set(child['episodes'])
        got_dec = parent_dec | set(child['decisions'])
        got_rtn = sorted(parent_rtn + [
            f"{d['start_frame']}|{d['action']}|{d['notification_frame']}"
            for d in child['realtime_notifications']])
        want_ep = set(whole['episodes'])
        want_dec = set(whole['decisions'])
        want_rtn = sorted(f"{d['start_frame']}|{d['action']}|{d['notification_frame']}"
                          for d in whole['realtime_notifications'])
        rows.append({
            'offset_into_window': off, 'cut_frame': cut,
            'episodes_identical': got_ep == want_ep,
            'decisions_identical': got_dec == want_dec,
            'notifications_identical': got_rtn == want_rtn,
            'episodes_missing': sorted(want_ep - got_ep),
            'episodes_extra': sorted(got_ep - want_ep),
            'decisions_missing': sorted(want_dec - got_dec),
            'decisions_extra': sorted(got_dec - want_dec),
            'valid_frames_whole': whole['n_valid_frames'],
            'valid_frames_resumed': child['n_valid_frames'],
        })
    return rows


def main() -> None:
    pinned = assert_v521_pinned()
    tr, te, truth = make_world(521, d=12, n_train=2500, n_test=900)
    M = fit_models(tr)

    rows = []
    for name, frames, ids, comm_at, note in build_faults(te, truth):
        cells, err = {}, None
        for sn, k in SCHEDULES.items():
            try:
                t = run_fault(M, frames, ids, comm_at, sn, k)
                cells[sn] = {'view': _item_view(t), 'early': _early(t)}
            except Exception as exc:                    # noqa: BLE001
                err = f'{type(exc).__name__}: {exc}'
                break
        if err is not None:
            rows.append({'fault': name, 'note': note, 'RAISED': err})
            continue
        ref = cells['one']['view']
        rows.append({
            'fault': name, 'note': note, 'RAISED': None,
            'n_rows': int(len(frames)),
            'valid_frames': ref['n_valid_frames'],
            'n_episodes': len(ref['episodes']),
            'n_decisions': len(ref['decisions']),
            'n_notifications': len(ref['notifications']),
            'chunk_invariant': all(c['view'] == ref for c in cells.values()),
            'schedules_differing': [sn for sn, c in cells.items()
                                    if c['view'] != ref],
            'early_releases': {sn: c['early'] for sn, c in cells.items()
                               if c['early']},
        })

    restarts = restart_cases(M, te, truth)

    res = {
        'pinned': pinned,
        'pre_registration': 'doc/explorations/v521_release_qa.md section 2.5',
        'retro_maturation_lag': RETRO_LAG,
        'schedules': SCHEDULES,
        'faults': rows,
        'cross_process_restarts': restarts,
        'summary': {
            'n_faults': len(rows),
            'n_raised': sum(1 for r in rows if r.get('RAISED')),
            'faults_that_raised': [r['fault'] for r in rows if r.get('RAISED')],
            'n_chunk_invariant': sum(1 for r in rows if r.get('chunk_invariant')),
            'faults_not_chunk_invariant': [r['fault'] for r in rows
                                           if not r.get('RAISED')
                                           and not r.get('chunk_invariant')],
            'n_with_early_release': sum(1 for r in rows if r.get('early_releases')),
            'restarts_all_identical': all(
                r['episodes_identical'] and r['decisions_identical']
                and r['notifications_identical'] for r in restarts),
        },
    }
    OUT.write_text(json.dumps(res, indent=2))
    print(json.dumps(res['summary'], indent=2))


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--child':
        _child_main(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        main()
