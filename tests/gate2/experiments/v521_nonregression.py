"""Section 4 of the V5.2.1 pre-registration: non-regression of V5.2 behaviour.

Four questions, each with its own pass condition:

  4.1  Real-time identity. V5.2's own engine, loaded side by side out of git at
       44ad3bf, is fed the identical stream. Every real-time array must be
       BIT-IDENTICAL, not merely within a tolerance -- the fix is additive to
       the retrospective path and must not have moved the horizon-0 channel at
       all. The retrospective channel is expected to DIFFER wherever V5.2 was
       chunk-dependent; that difference is the fix, and is reported separately.

  4.2  Zero-horizon causality. The real-time outputs over a prefix must not
       change when the frames that follow that prefix change, which is the
       property an operator relies on: nothing that was already reported can be
       revised by data that had not arrived.

  4.3  Audit budget. The extra bucket's own spend -- `_cumulative_extra_audit_frames`
       over `cumulative_valid_frames`, never the combined audit mask -- must stay
       within the configured 0.02.

  4.4  State memory and speed on the changed path. The maturation queue is new
       state, so its growth is measured by the slope of a regression over the
       whole run rather than by first-minus-last on an oscillating quantity,
       which PR #33 recorded as a defective estimator. Throughput and
       single-frame latency are measured independently here and compared with
       PR #33's figures.

Writes v521_nonregression.json beside this file. Nothing is modified.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

import numpy as np  # noqa: E402

from tests.gate2.experiments._v52_fixture import (  # noqa: E402
    EXTRA_BUDGET, RT_FIELDS_ALL, WAKEUP, cat, fit_models, make_world, new_engine,
)
from tests.gate2.experiments._v521_fixture import (  # noqa: E402
    RETRO_LAG, assert_v521_pinned, compare_arrays, new_v52_engine,
    realtime_fingerprint, run_tracked, v52_baseline_provenance,
)

OUT = pathlib.Path(__file__).resolve().parent / 'v521_nonregression.json'

SCHEDULES = {'one': 1, 'fixed16': 16, 'fixed64': 64, 'fixed128': 128,
             'fixed333': 333}


def _lengths(n: int, k: int):
    out, s = [], 0
    while s < n:
        out.append(min(k, n - s))
        s += k
    return out


def _drive(eng, te, k, *, collect_state=False):
    outs, notif, mem = [], [], []
    s = 0
    while s < len(te):
        kk = min(k, len(te) - s)
        o = eng.process_chunk(te[s:s + kk])
        outs.append(o)
        for d in o.emitted_notifications:
            notif.append({'start_frame': int(d.start_frame), 'action': str(d.action),
                          'notification_frame': (None if d.notification_frame is None
                                                 else int(d.notification_frame))})
        s += kk
        if collect_state:
            mem.append((s, int(eng.state_memory_bytes()),
                        len(eng._retro_maturation_queue)))
    fl = eng.flush()
    # a held notification is released when its episode closes, or at flush() if
    # the stream ends first; discarding the flush deliveries made an identical
    # notification look like a causality violation, which was a harness defect.
    for d in fl.get('realtime_emitted_notifications', []) or []:
        notif.append({'start_frame': int(d.start_frame), 'action': str(d.action),
                      'notification_frame': (None if d.notification_frame is None
                                             else int(d.notification_frame))})
    return outs, notif, fl, mem


# ----------------------------------------------------------- 4.1 bit-identity

def realtime_identity(M, te) -> dict:
    rows = []
    for sn, k in SCHEDULES.items():
        a_outs, a_notif, _, _ = _drive(new_engine(M, extra=EXTRA_BUDGET,
                                                  wakeup=WAKEUP), te, k)
        b_outs, b_notif, _, _ = _drive(new_v52_engine(M, extra=EXTRA_BUDGET,
                                                      wakeup=WAKEUP), te, k)
        cmp = compare_arrays(a_outs, b_outs, fields=RT_FIELDS_ALL, exact=True)
        rows.append({
            'schedule': sn,
            'bit_identical': not cmp['fields_differing'],
            'fields_differing': cmp['fields_differing'],
            'max_abs_difference': cmp['max_abs_difference'],
            'notifications_identical': (
                sorted(f"{d['start_frame']}|{d['action']}|{d['notification_frame']}"
                       for d in a_notif)
                == sorted(f"{d['start_frame']}|{d['action']}|{d['notification_frame']}"
                          for d in b_notif)),
            'n_notifications': len(a_notif),
        })
    return {'rows': rows,
            'all_bit_identical': all(r['bit_identical'] for r in rows),
            'all_notifications_identical': all(r['notifications_identical']
                                               for r in rows)}


def retrospective_difference(M, te) -> dict:
    """The fix, stated as a measured difference rather than asserted."""
    rows = []
    for sn, k in SCHEDULES.items():
        a = run_tracked(M, te, _lengths(len(te), k))
        b_eng = new_v52_engine(M, extra=EXTRA_BUDGET, wakeup=WAKEUP)
        _, _, b_fl, _ = _drive(b_eng, te, k)
        # the V5.2 engine is driven the same way, for a count-level comparison
        rows.append({'schedule': sn,
                     'v521_episodes': len(a['episodes']),
                     'v521_decisions': len(a['decisions']),
                     'v52_flush_episodes': len(
                         b_fl.get('retrospective_v51_episodes', []) or []),
                     'v52_flush_decisions': len(
                         b_fl.get('retrospective_v51_decisions', []) or [])})
    return {'rows': rows}


# ------------------------------------------------------- 4.2 zero-horizon

def zero_horizon(M, te) -> dict:
    """Four different suffixes behind the same 512-frame prefix."""
    pre = te[:512]
    base_outs, base_notif, _, _ = _drive(new_engine(M), pre, 32)
    base_fp = realtime_fingerprint(base_outs, base_notif)
    rng = np.random.default_rng(521)
    suffixes = {
        'none': pre,
        'original': te[:700],
        'shuffled': np.concatenate([pre, rng.permutation(te[512:700])]),
        'huge_shift': np.concatenate([pre, te[512:700] + 25.0]),
        'constant': np.concatenate([pre, np.repeat(pre[-1:], 188, axis=0)]),
    }
    rows = []
    for name, stream in suffixes.items():
        outs, notif, _, _ = _drive(new_engine(M), stream, 32)
        # restrict to the prefix: the first 512 rows of every array
        cut = {}
        for f in RT_FIELDS_ALL:
            a = cat(base_outs, f)
            b = cat(outs, f)[:512]
            if a.dtype == bool or np.issubdtype(a.dtype, np.integer):
                nd = int(np.sum(a != b))
            else:
                nd = int(np.sum(~np.isclose(a.astype(float), b.astype(float),
                                            rtol=0.0, atol=0.0, equal_nan=True)))
            if nd:
                cut[f] = nd
        # compare on the frame the decision is ATTRIBUTED to, which is what
        # horizon 0 constrains; the delivery moment may legitimately be later
        prefix_notif = [d for d in notif
                        if d['notification_frame'] is not None
                        and d['notification_frame'] < 512]
        rows.append({
            'suffix': name,
            'prefix_bit_identical': not cut,
            'fields_differing_on_prefix': cut,
            'prefix_notifications_identical': (
                sorted(f"{d['start_frame']}|{d['action']}|{d['notification_frame']}"
                       for d in prefix_notif)
                == base_fp['_notifications']),
        })
    return {'rows': rows,
            'all_prefixes_bit_identical': all(r['prefix_bit_identical']
                                              for r in rows),
            'all_prefix_notifications_identical': all(
                r['prefix_notifications_identical'] for r in rows)}


# ----------------------------------------------------------- 4.3 audit budget

def audit_budget(M, te) -> dict:
    rows = []
    for sn, k in SCHEDULES.items():
        eng = new_engine(M, extra=EXTRA_BUDGET, wakeup=WAKEUP)
        _drive(eng, te, k)
        cu = eng.cusum
        spent = int(getattr(cu, '_cumulative_extra_audit_frames', 0))
        valid = int(cu.cumulative_valid_frames)
        frac = spent / max(1, valid)
        rows.append({'schedule': sn, 'extra_audit_frames': spent,
                     'valid_frames': valid, 'extra_audit_fraction': frac,
                     'reported_fraction': float(cu.cumulative_extra_audit_fraction),
                     'configured_budget': float(
                         eng._init_kwargs['extra_silent_audit_budget']),
                     'within_budget': frac <= EXTRA_BUDGET + 1e-12,
                     'overrun_frames': max(0.0, spent - EXTRA_BUDGET * valid)})
    return {'rows': rows,
            'all_within_budget': all(r['within_budget'] for r in rows),
            'max_overrun_frames': max(r['overrun_frames'] for r in rows)}


# ----------------------------------------- 4.4 state memory on the changed path

def state_and_speed(M, d: int, n: int, seed: int) -> dict:
    tr, te, truth = make_world(seed, d=d, n_train=2500, n_test=n)
    MM = fit_models(tr)
    eng = new_engine(MM, extra=EXTRA_BUDGET, wakeup=WAKEUP)
    t0 = time.perf_counter()
    outs, notif, fl, mem = _drive(eng, te, 64, collect_state=True)
    wall = time.perf_counter() - t0

    rows = np.array([m[0] for m in mem], dtype=float)
    byts = np.array([m[1] for m in mem], dtype=float)
    qlen = np.array([m[2] for m in mem], dtype=float)
    A = np.vstack([rows, np.ones_like(rows)]).T
    coef, *_ = np.linalg.lstsq(A, byts, rcond=None)
    resid = byts - A @ coef
    dof = max(1, len(rows) - 2)
    sxx = float(np.sum((rows - rows.mean()) ** 2))
    se = float(np.sqrt(np.sum(resid ** 2) / dof / max(sxx, 1e-12)))

    # single-frame latency on the changed path, measured per frame
    eng2 = new_engine(MM, extra=EXTRA_BUDGET, wakeup=WAKEUP)
    lat = np.empty(min(20000, len(te)), dtype=float)
    for i in range(len(lat)):
        t = time.perf_counter()
        eng2.step_frame(te[i])
        lat[i] = (time.perf_counter() - t) * 1e3
    eng2.flush()

    return {
        'd': d, 'n_test': int(n), 'seed': seed,
        'chunk': 64,
        'wall_seconds': wall,
        'throughput_fps': float(len(te) / wall),
        'state_memory_bytes_final': int(byts[-1]),
        'state_memory_bytes_min': int(byts.min()),
        'state_memory_bytes_max': int(byts.max()),
        'state_memory_peak_to_peak': int(byts.max() - byts.min()),
        'state_memory_slope_bytes_per_100k_frames': float(coef[0] * 1e5),
        'state_memory_slope_stderr_per_100k_frames': float(se * 1e5),
        'maturation_queue_max_len': int(qlen.max()),
        'maturation_queue_final_len': int(qlen[-1]),
        'maturation_queue_bound': RETRO_LAG,
        'maturation_queue_within_bound': bool(qlen.max() <= RETRO_LAG + 1),
        'single_frame_ms_median': float(np.median(lat)),
        'single_frame_ms_p95': float(np.percentile(lat, 95)),
        'single_frame_ms_p99': float(np.percentile(lat, 99)),
        'single_frame_ms_max': float(lat.max()),
        'single_frame_fps': float(1000.0 / np.mean(lat)),
        'n_notifications': len(notif),
        'n_retro_episodes_at_flush': len(
            fl.get('retrospective_v51_episodes', []) or []),
        '_truth_episodes': len(truth),
    }


def main() -> None:
    pinned = assert_v521_pinned()
    prov = v52_baseline_provenance()
    tr, te, truth = make_world(521, d=12, n_train=2500, n_test=900)
    M = fit_models(tr)

    rt = realtime_identity(M, te)
    retro = retrospective_difference(M, te)
    zh = zero_horizon(M, te)
    ab = audit_budget(M, te)
    perf = [state_and_speed(M, 12, 100_000, 521),
            state_and_speed(M, 38, 25_000, 522)]

    res = {
        'pinned': pinned,
        'v52_baseline_provenance': prov,
        'pre_registration': 'doc/explorations/v521_release_qa.md section 4',
        'realtime_identity_vs_v52': rt,
        'retrospective_channel_counts': retro,
        'zero_horizon_causality': zh,
        'audit_budget': ab,
        'performance_on_changed_path': perf,
        'summary': {
            'realtime_bit_identical_to_v52': rt['all_bit_identical'],
            'realtime_notifications_identical_to_v52':
                rt['all_notifications_identical'],
            'zero_horizon_holds': (zh['all_prefixes_bit_identical']
                                   and zh['all_prefix_notifications_identical']),
            'audit_budget_respected': ab['all_within_budget'],
            'max_audit_overrun_frames': ab['max_overrun_frames'],
            'maturation_queue_bounded': all(
                p['maturation_queue_within_bound'] for p in perf),
            'state_slope_bytes_per_100k': [
                p['state_memory_slope_bytes_per_100k_frames'] for p in perf],
            'throughput_fps': [p['throughput_fps'] for p in perf],
            'single_frame_median_ms': [p['single_frame_ms_median'] for p in perf],
        },
    }
    OUT.write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps(res['summary'], indent=2))
    _ = truth


if __name__ == '__main__':
    main()
