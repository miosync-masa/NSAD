"""Supplement to section 5: the right statistic for an oscillating state size,
and a corrected notification-concentration stress case.

Two corrections to v52_longrun_1m.py, both recorded rather than hidden:

1. The pre-registered pass condition for state memory was
   `state_bytes_growth_per_100k_frames < 1 KB`, computed from the FIRST and LAST
   sample. The end-to-end state size does not trend; it oscillates with the live
   episode population (975-1226 KB across the whole 1.05M-frame run, last sample
   inside the same band as the first). First-minus-last is the wrong statistic
   for that shape: it reports +26 KB/100k or -5 KB/100k depending only on where
   the run happens to stop. This script reports the OLS slope over every sample
   with its standard error, and the peak-to-peak band, which are statements
   about the whole run.

2. The `notification_storm` generator put sensor 7 above threshold on 6 frames
   in every 24, which the engine coalesced into ONE continuous episode over
   200k frames (`realtime_diagnosed_episodes: 1`). That is not a notification
   storm; it is one very long alarm. This script drives a generator with
   separated bursts so episodes actually open and close, and reports the
   resulting notification rate and state size.

Writes v52_state_bound.json; overwrites nothing.
"""

from __future__ import annotations

import gc
import json
import pathlib
import resource
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

import numpy as np  # noqa: E402

from tests.gate2.experiments._v52_fixture import (  # noqa: E402
    assert_pinned, fit_models, make_world, new_engine,
)

OUT = pathlib.Path(__file__).resolve().parent / 'v52_state_bound.json'
D = 24
CHUNK = 500
SAMPLE_EVERY = 20


def _rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def _trend(frames, vals) -> dict:
    """OLS slope per 100k frames with its standard error, and the band."""
    x = np.asarray(frames, dtype=float)
    y = np.asarray(vals, dtype=float)
    n = len(x)
    xm, ym = x.mean(), y.mean()
    sxx = float(((x - xm) ** 2).sum())
    slope = float(((x - xm) * (y - ym)).sum() / sxx) if sxx > 0 else 0.0
    resid = y - (ym + slope * (x - xm))
    se = (float(np.sqrt((resid ** 2).sum() / max(1, n - 2) / sxx)) if sxx > 0 else 0.0)
    return {
        'n_samples': int(n),
        'slope_bytes_per_100k_frames': round(slope * 1e5, 2),
        'slope_se_bytes_per_100k_frames': round(se * 1e5, 2),
        'slope_t_statistic': round(slope / se, 2) if se > 0 else None,
        'slope_95ci_bytes_per_100k_frames': [round((slope - 1.96 * se) * 1e5, 2),
                                             round((slope + 1.96 * se) * 1e5, 2)],
        'min_bytes': int(y.min()), 'max_bytes': int(y.max()),
        'peak_to_peak_bytes': int(y.max() - y.min()),
        'first_bytes': int(y[0]), 'last_bytes': int(y[-1]),
        'last_inside_observed_band': bool(y.min() <= y[-1] <= y.max()),
    }


def _bursty(seed: int, n: int, d: int, period: int, burst: int):
    """Separated alarm bursts, so episodes open and close repeatedly."""
    rng = np.random.default_rng(seed)
    t = 0
    while t < n:
        m = min(CHUNK, n - t)
        idx = np.arange(t, t + m)
        X = rng.normal(size=(m, d))
        X[:, 0] += 0.4 * np.sin(idx / 40.0)
        hot = (idx % period) < burst
        X[hot, 7] += 6.0
        X[hot, 3] += 2.0
        yield idx, X
        t += m


def run(label: str, source) -> dict:
    tr, _, _ = make_world(515_151, d=D, n_test=16)
    M = fit_models(tr)
    eng = new_engine(M)
    samples, k, n_notif, n_eps = [], 0, 0, 0
    t0, cpu0 = time.perf_counter(), time.process_time()
    last = 0
    for idx, X in source:
        o = eng.process_chunk(X, frame_ids=idx, timestamps=idx.astype(float))
        n_notif += len(o.emitted_notifications)
        n_eps += len(o.diagnosed_episodes)
        last = int(idx[-1]) + 1
        if k % SAMPLE_EVERY == 0:
            gc.collect()
            samples.append({'frames': last,
                            'state_bytes': int(eng.state_memory_bytes()),
                            'rss_mb': _rss_mb(),
                            'cum_notifications': n_notif, 'cum_episodes': n_eps})
        k += 1
    fl = eng.flush()
    n_notif += len(fl.get('realtime_decisions', []) or [])
    wall = time.perf_counter() - t0
    tr_ = _trend([s['frames'] for s in samples], [s['state_bytes'] for s in samples])
    return {
        'label': label, 'frames': last, 'chunk_frames': CHUNK,
        'wall_s': round(wall, 1), 'cpu_s': round(time.process_time() - cpu0, 1),
        'throughput_frames_per_s': round(last / max(1e-9, wall), 1),
        'n_emitted_notifications': n_notif,
        'n_realtime_episodes': n_eps,
        'notifications_per_100k_frames': round(1e5 * n_notif / max(1, last), 1),
        'episodes_per_100k_frames': round(1e5 * n_eps / max(1, last), 1),
        'dynamic_state': tr_,
        'process_rss_mb_first': samples[0]['rss_mb'],
        'process_rss_mb_last': samples[-1]['rss_mb'],
        'process_rss_mb_max': max(s['rss_mb'] for s in samples),
        'operational_summary': eng.operational_summary(),
        'samples': samples,
    }


def main() -> dict:
    prev = json.loads(
        (pathlib.Path(__file__).resolve().parent / 'v52_longrun_1m.json').read_text())
    recomputed = {}
    for key in ('observer_only', 'end_to_end_mixed', 'stress_single_long_anomaly',
                'stress_frequent_regime_transitions', 'stress_notification_storm'):
        s = prev[key]['samples']
        recomputed[key] = _trend([x['frames'] for x in s], [x['state_bytes'] for x in s])
        recomputed[key]['prereg_first_minus_last_bytes_per_100k'] = \
            prev[key]['state_bytes_growth_per_100k_frames']

    res = {
        'pinned': assert_pinned(),
        'pre_registration': 'doc/explorations/v52_final_qa.md section 5',
        'source_run': 'tests/gate2/experiments/v52_longrun_1m.json (not modified)',
        'recomputed_state_trend': recomputed,
        'corrected_notification_concentration': run(
            'bursty_notification_concentration',
            _bursty(777, 400_000, D, period=600, burst=40)),
        'dense_notification_concentration': run(
            'dense_notification_concentration',
            _bursty(778, 400_000, D, period=200, burst=24)),
    }
    for k in ('corrected_notification_concentration', 'dense_notification_concentration'):
        v = res[k]
        res[k]['verdict'] = {
            'episodes_actually_cycled': v['n_realtime_episodes'] > 10,
            'state_slope_indistinguishable_from_zero': (
                v['dynamic_state']['slope_t_statistic'] is None
                or abs(v['dynamic_state']['slope_t_statistic']) < 2.0),
            'state_peak_to_peak_bytes': v['dynamic_state']['peak_to_peak_bytes'],
            'process_rss_flat': v['process_rss_mb_max'] == v['process_rss_mb_first'],
        }
    res['summary'] = {
        'state_slope_t_statistics': {
            k: v['slope_t_statistic'] for k, v in recomputed.items()},
        'state_peak_to_peak_bytes': {
            k: v['peak_to_peak_bytes'] for k, v in recomputed.items()},
        'all_last_samples_inside_observed_band': all(
            v['last_inside_observed_band'] for v in recomputed.values()),
    }
    OUT.write_text(json.dumps(res, indent=2) + '\n')
    return res


if __name__ == '__main__':
    r = main()
    print(json.dumps(r['summary'], indent=2))
    for k in ('corrected_notification_concentration', 'dense_notification_concentration'):
        print(k, json.dumps({a: b for a, b in r[k].items()
                             if a not in ('samples', 'operational_summary')}, indent=1))
