"""Section 5 of the V5.2 pre-registration: 1.05M-frame operation and state memory.

Independent of Carbon's benchmark: my own seeds, regime schedule and stress
cases. Observer-only and end-to-end are measured separately, and dynamic state
memory is reported separately from process RSS.

The test for "true state inheritance, no full-history recompute" is the slope
of per-chunk wall time against cumulative frames: a recompute shows a linear
ramp, state inheritance shows a flat line.

Writes v52_longrun_1m.json beside this file. Nothing frozen is modified.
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
    EXTRA_BUDGET, assert_pinned, fit_models, make_world, new_engine,
)
from lambda3_detector.gate2.streaming_engine import StatefulTwoStageCUSUM  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent / 'v52_longrun_1m.json'

D = 24
N_LONG = 1_050_000
CHUNK = 500
SAMPLE_EVERY = 40          # sample every 40 chunks = every 20 000 frames


def _rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def _stream_source(seed: int, n: int, d: int, mode: str):
    """Generator of `CHUNK`-sized blocks; never materialises the whole series."""
    rng = np.random.default_rng(seed)
    t = 0
    while t < n:
        m = min(CHUNK, n - t)
        X = rng.standard_normal((m, d))
        idx = np.arange(t, t + m)
        if mode == 'mixed':
            X[:, 0] += 0.4 * np.sin(idx / 40.0)
            seg = (idx // 50_000) % 3
            X[seg == 1] += 0.8                       # regime shifts
            X[seg == 2, : d // 2] -= 0.6
            hit = (idx % 97_000) < 120               # periodic real excursions
            X[hit, 3] += 4.0
        elif mode == 'single_long_anomaly':
            X[:, 0] += 0.4 * np.sin(idx / 40.0)
            X[idx >= 20_000, 5] += 3.0               # one anomaly, never ends
        elif mode == 'frequent_regime_transitions':
            X += np.where(((idx // 40) % 2)[:, None] == 1, 1.2, -1.2)
        elif mode == 'notification_storm':
            X[:, 0] += 0.4 * np.sin(idx / 40.0)
            X[(idx % 24) < 6, 7] += 6.0              # dense repeated alarms
        yield idx, X
        t += m


def observer_only(M, n: int, mode: str = 'mixed') -> dict:
    """StatefulTwoStageCUSUM alone, so the observer's cost is not hidden by Gate 1."""
    cu = StatefulTwoStageCUSUM(
        M['ts'], wakeup_mode='E_adaptive_allocator',
        extra_silent_audit_budget=EXTRA_BUDGET,
        lookback_prefix=M['Ztr'][-64:], lookback_regimes=M['tr_reg'][-64:])
    samples, k = [], 0
    t_start, cpu0 = time.perf_counter(), time.process_time()
    budget_violation = 0.0
    for idx, X in _stream_source(999, n, M['Ztr'].shape[1], mode):
        Z = (X - M['mu']) / M['sd']
        regs = M['g1'].det.gmm.predict((X - M['mu']) / M['sd']).astype(np.int32)
        t0 = time.perf_counter()
        cu.process_chunk(Z, regimes=regs)
        dt = time.perf_counter() - t0
        T = cu.cumulative_valid_frames
        spent = cu.cumulative_extra_audit_fraction * T
        budget_violation = max(budget_violation, spent - EXTRA_BUDGET * T)
        if k % SAMPLE_EVERY == 0:
            samples.append({'frames': int(T), 'chunk_ms': round(1000.0 * dt, 3),
                            'state_bytes': int(cu.state_memory_bytes()),
                            'equivalent_od2': round(cu.cumulative_equivalent_od2_fraction, 4),
                            'extra_audit_fraction': round(cu.cumulative_extra_audit_fraction, 5)})
        k += 1
    wall = time.perf_counter() - t_start
    return _summarise('observer_only', samples, wall, time.process_time() - cpu0, n,
                      extra={'max_cumulative_extra_audit_overrun_frames':
                             round(float(budget_violation), 3),
                             'final_equivalent_od2': samples[-1]['equivalent_od2'],
                             'final_extra_audit_fraction': samples[-1]['extra_audit_fraction']})


def end_to_end(M, n: int, mode: str) -> dict:
    eng = new_engine(M)
    samples, k = [], 0
    n_notif = n_eps = 0
    t_start, cpu0 = time.perf_counter(), time.process_time()
    for idx, X in _stream_source(31337, n, M['Ztr'].shape[1], mode):
        t0 = time.perf_counter()
        o = eng.process_chunk(X, frame_ids=idx, timestamps=idx.astype(float))
        dt = time.perf_counter() - t0
        n_notif += len(o.emitted_notifications)
        n_eps += len(o.diagnosed_episodes)
        if k % SAMPLE_EVERY == 0:
            gc.collect()
            samples.append({'frames': int(idx[-1]) + 1, 'chunk_ms': round(1000.0 * dt, 3),
                            'state_bytes': int(eng.state_memory_bytes()),
                            'rss_mb': _rss_mb(),
                            'cum_notifications': n_notif, 'cum_episodes': n_eps})
        k += 1
    wall = time.perf_counter() - t_start
    eng.flush()
    return _summarise(f'end_to_end:{mode}', samples, wall,
                      time.process_time() - cpu0, n,
                      extra={'n_emitted_notifications': n_notif,
                             'n_realtime_episodes': n_eps,
                             'operational_summary': eng.operational_summary()})


def _summarise(label, samples, wall, cpu, n, extra=None) -> dict:
    ms = np.array([s['chunk_ms'] for s in samples], dtype=float)
    sb = np.array([s['state_bytes'] for s in samples], dtype=float)
    fr = np.array([s['frames'] for s in samples], dtype=float)
    dec = max(1, len(ms) // 10)
    slope_ms = float(np.polyfit(fr, ms, 1)[0])
    slope_sb = float(np.polyfit(fr, sb, 1)[0])
    out = {
        'label': label, 'frames': n, 'chunk_frames': CHUNK, 'n_samples': len(samples),
        'wall_s': round(wall, 1), 'cpu_s': round(cpu, 1),
        'throughput_frames_per_s': round(n / wall, 1),
        'chunk_ms_mean': round(float(ms.mean()), 3),
        'chunk_ms_first_decile_mean': round(float(ms[:dec].mean()), 3),
        'chunk_ms_last_decile_mean': round(float(ms[-dec:].mean()), 3),
        'chunk_ms_last_over_first': round(float(ms[-dec:].mean() / max(ms[:dec].mean(), 1e-9)), 3),
        'chunk_ms_slope_per_100k_frames': round(slope_ms * 100_000.0, 4),
        'ms_per_frame_mean': round(float(ms.mean()) / CHUNK, 5),
        'ms_per_frame_p95': round(float(np.percentile(ms, 95)) / CHUNK, 5),
        'ms_per_frame_p99': round(float(np.percentile(ms, 99)) / CHUNK, 5),
        'ms_per_frame_max': round(float(ms.max()) / CHUNK, 5),
        'state_bytes_first': int(sb[0]), 'state_bytes_last': int(sb[-1]),
        'state_bytes_max': int(sb.max()),
        'state_bytes_growth_per_100k_frames': round(slope_sb * 100_000.0, 2),
        'no_full_history_recompute': bool(ms[-dec:].mean() / max(ms[:dec].mean(), 1e-9) < 1.5),
        'state_bounded_under_1kb_per_100k': bool(abs(slope_sb * 100_000.0) < 1024.0),
        'samples': samples,
    }
    if extra:
        out.update(extra)
    return out


def single_frame_latency(M, n: int = 20_000) -> dict:
    """The genuine online cost: one frame per call."""
    eng = new_engine(M)
    rng = np.random.default_rng(4242)
    X = rng.standard_normal((n, M['Ztr'].shape[1]))
    X[:, 0] += 0.4 * np.sin(np.arange(n) / 40.0)
    X[9000:9100, 3] += 4.0
    lat = np.empty(n, dtype=float)
    for t in range(n):
        t0 = time.perf_counter()
        eng.step_frame(X[t], frame_id=t, timestamp=float(t))
        lat[t] = 1000.0 * (time.perf_counter() - t0)
    return {'n_frames': n,
            'ms_per_frame_mean': round(float(lat.mean()), 5),
            'ms_per_frame_p50': round(float(np.percentile(lat, 50)), 5),
            'ms_per_frame_p95': round(float(np.percentile(lat, 95)), 5),
            'ms_per_frame_p99': round(float(np.percentile(lat, 99)), 5),
            'ms_per_frame_max': round(float(lat.max()), 5),
            'frames_per_s': round(1000.0 / float(lat.mean()), 1),
            'state_bytes_final': int(eng.state_memory_bytes())}


def main() -> dict:
    t0 = time.time()
    tr, _, _ = make_world(20261207, d=D, n_train=6000, n_test=16)
    M = fit_models(tr)
    res = {'pinned': assert_pinned(), 'd': D,
           'pre_registration': 'doc/explorations/v52_final_qa.md section 5',
           'frames': N_LONG, 'chunk_frames': CHUNK,
           'note': 'dynamic state memory (state_memory_bytes) is reported apart from '
                   'process RSS; RSS is a high-water mark of the whole process and is '
                   'not the boundedness criterion.'}
    print('observer-only 1.05M...', flush=True)
    res['observer_only'] = observer_only(M, N_LONG, 'mixed')
    print('end-to-end 1.05M...', flush=True)
    res['end_to_end_mixed'] = end_to_end(M, N_LONG, 'mixed')
    for mode, n in (('single_long_anomaly', 200_000),
                    ('frequent_regime_transitions', 200_000),
                    ('notification_storm', 200_000)):
        print(f'stress {mode}...', flush=True)
        res[f'stress_{mode}'] = end_to_end(M, n, mode)
    print('single-frame latency...', flush=True)
    res['single_frame_latency'] = single_frame_latency(M)
    res['elapsed_s'] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(res, indent=2, default=str) + '\n')
    return res


if __name__ == '__main__':
    r = main()
    for k, v in r.items():
        if isinstance(v, dict) and 'chunk_ms_mean' in v:
            print(json.dumps({kk: vv for kk, vv in v.items()
                              if kk not in ('samples', 'operational_summary')}, indent=1))
    print(json.dumps(r['single_frame_latency'], indent=1))
