"""Section 7 of the V5.1 pre-registration: commercial-PoC load measurements.

Three things the SMD confirmation cannot answer:

  1. State-memory growth under long continuous operation. The claim under test
     is that V5.1's state is bounded -- a token bucket, a 192-entry priority
     ring and per-regime moment buffers -- so RSS must not grow with the number
     of frames processed. Measured over a 240 000-frame replay in chunks,
     sampling RSS and the sizes of the allocator's own containers.
  2. Per-frame incremental latency, as opposed to the prefix-replay upper bound
     the SMD harness reports.
  3. Behaviour when the reference is thin or the diagnosis is not computable:
     what the pipeline does, not what it would ideally do.

Writes v51_poc_longrun.json beside this file. Nothing frozen is modified.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import pathlib
import resource
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from lambda3_detector.gate2.direct_structural import CONSISTENT, DEVIATION  # noqa: E402
from lambda3_detector.gate2.ortho_cusum import TwoStageOrthoCUSUM  # noqa: E402
from lambda3_detector.gate2.spatial_moment import (  # noqa: E402
    RegimeMoments, SpatialMomentDiagnosis,
)

OUT = pathlib.Path(__file__).resolve().parent / 'v51_poc_longrun.json'
MOD = pathlib.Path(__file__).resolve().parents[3] / 'lambda3_detector' / 'gate2' / 'ortho_cusum.py'
V51_DIGEST = '73502639a52be83b'

D = 38                       # the SMD feature count
N_TRAIN = 4000
N_LONG = 240_000
CHUNK = 4000
EXTRA = 0.02


def _rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def _fit():
    rng = np.random.default_rng(20261207)
    tr = rng.standard_normal((N_TRAIN, D))
    moments = RegimeMoments.from_means_covs(
        np.zeros((1, D)), np.eye(D)[None, :, :], np.ones(1), reg_lambda=1e-3)
    blocks = [tr[b: b + 2000] for b in range(0, N_TRAIN, 2000)]
    ts = TwoStageOrthoCUSUM().fit(blocks, moments=moments)
    return ts, tr, moments


def longrun(ts) -> dict:
    """Replay 240 000 frames as independent consecutive chunks, as an operator
    would, and watch RSS and the allocator's own state."""
    rng = np.random.default_rng(99)
    samples = []
    t_start = time.perf_counter()
    cpu_start = time.process_time()
    total = 0
    for c in range(N_LONG // CHUNK):
        X = rng.standard_normal((CHUNK, D))
        if c % 11 == 7:                        # an occasional real excursion
            X[1000:1100, 3] += 0.5
            X[2000:2010, 7] -= 5.0
        t0 = time.perf_counter()
        r = ts.score_series(X, wakeup_mode='E_adaptive_allocator',
                            extra_silent_audit_budget=EXTRA)
        dt = time.perf_counter() - t0
        total += CHUNK
        if c % 6 == 0:
            gc.collect()
            samples.append({
                'frames_processed': total,
                'rss_mb': _rss_mb(),
                'chunk_ms': round(1000.0 * dt, 2),
                'ms_per_frame': round(1000.0 * dt / CHUNK, 5),
                'stage2_active_fraction': round(r.stage2_active_fraction, 4),
                'equivalent_od2': round(r.equivalent_od2_compute_fraction, 4),
            })
    wall = time.perf_counter() - t_start
    cpu = time.process_time() - cpu_start
    rss = np.array([s['rss_mb'] for s in samples], dtype=float)
    mpf = np.array([s['ms_per_frame'] for s in samples], dtype=float)
    # a linear fit of RSS against frames processed; a bounded-state
    # implementation must have a slope indistinguishable from zero
    x = np.array([s['frames_processed'] for s in samples], dtype=float)
    slope = float(np.polyfit(x, rss, 1)[0])
    return {
        'frames': total, 'chunk_frames': CHUNK, 'n_samples': len(samples),
        'wall_s': round(wall, 1), 'cpu_s': round(cpu, 1),
        'throughput_frames_per_s': round(total / wall, 1),
        'rss_mb_first': float(rss[0]), 'rss_mb_last': float(rss[-1]),
        'rss_mb_max': float(rss.max()),
        'rss_mb_growth_per_100k_frames': round(slope * 100_000.0, 3),
        'ms_per_frame_mean': round(float(mpf.mean()), 5),
        'ms_per_frame_p95': round(float(np.percentile(mpf, 95)), 5),
        'ms_per_frame_max': round(float(mpf.max()), 5),
        'ms_per_frame_first_vs_last': [float(mpf[0]), float(mpf[-1])],
        'samples': samples,
    }


def thin_reference(moments) -> dict:
    """What happens when the reference is too thin, or a window cannot be
    diagnosed at all. Reported as observed behaviour, not as a desideratum."""
    rng = np.random.default_rng(5)
    out = {}
    # (a) fewer reference windows than min_reference_windows
    for n_ref in (4, 12, 30, 60):
        sd = SpatialMomentDiagnosis(
            moments=moments, min_reference_windows=30, z_threshold=4.0,
            estimator_mode='E_regime_ring_multiresolution',
            base_window_size=32, long_window_size=max(64, 2 * D),
            ring_saddle_frames=2)
        Ztr = rng.standard_normal((32 * n_ref, D))
        try:
            sd = sd.fit([Ztr], reference_regimes=[np.zeros(len(Ztr), dtype=np.int32)])
            W = rng.standard_normal((32, D))
            W[:, 2] += 6.0
            v = sd.diagnose(W, regimes=np.zeros(32, dtype=np.int32))
            out[f'n_ref_windows={n_ref}'] = {
                'fit': 'ok', 'outcome': str(v.outcome),
                'axes_evaluated': int(getattr(v, 'n_axes_evaluated',
                                              getattr(v, 'axes_evaluated', -1)) or -1),
                'is_uncomputable': bool(str(v.outcome) == 'UNCOMPUTABLE'),
            }
        except Exception as exc:                          # recorded, not hidden
            out[f'n_ref_windows={n_ref}'] = {'fit': 'raised',
                                             'error': f'{type(exc).__name__}: {exc}'}
    # (b) a degenerate window: one dead sensor and a constant hold
    sd = SpatialMomentDiagnosis(
        moments=moments, min_reference_windows=30, z_threshold=4.0,
        estimator_mode='E_regime_ring_multiresolution',
        base_window_size=32, long_window_size=max(64, 2 * D),
        ring_saddle_frames=2).fit(
            [rng.standard_normal((4000, D))],
            reference_regimes=[np.zeros(4000, dtype=np.int32)])
    cases = {
        'constant_hold': np.tile(rng.standard_normal(D), (32, 1)),
        'all_zero': np.zeros((32, D)),
        'single_dead_sensor': rng.standard_normal((32, D)),
        'nan_free_but_huge': rng.standard_normal((32, D)) * 1e6,
    }
    cases['single_dead_sensor'][:, 0] = 0.0
    for name, W in cases.items():
        try:
            v = sd.diagnose(W, regimes=np.zeros(32, dtype=np.int32))
            out[name] = {'outcome': str(v.outcome),
                         'is_uncomputable': bool(str(v.outcome) == 'UNCOMPUTABLE')}
        except Exception as exc:
            out[name] = {'error': f'{type(exc).__name__}: {exc}'}
    out['_legend'] = {'CONSISTENT': CONSISTENT, 'DEVIATION': DEVIATION}
    return out


def single_long_call(ts) -> dict:
    """The complementary measurement: one score_series call over a very long
    series. Chunked replay only shows cross-call leaks; this shows whether the
    allocator's own state grows with the number of frames inside one call.

    O(n) output arrays are unavoidable and are accounted for separately: the
    result object alone holds about 2 * n * d float64 for the two CUSUM
    accumulators, so the figure of interest is RSS growth ABOVE that.
    """
    rng = np.random.default_rng(1234)
    rows = []
    for n in (24_000, 60_000, 120_000, 240_000):
        X = rng.standard_normal((n, D))
        gc.collect()
        before = _rss_mb()
        t0 = time.perf_counter()
        r = ts.score_series(X, wakeup_mode='E_adaptive_allocator',
                            extra_silent_audit_budget=EXTRA)
        dt = time.perf_counter() - t0
        after = _rss_mb()
        output_mb = (2.0 * n * D * 8.0) / (1024.0 ** 2)
        rows.append({
            'n_frames': n, 'wall_s': round(dt, 2),
            'ms_per_frame': round(1000.0 * dt / n, 5),
            'rss_mb_before': before, 'rss_mb_after': after,
            'accounted_output_arrays_mb': round(output_mb, 1),
            'rss_above_output_arrays_mb': round(after - output_mb, 1),
            'stage2_active_fraction': round(r.stage2_active_fraction, 4),
            'equivalent_od2': round(r.equivalent_od2_compute_fraction, 4),
        })
        del X, r
        gc.collect()
    mpf = [row['ms_per_frame'] for row in rows]
    return {
        'rows': rows,
        'ms_per_frame_ratio_240k_over_24k': round(mpf[-1] / mpf[0], 3),
        'note': ('a per-frame cost that does not grow with n is the evidence that '
                 'no step of the pass is super-linear; RSS is dominated by the '
                 'O(n) output arrays, which are accounted for explicitly.'),
    }


def main() -> dict:
    dg = hashlib.sha256(MOD.read_bytes()).hexdigest()
    if dg[:16] != V51_DIGEST:
        raise RuntimeError(f'not the pinned v5.1 module ({dg[:16]})')
    ts, tr, moments = _fit()
    res = {'module_sha256': dg, 'd': D,
           'pre_registration': 'doc/explorations/v51_final_confirmation.md section 7',
           'longrun': longrun(ts),
           'single_long_call': single_long_call(ts),
           'thin_reference_and_uncomputable': thin_reference(moments)}
    OUT.write_text(json.dumps(res, indent=2, default=str) + '\n')
    return res


if __name__ == '__main__':
    r = main()
    lr = dict(r['longrun']); lr.pop('samples')
    print(json.dumps(lr, indent=2))
    print(json.dumps(r['single_long_call'], indent=2))
    print(json.dumps(r['thin_reference_and_uncomputable'], indent=2)[:2500])
