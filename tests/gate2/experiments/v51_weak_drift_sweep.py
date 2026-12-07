"""Section 6 of the V5.1 pre-registration: independent weak / sub-slack drift sweep.

Independent of Carbon's generator: own seeds (20261207 + k), own factor
structure, own normal model. The grid, the levels and the measured quantities
were fixed in doc/explorations/v51_final_confirmation.md before any cell was
read, and no threshold or parameter is adjusted after a cell is read.

Each cell is one (amplitude, correlation, duration, autocorrelation, dimension)
combination. For every cell two series are generated from the same normal
process: one with an injected drift episode and one without. The first gives
capture and real-time delay; the second gives the false-alarm rate on a matched
anomaly-free series, so the capture figure is never read on its own.

Writes v51_weak_drift_sweep.json beside this file.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import pathlib
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from lambda3_detector.gate2.ortho_cusum import TwoStageOrthoCUSUM  # noqa: E402
from lambda3_detector.gate2.spatial_moment import RegimeMoments  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent / 'v51_weak_drift_sweep.json'
MOD = pathlib.Path(__file__).resolve().parents[3] / 'lambda3_detector' / 'gate2' / 'ortho_cusum.py'
V51_DIGEST = '73502639a52be83b'

AMPS = (0.15, 0.25, 0.40, 0.70)
RHOS = (0.0, 0.5, 0.9)
DURS = (24, 64, 192)
PHIS = (0.0, 0.6, 0.9)
DIMS = (8, 24, 48)
CENTRE = (0.25, 0.5, 64, 0.6, 24)
N_CENTRE_REPEATS = 8
N_TRAIN, N_TEST = 4000, 2048
BASE_SEED = 20261207
EXTRA = 0.02
L_BLK = 16


def _chol(d: int, rho: float) -> np.ndarray:
    C = np.full((d, d), rho, dtype=np.float64)
    np.fill_diagonal(C, 1.0)
    return np.linalg.cholesky(C + 1e-9 * np.eye(d))


def _ar1(rng, n: int, d: int, phi: float, Lc: np.ndarray) -> np.ndarray:
    """AR(1) in time, correlated across sensors, unit marginal variance."""
    innov = rng.standard_normal((n, d)) @ Lc.T
    if phi <= 0.0:
        return innov
    out = np.empty_like(innov)
    out[0] = innov[0]
    scale = np.sqrt(1.0 - phi * phi)
    for t in range(1, n):
        out[t] = phi * out[t - 1] + scale * innov[t]
    return out


def _cell(amp: float, rho: float, dur: int, phi: float, d: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    Lc = _chol(d, rho)
    tr = _ar1(rng, N_TRAIN, d, phi, Lc)
    moments = RegimeMoments.from_means_covs(
        np.zeros((1, d)), (Lc @ Lc.T)[None, :, :], np.ones(1), reg_lambda=1e-3)
    blocks = [tr[b: b + 2000] for b in range(0, N_TRAIN, 2000)]
    ts = TwoStageOrthoCUSUM().fit(blocks, moments=moments)

    # the drift must live in 1^perp, or Gate 1's own channel mean would see it:
    # a zero-sum pattern over half the sensors
    pat = np.zeros(d)
    half = max(1, d // 2)
    pat[:half] = 1.0
    pat[half: 2 * half] = -1.0
    pat /= np.linalg.norm(pat)

    a0 = N_TEST // 2
    results = {}
    for label in ('with_drift', 'clean'):
        X = _ar1(np.random.default_rng(seed + 10_000 + (0 if label == 'clean' else 1)),
                 N_TEST, d, phi, Lc)
        if label == 'with_drift':
            ramp = np.linspace(0.0, 1.0, dur)[:, None]
            X[a0: a0 + dur] += amp * ramp * pat[None, :]
        t0 = time.process_time()
        r = ts.score_series(X, wakeup_mode='E_adaptive_allocator',
                            extra_silent_audit_budget=EXTRA)
        cpu = time.process_time() - t0
        rt = np.asarray(r.realtime_flagged, dtype=bool)
        retro = np.asarray(r.flagged, dtype=bool)
        s1 = np.asarray(r.stage1_ratio) >= 1.0
        s2 = np.asarray(r.stage2_flagged, dtype=bool)
        aud = np.asarray(r.audit_only_flagged, dtype=bool)
        if label == 'with_drift':
            ep = slice(a0, a0 + dur)
            # a real-time flag may legitimately land at the block boundary that
            # closes the episode, so allow one block of flush -- declared here,
            # not tuned afterwards
            flush = slice(a0, min(N_TEST, a0 + dur + L_BLK))
            hit = np.flatnonzero(rt[flush])
            results[label] = {
                'captured_realtime': bool(rt[flush].any()),
                'captured_retrospective': bool(retro[ep].any()),
                'captured_stage1_only': bool(s1[ep].any()),
                'captured_stage2': bool(s2[ep].any()),
                'captured_audit_only': bool(aud[ep].any()),
                'realtime_delay_frames': int(hit[0]) if hit.size else -1,
                'cpu_s': round(cpu, 4),
            }
        else:
            results[label] = {
                'false_alarm_rate_realtime': round(float(rt.mean()), 5),
                'false_alarm_rate_retrospective': round(float(retro.mean()), 5),
                'equivalent_od2_compute_fraction': round(
                    r.equivalent_od2_compute_fraction, 4),
                'cpu_s': round(cpu, 4),
            }
    return {'amp': amp, 'rho': rho, 'dur': dur, 'phi': phi, 'd': d, 'seed': seed,
            **results['with_drift'],
            **results['clean']}


def main() -> dict:
    dg = hashlib.sha256(MOD.read_bytes()).hexdigest()
    if dg[:16] != V51_DIGEST:
        raise RuntimeError(f'not the pinned v5.1 module ({dg[:16]})')
    t0 = time.time()
    cells = []
    k = 0
    grid = list(itertools.product(AMPS, RHOS, DURS, PHIS, DIMS))
    for amp, rho, dur, phi, d in grid:
        k += 1
        cells.append(_cell(amp, rho, dur, phi, d, BASE_SEED + k))
        if k % 25 == 0:
            print(f'  {k}/{len(grid)} cells ({round(time.time() - t0)}s)', flush=True)
    for rep in range(N_CENTRE_REPEATS):
        k += 1
        cells.append({'centre_repeat': rep, **_cell(*CENTRE, BASE_SEED + 500_000 + rep)})

    arr_cap = np.array([c['captured_realtime'] for c in cells[:len(grid)]], dtype=float)
    out = {
        'module_sha256': dg, 'n_cells': len(cells), 'n_grid_cells': len(grid),
        'pre_registration': 'doc/explorations/v51_final_confirmation.md section 6',
        'generator': 'independent: own seeds, AR(1) x sensor-correlated, zero-sum drift pattern',
        'extra_silent_audit_budget': EXTRA,
        'overall': {
            'capture_rate_realtime': round(float(arr_cap.mean()), 4),
            'capture_rate_retrospective': round(float(np.mean(
                [c['captured_retrospective'] for c in cells[:len(grid)]])), 4),
            'mean_false_alarm_rate_realtime': round(float(np.mean(
                [c['false_alarm_rate_realtime'] for c in cells])), 5),
            'max_false_alarm_rate_realtime': round(float(max(
                c['false_alarm_rate_realtime'] for c in cells)), 5),
            'mean_equivalent_od2_compute_fraction': round(float(np.mean(
                [c['equivalent_od2_compute_fraction'] for c in cells])), 4),
            'mean_cpu_s_per_2048_frames': round(float(np.mean(
                [c['cpu_s'] for c in cells])), 4),
        },
        'by_amplitude': {}, 'by_duration': {}, 'by_correlation': {},
        'by_autocorrelation': {}, 'by_dimension': {},
        'centre_repeats': [c for c in cells if 'centre_repeat' in c],
        'cells': cells,
        'elapsed_s': round(time.time() - t0, 1),
    }
    g = cells[:len(grid)]
    for key, bucket, levels in (('amp', 'by_amplitude', AMPS),
                                ('dur', 'by_duration', DURS),
                                ('rho', 'by_correlation', RHOS),
                                ('phi', 'by_autocorrelation', PHIS),
                                ('d', 'by_dimension', DIMS)):
        for lv in levels:
            sub = [c for c in g if c[key] == lv]
            dly = [c['realtime_delay_frames'] for c in sub if c['realtime_delay_frames'] >= 0]
            out[bucket][str(lv)] = {
                'n': len(sub),
                'capture_rate_realtime': round(float(np.mean(
                    [c['captured_realtime'] for c in sub])), 4),
                'capture_rate_retrospective': round(float(np.mean(
                    [c['captured_retrospective'] for c in sub])), 4),
                'capture_rate_audit_only': round(float(np.mean(
                    [c['captured_audit_only'] for c in sub])), 4),
                'capture_rate_stage1_only': round(float(np.mean(
                    [c['captured_stage1_only'] for c in sub])), 4),
                'mean_realtime_delay_frames': round(float(np.mean(dly)), 2) if dly else None,
                'mean_false_alarm_rate_realtime': round(float(np.mean(
                    [c['false_alarm_rate_realtime'] for c in sub])), 5),
            }
    OUT.write_text(json.dumps(out, indent=2) + '\n')
    return out


if __name__ == '__main__':
    r = main()
    print(json.dumps({k: v for k, v in r.items()
                      if k not in ('cells', 'centre_repeats')}, indent=2)[:3500])
