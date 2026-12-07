"""NSAD V5.2 — 1,000,000+ Frame Continuous Stateful Operational Benchmark.

Demonstrates production/PoC operational readiness over >= 1,050,000 continuous
38-dimensional (`D = 38`, SMD dimensionality) sensor frames while maintaining
100% continuous internal state across all chunks, strictly separating:

  1. **Track A — Observer-Only (`StatefulTwoStageCUSUM` 単体)**:
     - 1,050,000-frame continuous stateful stream (micro-chunks of 64 frames)
     - 20,000-frame single-frame (`step_frame`, `chunk = 1`) latency profile (`p50`, `p95`, `p99`, `max`)
  2. **Track B — Full End-to-End (`NSADStreamingEngine`)**:
     - Operational input validation (`missing` / `comm_loss` / `duplicate` / `out_of_order` / `hold`)
     - Frozen Gate 1 (6 scorers + GMM + unknown floor)
     - Gate 2 (`StatefulTwoStageCUSUM`) + bounded 128-frame past-interval retrospective Stage-2 re-analysis
     - Per-regime causal ring buffers + `SpatialMomentDiagnosis`
     - Online causal episode hold / ticket coalescing / notification management
     - 1,050,000-frame continuous stateful stream + 15,000-frame single-frame (`step_frame`) latency profile
  3. **Track C — Notification & Observation Equivalence + Mid-Stream Checkpoint Continuity**:
     - Direct comparison against Frozen V5.1 batch processing on a 25,003-frame
       multi-regime / multi-anomaly 38D validation stream (random non-16-aligned
       chunks + mid-stream checkpoint save/restore).

Supports running each track in an isolated OS process (`--track observer`, `--track e2e`,
`--track equivalence`, `--track aggregate`) so `resource.getrusage(RUSAGE_SELF).ru_maxrss`
measures true uncontaminated Peak RSS per track, or `--track all` (default).

Writes `v52_streaming_million_frame_benchmark.json` next to this script.
Zero bytes of Frozen Gate 1 or Frozen V5.1 Gate 2 are modified.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import hashlib
import json
import os
import pathlib
import resource
import sys
import tempfile
import time
from typing import Dict, List, Optional

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np  # noqa: E402

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from lambda3_detector.gate2 import (  # noqa: E402
    NSADStreamingEngine,
    RegimeMoments,
    SpatialMomentDiagnosis,
    StatefulTwoStageCUSUM,
    TwoStageOrthoCUSUM,
    diagnose_episodes,
    simulate_episode_management,
)
from tests.smd.phase2a.block_nsad import BlockNSAD  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
OUT_JSON = HERE / 'v52_streaming_million_frame_benchmark.json'
ORTHO_MOD = REPO_ROOT / 'lambda3_detector' / 'gate2' / 'ortho_cusum.py'
PINNED_V51_DIGEST = '73502639a52be83b'

D = 38
N_TRAIN = 3200
N_CONTINUOUS = 1_050_000
SEGMENT_FRAMES = 2500
MICRO_CHUNK = 128
CHECKPOINT_EVERY = 50_000
SPEC_EXTRA_BUDGET = 0.02

N_LATENCY_OBSERVER = 20_000
N_LATENCY_END_TO_END = 15_000
N_EQUIVALENCE_STREAM = 25_003


def _assert_v51_pin() -> str:
    dg = hashlib.sha256(ORTHO_MOD.read_bytes()).hexdigest()
    if dg[:16] != PINNED_V51_DIGEST:
        raise RuntimeError(
            f'ortho_cusum.py digest {dg[:16]} != pinned V5.1 digest {PINNED_V51_DIGEST}'
        )
    return dg


def _live_rss_mb() -> float:
    """Read current resident set size (`VmRSS`) on Linux from `/proc/self/statm`."""
    try:
        parts = pathlib.Path('/proc/self/statm').read_text().split()
        resident_pages = int(parts[1])
        page_bytes = os.sysconf('SC_PAGE_SIZE')
        return round((resident_pages * page_bytes) / (1024.0 * 1024.0), 2)
    except Exception:
        return _peak_rss_mb()


def _peak_rss_mb() -> float:
    """Read process peak RSS high-water mark (`ru_maxrss`) in MiB."""
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _latency_stats_ms(ns_arr: np.ndarray) -> Dict[str, float]:
    ms = ns_arr.astype(np.float64) / 1_000_000.0
    us = ns_arr.astype(np.float64) / 1_000.0
    return {
        'n_frames_measured': int(len(ns_arr)),
        'mean_ms': round(float(np.mean(ms)), 5),
        'p50_ms': round(float(np.percentile(ms, 50.0)), 5),
        'p95_ms': round(float(np.percentile(ms, 95.0)), 5),
        'p99_ms': round(float(np.percentile(ms, 99.0)), 5),
        'max_ms': round(float(np.max(ms)), 5),
        'mean_us': round(float(np.mean(us)), 2),
        'p50_us': round(float(np.percentile(us, 50.0)), 2),
        'p95_us': round(float(np.percentile(us, 95.0)), 2),
        'p99_us': round(float(np.percentile(us, 99.0)), 2),
        'max_us': round(float(np.max(us)), 2),
    }


def _build_38d_two_regime_plant(seed: int = 20261207):
    """Fit Frozen Gate 1 + SpatialMomentDiagnosis + TwoStageOrthoCUSUM on a 38D 2-regime plant."""
    rng = np.random.default_rng(seed)
    mu0 = np.zeros(D, dtype=np.float64)
    mu1 = np.linspace(-1.6, 1.6, D, dtype=np.float64)

    A0 = rng.normal(0.0, 0.18, size=(D, 6))
    A1 = rng.normal(0.0, 0.20, size=(D, 6))
    cov0 = np.eye(D, dtype=np.float64) * 0.82 + A0 @ A0.T
    cov1 = np.eye(D, dtype=np.float64) * 0.95 + A1 @ A1.T
    chol0 = np.linalg.cholesky(cov0)
    chol1 = np.linalg.cholesky(cov1)

    blocks = []
    for i in range(8):
        m_u, L_c = (mu0, chol0) if (i % 2 == 0) else (mu1, chol1)
        blocks.append(m_u + rng.standard_normal((N_TRAIN // 8, D)) @ L_c.T)
    X_train = np.vstack(blocks)

    t0 = time.perf_counter()
    g1 = BlockNSAD().fit_blocks(blocks, lookback_train=X_train)
    det = g1.det
    Z_tr = (X_train - det.clean_mu) / det.clean_sd
    tr_regs = det.gmm.predict(Z_tr).astype(np.int32)

    moments = RegimeMoments.from_means_covs(
        det.gmm.means_, det.gmm.covariances_, det.gmm.weights_, reg_lambda=1e-3
    )
    w_long = max(64, 2 * D)
    sp = SpatialMomentDiagnosis(
        moments=moments,
        min_reference_windows=30,
        z_threshold=4.0,
        estimator_mode='E_regime_ring_multiresolution',
        base_window_size=32,
        long_window_size=w_long,
        ring_saddle_frames=2,
    ).fit([Z_tr], reference_regimes=[tr_regs])

    cu_blocks = [Z_tr[b : b + 1600] for b in range(0, len(Z_tr), 1600)]
    cu_regs = [tr_regs[b : b + 1600] for b in range(0, len(tr_regs), 1600)]
    ts = TwoStageOrthoCUSUM(
        wakeup_mode='E_adaptive_allocator',
        extra_silent_audit_budget=SPEC_EXTRA_BUDGET,
    ).fit(cu_blocks, moments=moments, reference_regimes=cu_regs)
    fit_wall_s = time.perf_counter() - t0

    return {
        'mu0': mu0,
        'mu1': mu1,
        'chol0': chol0,
        'chol1': chol1,
        'X_train': X_train,
        'Z_tr': Z_tr,
        'tr_regs': tr_regs,
        'g1': g1,
        'moments': moments,
        'sp': sp,
        'ts': ts,
        'fit_wall_s': round(fit_wall_s, 3),
    }


def _generate_plant_segment(
    seg_idx: int,
    n_frames: int,
    rng: np.random.Generator,
    mu0: np.ndarray,
    mu1: np.ndarray,
    chol0: np.ndarray,
    chol1: np.ndarray,
) -> np.ndarray:
    """Generate one deterministic 38D plant segment with realistic regime switches & anomalies."""
    if seg_idx % 3 == 1:
        half = n_frames // 2
        x_a = mu0 + rng.standard_normal((half, D)) @ chol0.T
        x_b = mu1 + rng.standard_normal((n_frames - half, D)) @ chol1.T
        X = np.vstack([x_a, x_b])
    else:
        m_u, L_c = (mu0, chol0) if (seg_idx % 2 == 0) else (mu1, chol1)
        X = m_u + rng.standard_normal((n_frames, D)) @ L_c.T

    if seg_idx % 5 == 2:
        X[400, 4] += 7.0
    if seg_idx % 8 == 3:
        X[900:1020, 1] += 1.65
        X[900:1020, 2] -= 1.65
    if seg_idx % 12 == 7:
        X[1600:1690, :5] += 3.2
    return X


# ---------------------------------------------------------------------------
# Track A: Observer-Only (`StatefulTwoStageCUSUM` 単体)
# ---------------------------------------------------------------------------
def run_observer_only_benchmark(plant: Dict[str, object]) -> Dict[str, object]:
    ts: TwoStageOrthoCUSUM = plant['ts']
    det = plant['g1'].det
    Z_tr: np.ndarray = plant['Z_tr']
    tr_regs: np.ndarray = plant['tr_regs']

    observer = StatefulTwoStageCUSUM(
        ts,
        wakeup_mode='E_adaptive_allocator',
        extra_silent_audit_budget=SPEC_EXTRA_BUDGET,
        lookback_prefix=Z_tr[-64:],
        lookback_regimes=tr_regs[-64:],
    )

    rng = np.random.default_rng(100_001)
    n_segs = N_CONTINUOUS // SEGMENT_FRAMES
    checkpoints: List[Dict[str, object]] = []
    budget_violations = 0

    gc.collect()
    rss_before = _live_rss_mb()
    wall_elapsed = 0.0
    cpu_elapsed = 0.0
    total_flagged = 0
    total_retro_updates = 0

    for s_idx in range(n_segs):
        X_raw = _generate_plant_segment(
            s_idx,
            SEGMENT_FRAMES,
            rng,
            plant['mu0'],
            plant['mu1'],
            plant['chol0'],
            plant['chol1'],
        )
        Z_seg = (X_raw - det.clean_mu) / det.clean_sd

        t_w0 = time.perf_counter()
        t_c0 = time.process_time()
        for a in range(0, SEGMENT_FRAMES, MICRO_CHUNK):
            out = observer.process_chunk(Z_seg[a : a + MICRO_CHUNK])
            total_flagged += int(np.sum(out.realtime_flagged))
            total_retro_updates += len(out.retrospective_updates)
        cpu_elapsed += time.process_time() - t_c0
        wall_elapsed += time.perf_counter() - t_w0

        frames_done = observer.cumulative_valid_frames
        if frames_done % CHECKPOINT_EVERY == 0:
            gc.collect()
            ex_frac = observer.cumulative_extra_audit_fraction
            allowed = SPEC_EXTRA_BUDGET + (28.0 / float(frames_done)) + 1e-9
            if ex_frac > allowed:
                budget_violations += 1
            checkpoints.append(
                {
                    'frames_processed': frames_done,
                    'live_rss_mb': _live_rss_mb(),
                    'peak_rss_mb': _peak_rss_mb(),
                    'state_memory_bytes': observer.state_memory_bytes(),
                    'stage2_active_fraction': round(observer.cumulative_stage2_active_fraction, 5),
                    'equivalent_od2_fraction': round(
                        observer.cumulative_equivalent_od2_fraction, 5
                    ),
                    'extra_audit_fraction': round(ex_frac, 6),
                    'extra_budget_compliant': bool(ex_frac <= allowed),
                }
            )
            if frames_done % 250_000 == 0:
                print(
                    f'  [Track A] {frames_done:,} frames | '
                    f'{frames_done / max(wall_elapsed, 1e-9):.0f} frames/s | '
                    f'RSS={checkpoints[-1]["live_rss_mb"]} MB | '
                    f'state={checkpoints[-1]["state_memory_bytes"]} B | '
                    f'extra={ex_frac:.5f}',
                    flush=True,
                )

    xs = np.array([c['frames_processed'] for c in checkpoints[1:]], dtype=np.float64)
    rss_ys = np.array([c['live_rss_mb'] for c in checkpoints[1:]], dtype=np.float64)
    mem_ys = np.array([c['state_memory_bytes'] for c in checkpoints[1:]], dtype=np.float64)
    rss_slope_100k = float(np.polyfit(xs, rss_ys, 1)[0]) * 100_000.0
    mem_slope_100k = float(np.polyfit(xs, mem_ys, 1)[0]) * 100_000.0

    # Single-frame (`chunk = 1`, `step_frame`) latency distribution
    lat_ns = np.empty(N_LATENCY_OBSERVER, dtype=np.int64)
    lat_cursor = 0
    t_lat_w0 = time.perf_counter()
    t_lat_c0 = time.process_time()
    while lat_cursor < N_LATENCY_OBSERVER:
        take = min(SEGMENT_FRAMES, N_LATENCY_OBSERVER - lat_cursor)
        X_raw = _generate_plant_segment(
            n_segs + (lat_cursor // SEGMENT_FRAMES),
            take,
            rng,
            plant['mu0'],
            plant['mu1'],
            plant['chol0'],
            plant['chol1'],
        )
        Z_seg = (X_raw - det.clean_mu) / det.clean_sd
        for i in range(take):
            row = Z_seg[i]
            ns0 = time.perf_counter_ns()
            observer.step_frame(row)
            lat_ns[lat_cursor + i] = time.perf_counter_ns() - ns0
        lat_cursor += take
    lat_cpu_s = time.process_time() - t_lat_c0
    lat_wall_s = time.perf_counter() - t_lat_w0

    return {
        'component': 'StatefulTwoStageCUSUM (Observer-Only)',
        'continuous_1m_run': {
            'frames_processed': N_CONTINUOUS,
            'micro_chunk_frames': MICRO_CHUNK,
            'wall_time_s': round(wall_elapsed, 3),
            'cpu_time_s': round(cpu_elapsed, 3),
            'throughput_frames_per_s': round(float(N_CONTINUOUS) / max(wall_elapsed, 1e-9), 1),
            'total_realtime_flagged_frames': int(total_flagged),
            'total_retrospective_span_updates': int(total_retro_updates),
            'rss_mb_before': rss_before,
            'rss_mb_first_checkpoint': float(checkpoints[0]['live_rss_mb']),
            'rss_mb_last_checkpoint': float(checkpoints[-1]['live_rss_mb']),
            'peak_rss_mb': _peak_rss_mb(),
            'rss_growth_mb_per_100k_frames': round(rss_slope_100k, 4),
            'state_memory_bytes_first': int(checkpoints[0]['state_memory_bytes']),
            'state_memory_bytes_last': int(checkpoints[-1]['state_memory_bytes']),
            'state_memory_growth_bytes_per_100k_frames': round(mem_slope_100k, 2),
            'final_stage2_active_fraction': round(observer.cumulative_stage2_active_fraction, 5),
            'final_equivalent_od2_fraction': round(observer.cumulative_equivalent_od2_fraction, 5),
            'final_extra_audit_fraction': round(observer.cumulative_extra_audit_fraction, 6),
            'spec_extra_audit_budget': SPEC_EXTRA_BUDGET,
            'prefix_budget_violations': int(budget_violations),
            'checkpoints': checkpoints,
        },
        'single_frame_step_latency': {
            **_latency_stats_ms(lat_ns),
            'single_frame_throughput_frames_per_s': round(
                float(N_LATENCY_OBSERVER) / max(lat_wall_s, 1e-9), 1
            ),
            'cpu_time_s': round(lat_cpu_s, 3),
            'wall_time_s': round(lat_wall_s, 3),
        },
    }


# ---------------------------------------------------------------------------
# Track B: Full End-to-End (`NSADStreamingEngine`)
# ---------------------------------------------------------------------------
def run_end_to_end_benchmark(
    plant: Dict[str, object],
    *,
    phase: str = 'full',
    part_dir: Optional[pathlib.Path] = None,
) -> Dict[str, object]:
    import pickle as _pkl

    n_segs = N_CONTINUOUS // SEGMENT_FRAMES
    half_segs = n_segs // 2

    if phase in ('full', 'part1'):
        Z_tr: np.ndarray = plant['Z_tr']
        tr_regs: np.ndarray = plant['tr_regs']
        engine = NSADStreamingEngine(
            plant['g1'],
            plant['ts'],
            plant['sp'],
            wakeup_mode='E_adaptive_allocator',
            extra_silent_audit_budget=SPEC_EXTRA_BUDGET,
            cusum_lookback_X=Z_tr[-64:],
            cusum_lookback_regimes=tr_regs[-64:],
            ring_lookback_X=Z_tr[-512:],
            ring_lookback_regimes=tr_regs[-512:],
            enable_retrospective_v51_triage=False,
        )
        rng = np.random.default_rng(100_001)
        checkpoints: List[Dict[str, object]] = []
        budget_violations = 0
        total_retro_span_updates = 0
        wall_elapsed = 0.0
        cpu_elapsed = 0.0
        gc.collect()
        rss_before = _live_rss_mb()
        seg_range = range(0, half_segs if phase == 'part1' else n_segs)
        mu0, mu1, chol0, chol1 = plant['mu0'], plant['mu1'], plant['chol0'], plant['chol1']
    elif phase == 'part2':
        assert part_dir is not None
        ckpt_file = part_dir / 'e2e_mid_525k.ckpt'
        ctx = _pkl.loads((part_dir / 'e2e_part1_ctx.pkl').read_bytes())
        gc.collect()
        rss_before = _live_rss_mb()
        engine = NSADStreamingEngine.load_checkpoint(ckpt_file)
        rng = np.random.default_rng(100_001)
        rng.bit_generator.state = ctx['rng_state']
        checkpoints = list(ctx['checkpoints'])
        budget_violations = int(ctx['budget_violations'])
        total_retro_span_updates = int(ctx['total_retro_span_updates'])
        wall_elapsed = float(ctx['wall_elapsed'])
        cpu_elapsed = float(ctx['cpu_elapsed'])
        mu0, mu1, chol0, chol1 = ctx['mu0'], ctx['mu1'], ctx['chol0'], ctx['chol1']
        seg_range = range(half_segs, n_segs)
    else:
        raise ValueError(f'Unknown phase {phase!r}')

    for s_idx in seg_range:
        X_raw = _generate_plant_segment(
            s_idx,
            SEGMENT_FRAMES,
            rng,
            mu0,
            mu1,
            chol0,
            chol1,
        )
        t_w0 = time.perf_counter()
        t_c0 = time.process_time()
        for a in range(0, SEGMENT_FRAMES, MICRO_CHUNK):
            res_c = engine.process_chunk(X_raw[a : a + MICRO_CHUNK])
            total_retro_span_updates += len(res_c.retrospective_updates)
        cpu_elapsed += time.process_time() - t_c0
        wall_elapsed += time.perf_counter() - t_w0

        frames_done = engine.cusum.cumulative_valid_frames
        if frames_done % CHECKPOINT_EVERY == 0:
            gc.collect()
            ex_frac = engine.cusum.cumulative_extra_audit_fraction
            allowed = SPEC_EXTRA_BUDGET + (28.0 / float(frames_done)) + 1e-9
            if ex_frac > allowed:
                budget_violations += 1
            checkpoints.append(
                {
                    'frames_processed': frames_done,
                    'live_rss_mb': _live_rss_mb(),
                    'peak_rss_mb': _peak_rss_mb(),
                    'state_memory_bytes': engine.state_memory_bytes(),
                    'stage2_active_fraction': round(
                        engine.cusum.cumulative_stage2_active_fraction, 5
                    ),
                    'equivalent_od2_fraction': round(
                        engine.cusum.cumulative_equivalent_od2_fraction, 5
                    ),
                    'extra_audit_fraction': round(ex_frac, 6),
                    'extra_budget_compliant': bool(ex_frac <= allowed),
                    'realtime_diagnosed_episodes': int(
                        engine.lifecycle_realtime.total_diagnosed_episodes
                    ),
                    'realtime_emitted_notifications': int(
                        engine.lifecycle_realtime.total_emitted_notifications
                    ),
                    'realtime_held_resolved_quietly': int(
                        engine.lifecycle_realtime.total_held_resolved_quietly
                    ),
                }
            )
            if frames_done % 150_000 == 0 or frames_done in (525_000, 1_050_000):
                print(
                    f'  [Track B] {frames_done:,} frames | '
                    f'{frames_done / max(wall_elapsed, 1e-9):.0f} frames/s | '
                    f'RSS={checkpoints[-1]["live_rss_mb"]} MB | '
                    f'state={checkpoints[-1]["state_memory_bytes"]} B | '
                    f'episodes={checkpoints[-1]["realtime_diagnosed_episodes"]}',
                    flush=True,
                )

    if phase == 'part1':
        assert part_dir is not None
        ckpt_file = part_dir / 'e2e_mid_525k.ckpt'
        ckpt_sha = engine.save_checkpoint(ckpt_file, include_fitted_models=True)
        ctx_out = {
            'ckpt_sha256': ckpt_sha,
            'ckpt_frame': engine.cusum.cumulative_valid_frames,
            'ckpt_size_bytes': ckpt_file.stat().st_size,
            'part1_peak_rss_mb': _peak_rss_mb(),
            'rng_state': rng.bit_generator.state,
            'checkpoints': checkpoints,
            'budget_violations': budget_violations,
            'total_retro_span_updates': total_retro_span_updates,
            'wall_elapsed': wall_elapsed,
            'cpu_elapsed': cpu_elapsed,
            'mu0': mu0,
            'mu1': mu1,
            'chol0': chol0,
            'chol1': chol1,
            'Z_tr_tail': plant['Z_tr'][-512:].copy(),
            'tr_regs_tail': plant['tr_regs'][-512:].copy(),
        }
        (part_dir / 'e2e_part1_ctx.pkl').write_bytes(
            _pkl.dumps(ctx_out, protocol=_pkl.HIGHEST_PROTOCOL)
        )
        print(
            f'  [Track B Part 1] Saved mid-stream checkpoint at {ctx_out["ckpt_frame"]:,} frames '
            f'(sha256={ckpt_sha[:16]}, size={ctx_out["ckpt_size_bytes"]:,} B) and exiting OS process.',
            flush=True,
        )
        return {'phase': 'part1', 'ckpt_sha256': ckpt_sha}

    xs = np.array([c['frames_processed'] for c in checkpoints[1:]], dtype=np.float64)
    rss_ys = np.array([c['live_rss_mb'] for c in checkpoints[1:]], dtype=np.float64)
    mem_ys = np.array([c['state_memory_bytes'] for c in checkpoints[1:]], dtype=np.float64)
    rss_slope_100k = float(np.polyfit(xs, rss_ys, 1)[0]) * 100_000.0
    mem_slope_100k = float(np.polyfit(xs, mem_ys, 1)[0]) * 100_000.0
    peak_rss_overall = max(
        _peak_rss_mb(),
        float(ctx['part1_peak_rss_mb']) if phase == 'part2' else 0.0,
    )

    # Single-frame (`step_frame`, `chunk = 1`) End-to-End latency distribution
    lat_rt_ns = np.empty(N_LATENCY_END_TO_END, dtype=np.int64)
    lat_cursor = 0
    t_rt_w0 = time.perf_counter()
    t_rt_c0 = time.process_time()
    while lat_cursor < N_LATENCY_END_TO_END:
        take = min(SEGMENT_FRAMES, N_LATENCY_END_TO_END - lat_cursor)
        X_raw = _generate_plant_segment(
            n_segs + (lat_cursor // SEGMENT_FRAMES),
            take,
            rng,
            mu0,
            mu1,
            chol0,
            chol1,
        )
        for i in range(take):
            row = X_raw[i]
            ns0 = time.perf_counter_ns()
            engine.step_frame(row)
            lat_rt_ns[lat_cursor + i] = time.perf_counter_ns() - ns0
        lat_cursor += take
    rt_cpu_s = time.process_time() - t_rt_c0
    rt_wall_s = time.perf_counter() - t_rt_w0

    # Also measure single-frame latency with optional Dual Retrospective-V5.1 Triage enabled
    g1_m, ts_m, sp_m = engine._raw_models
    z_tail = ctx['Z_tr_tail'] if phase == 'part2' else plant['Z_tr'][-512:]
    r_tail = ctx['tr_regs_tail'] if phase == 'part2' else plant['tr_regs'][-512:]
    dual_engine = NSADStreamingEngine(
        g1_m,
        ts_m,
        sp_m,
        wakeup_mode='E_adaptive_allocator',
        extra_silent_audit_budget=SPEC_EXTRA_BUDGET,
        cusum_lookback_X=z_tail[-64:],
        cusum_lookback_regimes=r_tail[-64:],
        ring_lookback_X=z_tail,
        ring_lookback_regimes=r_tail,
        enable_retrospective_v51_triage=True,
    )
    rng_dual = np.random.default_rng(300_003)
    lat_dual_ns = np.empty(N_LATENCY_END_TO_END, dtype=np.int64)
    lat_cursor = 0
    t_dw0 = time.perf_counter()
    t_dc0 = time.process_time()
    while lat_cursor < N_LATENCY_END_TO_END:
        take = min(SEGMENT_FRAMES, N_LATENCY_END_TO_END - lat_cursor)
        X_raw = _generate_plant_segment(
            lat_cursor // SEGMENT_FRAMES,
            take,
            rng_dual,
            mu0,
            mu1,
            chol0,
            chol1,
        )
        for i in range(take):
            row = X_raw[i]
            ns0 = time.perf_counter_ns()
            dual_engine.step_frame(row)
            lat_dual_ns[lat_cursor + i] = time.perf_counter_ns() - ns0
        lat_cursor += take
    dual_cpu_s = time.process_time() - t_dc0
    dual_wall_s = time.perf_counter() - t_dw0

    return {
        'component': 'NSADStreamingEngine (Full End-to-End: Gate 1 + Gate 2 + Past Re-Analysis + Spatial Diagnosis + Notification Lifecycle)',
        'continuous_1m_run': {
            'frames_processed': N_CONTINUOUS,
            'micro_chunk_frames': MICRO_CHUNK,
            'mid_run_os_process_restart_verified': bool(phase == 'part2'),
            'mid_run_checkpoint_frame': int(ctx['ckpt_frame']) if phase == 'part2' else None,
            'mid_run_checkpoint_sha256': str(ctx['ckpt_sha256']) if phase == 'part2' else None,
            'mid_run_checkpoint_size_bytes': int(ctx['ckpt_size_bytes']) if phase == 'part2' else None,
            'wall_time_s': round(wall_elapsed, 3),
            'cpu_time_s': round(cpu_elapsed, 3),
            'throughput_frames_per_s': round(float(N_CONTINUOUS) / max(wall_elapsed, 1e-9), 1),
            'total_retrospective_span_updates': int(total_retro_span_updates),
            'rss_mb_before': rss_before,
            'rss_mb_first_checkpoint': float(checkpoints[0]['live_rss_mb']),
            'rss_mb_last_checkpoint': float(checkpoints[-1]['live_rss_mb']),
            'peak_rss_mb': round(peak_rss_overall, 2),
            'rss_growth_mb_per_100k_frames': round(rss_slope_100k, 4),
            'state_memory_bytes_first': int(checkpoints[0]['state_memory_bytes']),
            'state_memory_bytes_last': int(checkpoints[-1]['state_memory_bytes']),
            'state_memory_growth_bytes_per_100k_frames': round(mem_slope_100k, 2),
            'state_memory_breakdown_bytes': {
                'gate1_state': engine.gate1.state_memory_bytes(),
                'cusum_state': engine.cusum.state_memory_bytes(),
                'lifecycle_realtime_state': engine.lifecycle_realtime.state_memory_bytes(),
                'total_dynamic_state': engine.state_memory_bytes(),
            },
            'final_stage2_active_fraction': round(
                engine.cusum.cumulative_stage2_active_fraction, 5
            ),
            'final_equivalent_od2_fraction': round(
                engine.cusum.cumulative_equivalent_od2_fraction, 5
            ),
            'final_extra_audit_fraction': round(
                engine.cusum.cumulative_extra_audit_fraction, 6
            ),
            'spec_extra_audit_budget': SPEC_EXTRA_BUDGET,
            'prefix_budget_violations': int(budget_violations),
            'operational_status_counts': dict(engine.op_counts),
            'total_diagnosed_episodes_1m': int(checkpoints[-1]['realtime_diagnosed_episodes']),
            'total_emitted_notifications_1m': int(
                checkpoints[-1]['realtime_emitted_notifications']
            ),
            'total_held_resolved_quietly_1m': int(
                checkpoints[-1]['realtime_held_resolved_quietly']
            ),
            'checkpoints': checkpoints,
        },
        'single_frame_step_latency_end_to_end': {
            **_latency_stats_ms(lat_rt_ns),
            'single_frame_throughput_frames_per_s': round(
                float(N_LATENCY_END_TO_END) / max(rt_wall_s, 1e-9), 1
            ),
            'cpu_time_s': round(rt_cpu_s, 3),
            'wall_time_s': round(rt_wall_s, 3),
        },
        'single_frame_step_latency_with_dual_retrospective_triage': {
            **_latency_stats_ms(lat_dual_ns),
            'single_frame_throughput_frames_per_s': round(
                float(N_LATENCY_END_TO_END) / max(dual_wall_s, 1e-9), 1
            ),
            'cpu_time_s': round(dual_cpu_s, 3),
            'wall_time_s': round(dual_wall_s, 3),
        },
    }


# ---------------------------------------------------------------------------
# Track C: Direct Notification & Observation Equivalence vs Frozen V5.1 Batch
# ---------------------------------------------------------------------------
def run_notification_equivalence_check(plant: Dict[str, object]) -> Dict[str, object]:
    g1 = plant['g1']
    det = g1.det
    ts: TwoStageOrthoCUSUM = plant['ts']
    sp: SpatialMomentDiagnosis = plant['sp']
    Z_tr: np.ndarray = plant['Z_tr']
    tr_regs: np.ndarray = plant['tr_regs']

    rng = np.random.default_rng(777_777)
    segs = [
        _generate_plant_segment(
            j,
            SEGMENT_FRAMES if j < 10 else 3,
            rng,
            plant['mu0'],
            plant['mu1'],
            plant['chol0'],
            plant['chol1'],
        )
        for j in range(11)
    ]
    X_val = np.vstack(segs)
    assert len(X_val) == N_EQUIVALENCE_STREAM

    b_g1 = g1.predict(X_val)
    ep_in = dict(b_g1)
    ep_in['thresholds_per_regime'] = det.thresholds_per_regime
    Z_val = (X_val - det.clean_mu) / det.clean_sd
    b_cu = ts.score_series(
        Z_val,
        regimes=b_g1['regimes'],
        lookback_prefix=Z_tr[-64:],
        lookback_regimes=tr_regs[-64:],
        unknown_mask=b_g1['unknown_mask'],
        nonfire_exclude_mask=(b_g1['binary'] > 0),
        extra_silent_audit_budget=SPEC_EXTRA_BUDGET,
    )

    b_cu_rt = dataclasses.replace(b_cu, flagged=b_cu.realtime_flagged, ratio=b_cu.realtime_ratio)
    b_rt_recs = diagnose_episodes(
        Z_val, ep_in, sp, b_cu_rt, lookback_X=Z_tr[-512:], lookback_regimes=tr_regs[-512:]
    )
    b_rt_life = simulate_episode_management(
        b_rt_recs,
        ep_in,
        X_std=Z_val,
        spatial_diag=sp,
        policy_mode='online_causal',
        lookback_X=Z_tr[-512:],
        lookback_regimes=tr_regs[-512:],
    )

    b_ret_recs = diagnose_episodes(
        Z_val, ep_in, sp, b_cu, lookback_X=Z_tr[-512:], lookback_regimes=tr_regs[-512:]
    )
    b_ret_life = simulate_episode_management(
        b_ret_recs,
        ep_in,
        X_std=Z_val,
        spatial_diag=sp,
        policy_mode='online_causal',
        lookback_X=Z_tr[-512:],
        lookback_regimes=tr_regs[-512:],
    )

    eng = NSADStreamingEngine(
        g1,
        ts,
        sp,
        wakeup_mode='E_adaptive_allocator',
        extra_silent_audit_budget=SPEC_EXTRA_BUDGET,
        cusum_lookback_X=Z_tr[-64:],
        cusum_lookback_regimes=tr_regs[-64:],
        ring_lookback_X=Z_tr[-512:],
        ring_lookback_regimes=tr_regs[-512:],
        enable_retrospective_v51_triage=True,
    )
    r_split = np.random.default_rng(4242)
    pos = 0
    ckpt_cut = 12_503
    ckpt_done = False
    chunks = []
    fd, ckpt_path = tempfile.mkstemp(suffix='.ckpt')
    os.close(fd)
    try:
        while pos < len(X_val):
            step = int(r_split.integers(1, 73))
            nxt = min(len(X_val), pos + step)
            if not ckpt_done and pos < ckpt_cut < nxt:
                chunks.append(eng.process_chunk(X_val[pos:ckpt_cut]))
                eng.save_checkpoint(ckpt_path, include_fitted_models=True)
                eng = NSADStreamingEngine.load_checkpoint(ckpt_path)
                ckpt_done = True
                chunks.append(eng.process_chunk(X_val[ckpt_cut:nxt]))
            else:
                chunks.append(eng.process_chunk(X_val[pos:nxt]))
            pos = nxt
        fl = eng.flush()
    finally:
        if os.path.exists(ckpt_path):
            os.remove(ckpt_path)

    s_g1_sc = np.concatenate([c.gate1_score for c in chunks])
    s_g1_bin = np.concatenate([c.gate1_binary for c in chunks])
    s_g1_unk = np.concatenate([c.gate1_unknown_mask for c in chunks])
    s_rt_rat = np.concatenate([c.realtime_ratio for c in chunks])
    s_rt_flg = np.concatenate([c.realtime_flagged for c in chunks])

    s_rt_decs = [d for c in chunks for d in c.lifecycle_decisions] + fl['realtime_decisions']
    s_ret_decs = [
        d for c in chunks for d in c.retrospective_v51_decisions
    ] + fl['retrospective_v51_decisions']

    def _dec_tuples(decs):
        return [
            (
                int(d.start_frame),
                int(d.end_frame),
                str(d.primary_mechanism),
                str(d.action),
                bool(d.emits_notification),
                None if d.notification_frame is None else int(d.notification_frame),
            )
            for d in decs
        ]

    rt_dec_mismatches = sum(
        1 for a, b in zip(_dec_tuples(s_rt_decs), _dec_tuples(b_rt_life['decisions'])) if a != b
    ) + abs(len(s_rt_decs) - len(b_rt_life['decisions']))
    ret_dec_mismatches = sum(
        1 for a, b in zip(_dec_tuples(s_ret_decs), _dec_tuples(b_ret_life['decisions'])) if a != b
    ) + abs(len(s_ret_decs) - len(b_ret_life['decisions']))

    res = {
        'validation_frames': N_EQUIVALENCE_STREAM,
        'checkpoint_reload_performed_at_frame': ckpt_cut,
        'gate1_score_max_abs_diff': float(np.max(np.abs(s_g1_sc - b_g1['score']))),
        'gate1_binary_frame_mismatches': int(np.sum(s_g1_bin != b_g1['binary'])),
        'gate1_unknown_frame_mismatches': int(np.sum(s_g1_unk != b_g1['unknown_mask'])),
        'realtime_ratio_max_abs_diff': float(np.max(np.abs(s_rt_rat - b_cu.realtime_ratio))),
        'realtime_flagged_frame_mismatches': int(np.sum(s_rt_flg != b_cu.realtime_flagged)),
        'n_realtime_episodes': len(s_rt_decs),
        'n_realtime_notifications': sum(1 for d in s_rt_decs if d.emits_notification),
        'realtime_lifecycle_decision_mismatches': int(rt_dec_mismatches),
        'n_retrospective_v51_episodes': len(s_ret_decs),
        'n_retrospective_v51_notifications': sum(1 for d in s_ret_decs if d.emits_notification),
        'retrospective_v51_lifecycle_decision_mismatches': int(ret_dec_mismatches),
    }

    assert res['gate1_binary_frame_mismatches'] == 0
    assert res['gate1_unknown_frame_mismatches'] == 0
    assert res['realtime_flagged_frame_mismatches'] == 0
    assert res['realtime_lifecycle_decision_mismatches'] == 0
    assert res['retrospective_v51_lifecycle_decision_mismatches'] == 0
    return res


def main() -> Dict[str, object]:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--track',
        choices=('observer', 'e2e', 'e2e_part1', 'e2e_part2', 'equivalence', 'aggregate', 'all'),
        default='all',
    )
    parser.add_argument('--part-dir', default='/tmp/v52_bench_parts')
    args = parser.parse_args()

    v51_digest = _assert_v51_pin()
    part_dir = pathlib.Path(args.part_dir)
    part_dir.mkdir(parents=True, exist_ok=True)

    if args.track == 'aggregate':
        obs_res = json.loads((part_dir / 'observer.json').read_text())
        e2e_res = json.loads((part_dir / 'e2e.json').read_text())
        eq_res = json.loads((part_dir / 'equivalence.json').read_text())
        meta = json.loads((part_dir / 'meta.json').read_text())
        report = {
            'benchmark_version': 'nsad_v5.2_million_frame_operational_proof',
            'pinned_v51_ortho_cusum_sha256': v51_digest,
            'isolated_os_process_per_track': True,
            'feature_dim': D,
            'n_train_frames': N_TRAIN,
            'n_continuous_frames_per_track': N_CONTINUOUS,
            'plant_fit_wall_s': meta['plant_fit_wall_s'],
            'observer_only': obs_res,
            'end_to_end': e2e_res,
            'batch_v51_equivalence': eq_res,
        }
        OUT_JSON.write_text(json.dumps(report, indent=2))
        print(f'[V5.2 Benchmark] Aggregated report written to {OUT_JSON}', flush=True)
        return report

    if args.track == 'e2e_part2':
        print(
            '[V5.2 Benchmark] Restoring Track B from mid-run 525,000-frame checkpoint in fresh OS process...',
            flush=True,
        )
        e2e_res = run_end_to_end_benchmark({}, phase='part2', part_dir=part_dir)
        (part_dir / 'e2e.json').write_text(json.dumps(e2e_res, indent=2))
        print(
            f'[V5.2 Benchmark] Track B complete (1,050,000 frames across OS restart): '
            f'{e2e_res["continuous_1m_run"]["throughput_frames_per_s"]} frames/s, '
            f'peak_rss={e2e_res["continuous_1m_run"]["peak_rss_mb"]} MB, '
            f'1-frame p50={e2e_res["single_frame_step_latency_end_to_end"]["p50_us"]} us, '
            f'p99={e2e_res["single_frame_step_latency_end_to_end"]["p99_us"]} us.',
            flush=True,
        )
        return {}

    t0 = time.perf_counter()
    print(f'[V5.2 Benchmark] Fitting 38D 2-regime plant (N_TRAIN={N_TRAIN})...', flush=True)
    plant = _build_38d_two_regime_plant()
    print(f'[V5.2 Benchmark] Plant fitted in {plant["fit_wall_s"]}s.', flush=True)
    (part_dir / 'meta.json').write_text(json.dumps({'plant_fit_wall_s': plant['fit_wall_s']}))

    if args.track in ('observer', 'all'):
        print('[V5.2 Benchmark] Running Track A (Observer-Only 1,050,000 frames)...', flush=True)
        obs_res = run_observer_only_benchmark(plant)
        (part_dir / 'observer.json').write_text(json.dumps(obs_res, indent=2))
        print(
            f'[V5.2 Benchmark] Track A complete: '
            f'{obs_res["continuous_1m_run"]["throughput_frames_per_s"]} frames/s, '
            f'peak_rss={obs_res["continuous_1m_run"]["peak_rss_mb"]} MB, '
            f'1-frame p50={obs_res["single_frame_step_latency"]["p50_us"]} us, '
            f'p99={obs_res["single_frame_step_latency"]["p99_us"]} us.',
            flush=True,
        )

    if args.track == 'e2e_part1':
        print('[V5.2 Benchmark] Running Track B Part 1 (0 .. 525,000 frames)...', flush=True)
        run_end_to_end_benchmark(plant, phase='part1', part_dir=part_dir)
        return {}

    if args.track in ('e2e', 'all'):
        print('[V5.2 Benchmark] Running Track B (End-to-End 1,050,000 frames)...', flush=True)
        e2e_res = run_end_to_end_benchmark(plant, phase='full', part_dir=part_dir)
        (part_dir / 'e2e.json').write_text(json.dumps(e2e_res, indent=2))
        print(
            f'[V5.2 Benchmark] Track B complete: '
            f'{e2e_res["continuous_1m_run"]["throughput_frames_per_s"]} frames/s, '
            f'peak_rss={e2e_res["continuous_1m_run"]["peak_rss_mb"]} MB, '
            f'1-frame p50={e2e_res["single_frame_step_latency_end_to_end"]["p50_us"]} us, '
            f'p99={e2e_res["single_frame_step_latency_end_to_end"]["p99_us"]} us.',
            flush=True,
        )

    if args.track in ('equivalence', 'all'):
        print(
            '[V5.2 Benchmark] Running Track C (Notification Equivalence + Mid-Stream Checkpoint)...',
            flush=True,
        )
        eq_res = run_notification_equivalence_check(plant)
        (part_dir / 'equivalence.json').write_text(json.dumps(eq_res, indent=2))
        print(
            f'[V5.2 Benchmark] Track C complete: 0 mismatches across {eq_res["validation_frames"]} frames '
            f'({eq_res["n_realtime_episodes"]} real-time episodes, '
            f'{eq_res["n_realtime_notifications"]} notifications).',
            flush=True,
        )

    if args.track == 'all':
        report = {
            'benchmark_version': 'nsad_v5.2_million_frame_operational_proof',
            'pinned_v51_ortho_cusum_sha256': v51_digest,
            'isolated_os_process_per_track': False,
            'feature_dim': D,
            'n_train_frames': N_TRAIN,
            'n_continuous_frames_per_track': N_CONTINUOUS,
            'plant_fit_wall_s': plant['fit_wall_s'],
            'total_benchmark_wall_s': round(time.perf_counter() - t0, 2),
            'observer_only': obs_res,
            'end_to_end': e2e_res,
            'batch_v51_equivalence': eq_res,
        }
        OUT_JSON.write_text(json.dumps(report, indent=2))
        print(f'[V5.2 Benchmark] Saved report to {OUT_JSON}', flush=True)
        return report
    return {}


if __name__ == '__main__':
    main()
