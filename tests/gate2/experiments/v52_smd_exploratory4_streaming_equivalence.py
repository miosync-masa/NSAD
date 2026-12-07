"""NSAD V5.2 — Real-Data Stateful Streaming Equivalence on Exploratory-4 SMD Machines.

STRICT DATA GOVERNANCE:
  Hard-locked exclusively to the 4 exploratory SMD machines:
    `machine-1-4`, `machine-2-3`, `machine-2-8`, `machine-3-4` (`94,786` test frames total).
  Any attempt to pass or load any of the 24 confirmation machines raises a
  `RuntimeError` before any file is opened.

For each of the 4 exploratory machines, verifies exact equivalence between:
  - **Frozen V5.1 Batch Baseline**:
    `BlockNSAD.predict` + `TwoStageOrthoCUSUM.score_series` + `diagnose_episodes`
    + `simulate_episode_management(policy_mode='online_causal')`
  - **V5.2 Full Stateful Streaming (`NSADStreamingEngine`)**:
    1. Fixed non-16-aligned chunks (`chunk = 19`)
    2. Random chunks (`1 .. 61`) + `1`-frame-at-a-time slices across active
       labeled anomaly onset + Mid-Anomaly Checkpoint Save & Restore (`save_checkpoint`
       -> destroy engine -> `load_checkpoint` -> continue stream).

Writes `v52_smd_exploratory4_streaming_equivalence.json` next to this script.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import pathlib
import sys
import tempfile
import time
from typing import Dict, List, Tuple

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
    TwoStageOrthoCUSUM,
    diagnose_episodes,
    simulate_episode_management,
)
from lambda3_detector.gate2.power import independent_episodes  # noqa: E402
from tests.smd import smd_datasets as data  # noqa: E402
from tests.smd.phase2a.block_nsad import BlockNSAD  # noqa: E402

ALLOWED_EXPLORATORY_SMD_MACHINES = frozenset(
    {'machine-1-4', 'machine-2-3', 'machine-2-8', 'machine-3-4'}
)
EXPLORATORY_ORDER = ('machine-1-4', 'machine-2-3', 'machine-2-8', 'machine-3-4')

OUT_JSON = (
    pathlib.Path(__file__).resolve().parent
    / 'v52_smd_exploratory4_streaming_equivalence.json'
)
ORTHO_MOD = REPO_ROOT / 'lambda3_detector' / 'gate2' / 'ortho_cusum.py'
PINNED_V51_DIGEST = '73502639a52be83b'

W_SHORT = 32
MIN_REF_WINDOWS = 30
Z_THRESHOLD = 4.0
RING_SADDLE = 2
CUSUM_BLOCK_LEN = 2000
SPEC_EXTRA_BUDGET = 0.02


def _assert_v51_pin() -> str:
    dg = hashlib.sha256(ORTHO_MOD.read_bytes()).hexdigest()
    if dg[:16] != PINNED_V51_DIGEST:
        raise RuntimeError(
            f'ortho_cusum.py digest {dg[:16]} != pinned V5.1 digest {PINNED_V51_DIGEST}'
        )
    return dg


def _guard_exploratory_only(machine: str) -> None:
    if machine not in ALLOWED_EXPLORATORY_SMD_MACHINES:
        raise RuntimeError(
            f'GOVERNANCE BLOCK: {machine!r} is NOT in ALLOWED_EXPLORATORY_SMD_MACHINES '
            f'{sorted(ALLOWED_EXPLORATORY_SMD_MACHINES)}. Refusing to touch confirmation data.'
        )


def _captured(ep: Tuple[int, int], mask: np.ndarray) -> bool:
    a, b = ep
    return bool(np.any(mask[a : b + 1]))


def _decision_tuples(decisions) -> List[Tuple[object, ...]]:
    return [
        (
            int(d.start_frame),
            int(d.end_frame),
            str(d.primary_mechanism),
            str(d.action),
            bool(d.emits_notification),
            None if d.notification_frame is None else int(d.notification_frame),
        )
        for d in decisions
    ]


def evaluate_exploratory_machine(machine: str) -> Dict[str, object]:
    _guard_exploratory_only(machine)

    tr = data.load_train(machine)
    te = data.load_test(machine)
    lab = np.asarray(data.load_labels(machine), dtype=float)
    lab_eps, _ = independent_episodes(lab, gap_tolerance=0)
    n_test, d = te.shape
    w_long = max(64, 2 * d)

    # 1. Fit Frozen Gate 1 (`BlockNSAD`) + Frozen V5.1 Gate 2 on `train`
    t0 = time.perf_counter()
    g1 = BlockNSAD().fit_blocks([tr], lookback_train=tr)
    det = g1.det
    t_g1_fit = time.perf_counter() - t0

    t0 = time.perf_counter()
    pred = g1.predict(te)
    t_g1_batch_pred = time.perf_counter() - t0

    Ztr_g1 = (tr - det.clean_mu) / det.clean_sd
    tr_reg = det.gmm.predict(Ztr_g1).astype(np.int32)

    dead = tr.std(axis=0) <= 1e-8
    safe_sd = np.where(dead, 1.0, det.clean_sd)
    Ztr = (tr - det.clean_mu) / safe_sd
    Zte = (te - det.clean_mu) / safe_sd

    covs = det.gmm.covariances_.copy()
    if np.any(dead):
        fix = np.where(dead, det.clean_sd / safe_sd, 1.0)
        covs = covs * (fix[None, :, None] * fix[None, None, :])
    moments = RegimeMoments.from_means_covs(
        det.gmm.means_ * np.where(dead, det.clean_sd / safe_sd, 1.0)[None, :],
        covs,
        det.gmm.weights_,
        reg_lambda=1e-3,
    )

    tb = [Ztr[b : b + CUSUM_BLOCK_LEN] for b in range(0, len(Ztr), CUSUM_BLOCK_LEN)]
    rb = [tr_reg[b : b + CUSUM_BLOCK_LEN] for b in range(0, len(tr_reg), CUSUM_BLOCK_LEN)]
    ts = TwoStageOrthoCUSUM().fit(tb, moments=moments, reference_regimes=rb)
    sp = SpatialMomentDiagnosis(
        moments=moments,
        min_reference_windows=MIN_REF_WINDOWS,
        z_threshold=Z_THRESHOLD,
        estimator_mode='E_regime_ring_multiresolution',
        base_window_size=W_SHORT,
        long_window_size=w_long,
        ring_saddle_frames=RING_SADDLE,
    ).fit([Ztr], reference_regimes=[tr_reg])

    # 2. Frozen V5.1 Batch Oracle
    t0 = time.perf_counter()
    b_cu = ts.score_series(
        Zte,
        regimes=np.asarray(pred['regimes'], dtype=np.int32),
        lookback_prefix=Ztr[-64:],
        lookback_regimes=tr_reg[-64:],
        unknown_mask=np.asarray(pred['unknown_mask'], dtype=bool),
        nonfire_exclude_mask=(np.asarray(pred['binary'], dtype=int) > 0),
        wakeup_mode='E_adaptive_allocator',
        extra_silent_audit_budget=SPEC_EXTRA_BUDGET,
    )
    ep_in = dict(pred)
    ep_in['thresholds_per_regime'] = det.thresholds_per_regime

    b_cu_rt = dataclasses.replace(
        b_cu, flagged=b_cu.realtime_flagged, ratio=b_cu.realtime_ratio
    )
    b_rt_recs = diagnose_episodes(
        Zte, ep_in, sp, b_cu_rt, lookback_X=Ztr[-512:], lookback_regimes=tr_reg[-512:]
    )
    b_rt_life = simulate_episode_management(
        b_rt_recs,
        ep_in,
        X_std=Zte,
        spatial_diag=sp,
        policy_mode='online_causal',
        lookback_X=Ztr[-512:],
        lookback_regimes=tr_reg[-512:],
    )

    b_ret_recs = diagnose_episodes(
        Zte, ep_in, sp, b_cu, lookback_X=Ztr[-512:], lookback_regimes=tr_reg[-512:]
    )
    b_ret_life = simulate_episode_management(
        b_ret_recs,
        ep_in,
        X_std=Zte,
        spatial_diag=sp,
        policy_mode='online_causal',
        lookback_X=Ztr[-512:],
        lookback_regimes=tr_reg[-512:],
    )
    t_g2_batch = time.perf_counter() - t0

    b_rt_tuples = _decision_tuples(b_rt_life['decisions'])
    b_ret_tuples = _decision_tuples(b_ret_life['decisions'])

    # Mid-anomaly checkpoint frame (right inside the first labeled anomaly episode!)
    if lab_eps:
        ep0_a, ep0_b = lab_eps[0]
        ckpt_cut = (ep0_a + ep0_b) // 2
        one_frame_zone = (max(0, ep0_a - 8), min(n_test, ep0_a + 24))
    else:
        ckpt_cut = n_test // 2
        one_frame_zone = (100, 132)

    schedules: Dict[str, Dict[str, object]] = {}

    for sched_name in ('fixed_chunk_19', 'random_1frame_and_mid_anomaly_checkpoint'):
        eng = NSADStreamingEngine(
            g1,
            ts,
            sp,
            wakeup_mode='E_adaptive_allocator',
            extra_silent_audit_budget=SPEC_EXTRA_BUDGET,
            gate2_mu=det.clean_mu,
            gate2_sd=safe_sd,
            cusum_lookback_X=Ztr[-64:],
            cusum_lookback_regimes=tr_reg[-64:],
            ring_lookback_X=Ztr[-512:],
            ring_lookback_regimes=tr_reg[-512:],
            enable_retrospective_v51_triage=True,
        )

        splits: List[Tuple[int, int]] = []
        if sched_name == 'fixed_chunk_19':
            splits = [(i, min(n_test, i + 19)) for i in range(0, n_test, 19)]
        else:
            rng_s = np.random.default_rng(abs(hash(machine)) % (2**31 - 1))
            pos = 0
            z_lo, z_hi = one_frame_zone
            while pos < n_test:
                if z_lo <= pos < z_hi:
                    nxt = pos + 1  # explicit 1-frame-at-a-time stepping across anomaly onset!
                else:
                    nxt = min(n_test, pos + int(rng_s.integers(1, 62)))
                    if pos < z_lo < nxt:
                        nxt = z_lo
                splits.append((pos, nxt))
                pos = nxt

        chunks = []
        ckpt_reloaded = False
        fd, ckpt_path = tempfile.mkstemp(suffix='.ckpt')
        os.close(fd)
        t_sw0 = time.perf_counter()
        t_sc0 = time.process_time()
        try:
            for a, b in splits:
                if (
                    sched_name == 'random_1frame_and_mid_anomaly_checkpoint'
                    and (not ckpt_reloaded)
                    and a < ckpt_cut <= b
                ):
                    chunks.append(eng.process_chunk(te[a:ckpt_cut]))
                    eng.save_checkpoint(ckpt_path, include_fitted_models=True)
                    del eng
                    eng = NSADStreamingEngine.load_checkpoint(ckpt_path)
                    ckpt_reloaded = True
                    if ckpt_cut < b:
                        chunks.append(eng.process_chunk(te[ckpt_cut:b]))
                else:
                    chunks.append(eng.process_chunk(te[a:b]))
            fl = eng.flush()
        finally:
            if os.path.exists(ckpt_path):
                os.remove(ckpt_path)
        s_cpu = time.process_time() - t_sc0
        s_wall = time.perf_counter() - t_sw0

        s_g1_sc = np.concatenate([c.gate1_score for c in chunks])
        s_g1_bin = np.concatenate([c.gate1_binary for c in chunks])
        s_g1_unk = np.concatenate([c.gate1_unknown_mask for c in chunks])
        s_rt_rat = np.concatenate([c.realtime_ratio for c in chunks])
        s_rt_flg = np.concatenate([c.realtime_flagged for c in chunks])

        s_rt_decs = [d for c in chunks for d in c.lifecycle_decisions] + fl['realtime_decisions']
        s_ret_decs = [
            d for c in chunks for d in c.retrospective_v51_decisions
        ] + fl['retrospective_v51_decisions']

        s_rt_tuples = _decision_tuples(s_rt_decs)
        s_ret_tuples = _decision_tuples(s_ret_decs)

        rt_dec_bad = sum(1 for x, y in zip(s_rt_tuples, b_rt_tuples) if x != y) + abs(
            len(s_rt_tuples) - len(b_rt_tuples)
        )
        ret_dec_bad = sum(1 for x, y in zip(s_ret_tuples, b_ret_tuples) if x != y) + abs(
            len(s_ret_tuples) - len(b_ret_tuples)
        )

        combined_rt_alarm = (s_g1_bin > 0) | s_g1_unk | s_rt_flg
        batch_rt_alarm = (
            (np.asarray(pred['binary'], dtype=int) > 0)
            | np.asarray(pred['unknown_mask'], dtype=bool)
            | np.asarray(b_cu.realtime_flagged, dtype=bool)
        )

        sched_info = {
            'n_chunks': len(splits),
            'checkpoint_reloaded_mid_anomaly': bool(ckpt_reloaded),
            'checkpoint_frame': int(ckpt_cut) if ckpt_reloaded else None,
            'wall_time_s': round(s_wall, 3),
            'cpu_time_s': round(s_cpu, 3),
            'throughput_frames_per_s': round(float(n_test) / max(s_wall, 1e-9), 1),
            'state_memory_bytes': eng.state_memory_bytes(),
            'gate1_score_max_abs_diff': float(np.max(np.abs(s_g1_sc - pred['score']))),
            'gate1_binary_mismatches': int(np.sum(s_g1_bin != pred['binary'])),
            'gate1_unknown_mismatches': int(np.sum(s_g1_unk != pred['unknown_mask'])),
            'realtime_ratio_max_abs_diff': float(np.max(np.abs(s_rt_rat - b_cu.realtime_ratio))),
            'realtime_flagged_mismatches': int(np.sum(s_rt_flg != b_cu.realtime_flagged)),
            'realtime_lifecycle_decision_mismatches': int(rt_dec_bad),
            'retrospective_v51_lifecycle_decision_mismatches': int(ret_dec_bad),
            'stage2_active_fraction_diff': abs(
                eng.cusum.cumulative_stage2_active_fraction - b_cu.stage2_active_fraction
            ),
            'extra_audit_fraction_diff': abs(
                eng.cusum.cumulative_extra_audit_fraction
                - float(b_cu.extra_audit_evaluated_mask.mean())
            ),
            'labeled_episode_capture_stream_realtime': sum(
                1 for e in lab_eps if _captured(e, combined_rt_alarm)
            ),
            'labeled_episode_capture_batch_realtime': sum(
                1 for e in lab_eps if _captured(e, batch_rt_alarm)
            ),
        }
        assert sched_info['gate1_binary_mismatches'] == 0, (machine, sched_name)
        assert sched_info['gate1_unknown_mismatches'] == 0, (machine, sched_name)
        assert sched_info['realtime_flagged_mismatches'] == 0, (machine, sched_name)
        assert sched_info['realtime_lifecycle_decision_mismatches'] == 0, (machine, sched_name)
        assert sched_info['retrospective_v51_lifecycle_decision_mismatches'] == 0, (
            machine,
            sched_name,
        )
        schedules[sched_name] = sched_info

    return {
        'machine': machine,
        'n_train': int(len(tr)),
        'n_test': int(n_test),
        'n_features': int(d),
        'n_dead_features': int(np.sum(dead)),
        'K_selected': int(det.K_eff),
        'n_labeled_episodes': len(lab_eps),
        'batch_v51_summary': {
            'gate1_fit_s': round(t_g1_fit, 3),
            'gate1_batch_predict_s': round(t_g1_batch_pred, 3),
            'gate2_and_triage_batch_s': round(t_g2_batch, 3),
            'stage2_active_fraction': round(b_cu.stage2_active_fraction, 5),
            'equivalent_od2_fraction': round(b_cu.equivalent_od2_compute_fraction, 5),
            'extra_audit_fraction': round(float(b_cu.extra_audit_evaluated_mask.mean()), 6),
            'n_realtime_episodes': len(b_rt_tuples),
            'n_realtime_emitted_notifications': int(b_rt_life['n_emitted_notifications']),
            'n_retrospective_v51_episodes': len(b_ret_tuples),
            'n_retrospective_v51_emitted_notifications': int(
                b_ret_life['n_emitted_notifications']
            ),
        },
        'streaming_v52_schedules': schedules,
    }


def main() -> Dict[str, object]:
    v51_digest = _assert_v51_pin()
    t0 = time.perf_counter()
    shard_dir = pathlib.Path('/tmp/v52_smd_exp4_shards')
    shard_dir.mkdir(parents=True, exist_ok=True)

    cli_args = sys.argv[1:]
    if cli_args == ['--aggregate']:
        per_machine = [
            json.loads((shard_dir / f'{m}.json').read_text()) for m in EXPLORATORY_ORDER
        ]
    else:
        targets = tuple(cli_args) if cli_args else EXPLORATORY_ORDER
        for m in targets:
            _guard_exploratory_only(m)
        per_machine = []
        for m in targets:
            print(f'[V5.2 SMD Exploratory-4] Evaluating {m}...', flush=True)
            row = evaluate_exploratory_machine(m)
            (shard_dir / f'{m}.json').write_text(json.dumps(row, indent=2))
            per_machine.append(row)
            fx = row['streaming_v52_schedules']['fixed_chunk_19']
            print(
                f'  -> {m} ({row["n_test"]} frames): 0 mismatches, '
                f'streaming {fx["wall_time_s"]}s ({fx["throughput_frames_per_s"]} frames/s) vs '
                f'batch Gate1+Gate2 {round(row["batch_v51_summary"]["gate1_batch_predict_s"] + row["batch_v51_summary"]["gate2_and_triage_batch_s"], 2)}s.',
                flush=True,
            )
        if set(targets) != set(EXPLORATORY_ORDER):
            return {'shard_completed': list(targets)}

    total_frames = sum(int(r['n_test']) for r in per_machine)
    total_mismatches = 0
    for row in per_machine:
        for sc in row['streaming_v52_schedules'].values():
            total_mismatches += (
                sc['gate1_binary_mismatches']
                + sc['gate1_unknown_mismatches']
                + sc['realtime_flagged_mismatches']
                + sc['realtime_lifecycle_decision_mismatches']
                + sc['retrospective_v51_lifecycle_decision_mismatches']
            )

    out = {
        'verification_version': 'nsad_v5.2_smd_exploratory4_streaming_equivalence',
        'governance_lock': sorted(ALLOWED_EXPLORATORY_SMD_MACHINES),
        'confirmation_24_machines_touched': False,
        'pinned_v51_ortho_cusum_sha256': v51_digest,
        'total_exploratory_test_frames': int(total_frames),
        'total_frame_and_decision_mismatches': int(total_mismatches),
        'wall_time_s': round(time.perf_counter() - t0, 2),
        'machines': per_machine,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f'[V5.2 SMD Exploratory-4] Saved report to {OUT_JSON}', flush=True)
    return out


if __name__ == '__main__':
    main()
