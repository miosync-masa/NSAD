"""Real-Data Episode Triage Distribution Audit on SMD (Cycle 3, Proposal 3).

Purpose:
  Audit the empirical distribution of `EpisodeDiagnosisRecord` mechanisms,
  `regime_hijack_detected` frequency, and `TwoStageOrthoCUSUM` Stage-2 compute
  duty cycle on real 38-channel server telemetry (`SMD`), without automatically
  suppressing any alarm (`auto_suppressed == False` everywhere).

Discipline:
  1. Frozen NSAD Core is untouched; fitting uses `BlockNSAD.fit_blocks([train])`
     on the official `train` split ONLY (proven bit-identical to `FrozenNSAD.fit`
     in `tests/smd/phase2a/test_phase2a_integrity.py`, ~2.5x faster).
  2. `SpatialMomentDiagnosis` (v3: 0-lag L/V/C + 1-lag temporal) and
     `TwoStageOrthoCUSUM` (v3: O(d) Stage 1 + woken O(d^2) Stage 2) calibrate on
     `train` ONLY.
  3. Published SMD point annotations (`load_labels`) enter ONLY in the post-hoc
     cross-tabulation to measure how candidate suppression categories
     (`transition_echo`, `isolated_spike`) and Legacy Gate 2a (`M1_gate2a_strict`)
     interact with annotated episodes — never as physical ground truth and never
     for threshold tuning.

Usage:
  PYTHONPATH=. python -u tests/gate2/experiments/smd_episode_triage_audit.py
"""

from __future__ import annotations

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from typing import Dict, List, Set, Tuple  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from lambda3_detector.gate2 import (  # noqa: E402
    DirectStructuralDiagnosis,
    RegimeMoments,
    SpatialMomentDiagnosis,
    TwoStageOrthoCUSUM,
    diagnose_episodes,
)
from lambda3_detector.gate2.direct_structural import DEVIATION  # noqa: E402
from lambda3_detector.gate2.power import check_resolution, independent_episodes  # noqa: E402
from tests.smd import smd_datasets as data  # noqa: E402
from tests.smd.phase2a.block_nsad import BlockNSAD  # noqa: E402

W = 32
MAX_REF_WINDOWS = 200
MIN_REF_WINDOWS = 30
Z_THRESHOLD = 4.0
CUSUM_BLOCK_LEN = 2000
EPISODE_GAP = 0

DEFAULT_MACHINES = [
    'machine-1-4',
    'machine-2-3',
    'machine-2-8',
    'machine-3-4',
]

OUT = pathlib.Path(__file__).resolve().parent / 'smd_episode_triage_audit.json'


def _overlaps_any(a: int, b: int, spans: List[Tuple[int, int]]) -> bool:
    for sa, sb in spans:
        if b >= sa and a <= sb:
            return True
    return False


def _captured_labeled_episodes(
    labeled_eps: List[Tuple[int, int]], active_frames: Set[int]
) -> int:
    return sum(
        1 for a, b in labeled_eps if any(t in active_frames for t in range(a, b + 1))
    )


def audit_one_machine(machine: str) -> dict:
    t0 = time.perf_counter()
    tr = data.load_train(machine)
    te = data.load_test(machine)

    # 1. Fit frozen NSAD Core on train only (single-block exact fit)
    g1 = BlockNSAD().fit_blocks([tr], lookback_train=tr)
    t_fit = time.perf_counter() - t0

    t1 = time.perf_counter()
    pred = g1.predict(te)
    t_pred = time.perf_counter() - t1

    clean_mu = g1.det.clean_mu
    clean_sd = g1.det.clean_sd
    Ztr = (tr - clean_mu) / clean_sd
    Zte = (te - clean_mu) / clean_sd

    # Evenly spaced non-overlapping W-windows across train
    stride = max(W, len(Ztr) // MAX_REF_WINDOWS)
    refs = [Ztr[s : s + W] for s in range(0, len(Ztr) - W + 1, stride)][:MAX_REF_WINDOWS]

    moments = RegimeMoments.from_means_covs(
        g1.det.gmm.means_,
        g1.det.gmm.covariances_,
        g1.det.gmm.weights_,
        reg_lambda=1e-3,
    )

    t2 = time.perf_counter()
    sp_diag = SpatialMomentDiagnosis(
        moments=moments, min_reference_windows=MIN_REF_WINDOWS, z_threshold=Z_THRESHOLD
    ).fit(refs)

    train_blocks = [
        Ztr[b : b + CUSUM_BLOCK_LEN] for b in range(0, len(Ztr), CUSUM_BLOCK_LEN)
    ]
    ts_cusum = TwoStageOrthoCUSUM().fit(train_blocks, moments=moments)
    cres = ts_cusum.score_series(
        Zte,
        regimes=pred['regimes'],
        lookback_prefix=Ztr[-64:],
        unknown_mask=pred['unknown_mask'],
    )

    ep_in = dict(pred)
    ep_in['thresholds_per_regime'] = g1.det.thresholds_per_regime
    records = diagnose_episodes(Zte, ep_in, sp_diag, cres, window_size=W)
    t_diag = time.perf_counter() - t2

    # Structural invariant check: zero automatic suppression
    assert all(not r.auto_suppressed for r in records)

    # Also evaluate Legacy Gate 2a ONLY at Gate 1 binary alarm frames (M1_gate2a_strict counterfactual)
    g2a = DirectStructuralDiagnosis(
        min_reference_windows=MIN_REF_WINDOWS, z_threshold=Z_THRESHOLD
    ).fit(refs)
    bin_mask = np.asarray(pred['binary'], dtype=int) > 0
    unk_mask = np.asarray(pred['unknown_mask'], dtype=bool)
    g2a_dev_frames: Set[int] = set()
    for t in np.flatnonzero(bin_mask):
        ti = int(t)
        if ti + 1 >= W:
            if g2a.diagnose(Zte[ti + 1 - W : ti + 1]).outcome == DEVIATION:
                g2a_dev_frames.add(ti)

    # --- Post-hoc cross-tabulation with published SMD annotations ---
    lab = np.asarray(data.load_labels(machine), dtype=float)
    lab_eps, _ = independent_episodes(lab, gap_tolerance=EPISODE_GAP)

    mech_counts: Dict[str, int] = {}
    mech_overlapping_label: Dict[str, int] = {}
    origin_counts: Dict[str, int] = {}
    n_hijack = 0
    n_supp_cand = 0
    n_supp_cand_overlapping_label = 0

    kept_frames_after_cand: Set[int] = set()
    all_triage_frames: Set[int] = set()

    for rec in records:
        m = rec.primary_mechanism
        mech_counts[m] = mech_counts.get(m, 0) + 1
        origin_counts[rec.primary_channel_origin] = (
            origin_counts.get(rec.primary_channel_origin, 0) + 1
        )
        if rec.regime_hijack_detected:
            n_hijack += 1

        ov = _overlaps_any(rec.start_frame, rec.end_frame, lab_eps)
        if ov:
            mech_overlapping_label[m] = mech_overlapping_label.get(m, 0) + 1

        frame_range = range(rec.start_frame, rec.end_frame + 1)
        all_triage_frames.update(frame_range)
        if rec.suppression_candidate:
            n_supp_cand += 1
            if ov:
                n_supp_cand_overlapping_label += 1
        else:
            kept_frames_after_cand.update(frame_range)

    bin_frames = set(int(t) for t in np.flatnonzero(bin_mask))
    union_frames = set(int(t) for t in np.flatnonzero(bin_mask | unk_mask))
    cusum_frames = set(int(t) for t in np.flatnonzero(cres.flagged))

    return {
        'machine': machine,
        'n_train': int(len(tr)),
        'n_test': int(len(te)),
        'n_features': int(tr.shape[1]),
        'K_selected': int(g1.det.K_eff),
        'n_labeled_episodes': len(lab_eps),
        'n_candidate_episodes': len(records),
        'origin_counts': origin_counts,
        'mechanism_counts': mech_counts,
        'mechanism_overlapping_labeled': mech_overlapping_label,
        'regime_hijack_episodes': n_hijack,
        'suppression_candidates': {
            'total_episodes': n_supp_cand,
            'fraction_of_candidate_episodes': round(
                n_supp_cand / max(len(records), 1), 4
            ),
            'overlapping_labeled_episodes': n_supp_cand_overlapping_label,
        },
        'two_stage_ortho_cusum': {
            'stage2_active_fraction': round(cres.stage2_active_fraction, 4),
            'n_candidate_spans': int(cres.n_candidate_spans),
            'n_flagged_frames': int(cres.flagged.sum()),
        },
        'counterfactual_labeled_episode_capture': {
            'n_labeled_episodes': len(lab_eps),
            'gate1_binary_only': _captured_labeled_episodes(lab_eps, bin_frames),
            'gate1_binary_or_unknown': _captured_labeled_episodes(lab_eps, union_frames),
            'legacy_gate2a_strict_on_binary': _captured_labeled_episodes(
                lab_eps, g2a_dev_frames
            ),
            'ortho_cusum_two_stage_alone': _captured_labeled_episodes(
                lab_eps, cusum_frames
            ),
            'full_triage_all_candidates': _captured_labeled_episodes(
                lab_eps, all_triage_frames
            ),
            'counterfactual_after_holding_suppression_candidates': _captured_labeled_episodes(
                lab_eps, kept_frames_after_cand
            ),
        },
        'timing_s': {
            'gate1_fit_s': round(t_fit, 2),
            'gate1_predict_s': round(t_pred, 2),
            'nextgen_diag_and_triage_s': round(t_diag, 2),
        },
    }


def aggregate_rows(rows: List[dict], elapsed_s: float) -> dict:
    res = check_resolution({r['machine']: r['n_labeled_episodes'] for r in rows})
    tot_mech: Dict[str, int] = {}
    tot_mech_ov: Dict[str, int] = {}
    tot_orig: Dict[str, int] = {}
    for r in rows:
        for k, v in r['mechanism_counts'].items():
            tot_mech[k] = tot_mech.get(k, 0) + v
        for k, v in r['mechanism_overlapping_labeled'].items():
            tot_mech_ov[k] = tot_mech_ov.get(k, 0) + v
        for k, v in r['origin_counts'].items():
            tot_orig[k] = tot_orig.get(k, 0) + v

    tot_cand = sum(r['n_candidate_episodes'] for r in rows)
    tot_supp = sum(r['suppression_candidates']['total_episodes'] for r in rows)
    tot_supp_ov = sum(
        r['suppression_candidates']['overlapping_labeled_episodes'] for r in rows
    )

    cap_keys = (
        'n_labeled_episodes',
        'gate1_binary_only',
        'gate1_binary_or_unknown',
        'legacy_gate2a_strict_on_binary',
        'ortho_cusum_two_stage_alone',
        'full_triage_all_candidates',
        'counterfactual_after_holding_suppression_candidates',
    )
    tot_cap = {
        k: int(sum(r['counterfactual_labeled_episode_capture'][k] for r in rows))
        for k in cap_keys
    }

    return {
        'dataset': 'SMD (ServerMachineDataset @ 7fb0e0a)',
        'auto_suppressed_anywhere': False,
        'params': {
            'W': W,
            'z_threshold': Z_THRESHOLD,
            'min_reference_windows': MIN_REF_WINDOWS,
            'max_ref_windows': MAX_REF_WINDOWS,
            'episode_gap': EPISODE_GAP,
        },
        'resolution': {'decision': res.decision, 'reason': res.reason},
        'machines_audited': [r['machine'] for r in rows],
        'totals': {
            'n_test_frames': int(sum(r['n_test'] for r in rows)),
            'n_candidate_episodes': int(tot_cand),
            'n_suppression_candidates': int(tot_supp),
            'suppression_candidate_fraction': round(tot_supp / max(tot_cand, 1), 4),
            'suppression_candidates_overlapping_labeled': int(tot_supp_ov),
            'regime_hijack_episodes': int(sum(r['regime_hijack_episodes'] for r in rows)),
            'mean_two_stage_active_fraction': round(
                float(np.mean([r['two_stage_ortho_cusum']['stage2_active_fraction'] for r in rows])),
                4,
            ),
            'mean_nextgen_diag_s_per_machine': round(
                float(np.mean([r['timing_s']['nextgen_diag_and_triage_s'] for r in rows])),
                2,
            ),
            'origin_counts': tot_orig,
            'mechanism_counts': tot_mech,
            'mechanism_overlapping_labeled': tot_mech_ov,
            'counterfactual_labeled_episode_capture': tot_cap,
        },
        'per_machine': rows,
        'elapsed_s': round(elapsed_s, 2),
    }


def main() -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument('--machines', nargs='*', default=DEFAULT_MACHINES)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--cache-dir', type=str, default='/tmp/smd_episode_triage_cache')
    args = ap.parse_args()

    machines = data.machine_ids() if args.machines == ['all'] else args.machines
    cache_dir = pathlib.Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    todo = [m for m in machines if not (cache_dir / f'{m}.json').exists()]
    if todo:
        ctx = mp.get_context('spawn')
        with ctx.Pool(min(args.workers, len(todo)), maxtasksperchild=1) as pool:
            for row in pool.imap_unordered(audit_one_machine, todo):
                (cache_dir / f"{row['machine']}.json").write_text(
                    json.dumps(row, indent=2)
                )
                print(
                    f"  {row['machine']}: K={row['K_selected']} "
                    f"cand_eps={row['n_candidate_episodes']} "
                    f"supp_cand={row['suppression_candidates']['total_episodes']} "
                    f"cap={row['counterfactual_labeled_episode_capture']} "
                    f"diag_s={row['timing_s']['nextgen_diag_and_triage_s']}s",
                    flush=True,
                )

    rows = [json.loads((cache_dir / f'{m}.json').read_text()) for m in machines]
    summary = aggregate_rows(rows, elapsed_s=time.perf_counter() - t0)
    OUT.write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == '__main__':
    s = main()
    print(json.dumps(s['totals'], indent=2))
