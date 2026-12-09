"""Shared fixture for the independent V5.2 QA: frozen models, worlds, oracle, comparison.

Pre-registration: doc/explorations/v52_final_qa.md. Every entry point asserts
the pinned module digests before it does anything, so a result can never be
labelled V5.2 by accident.

Nothing here modifies a frozen implementation. The V5.1 batch pipeline is used
only as an oracle.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import sys
from typing import Dict, List, Optional, Tuple

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lambda3_detector.gate2 import (  # noqa: E402
    RegimeMoments, SpatialMomentDiagnosis, TwoStageOrthoCUSUM,
    diagnose_episodes, simulate_episode_management,
)
from lambda3_detector.gate2.streaming_engine import NSADStreamingEngine  # noqa: E402
from tests.smd.phase2a.block_nsad import BlockNSAD  # noqa: E402

V52_FROZEN_STREAMING_DIGEST = '8e0d1b51f7434a15'
V521_FROZEN_STREAMING_DIGEST = 'bb128468f909ccb8'
PINNED = {
    'lambda3_detector/gate2/ortho_cusum.py': '73502639a52be83b',
    'lambda3_detector/gate2/streaming_engine.py': 'f4af106cecb02f4d',
}
V51_TAG, V51_COMMIT = 'v5.1-frozen', '2356556'
V52_TAG, V52_COMMIT = 'v5.2-frozen', '44ad3bf'

# fixed V5.1 evaluation conditions, carried over unchanged
W_SHORT, Z_THRESHOLD, RING_SADDLE = 32, 4.0, 2
MIN_REF_WINDOWS, CUSUM_BLOCK_LEN = 30, 2000
EXTRA_BUDGET = 0.02
WAKEUP = 'E_adaptive_allocator'
L_BLK = 16

FLOAT_ATOL = 1e-9
FLOAT_RTOL = 1e-9

# every real-time (zero-horizon) output array of the streaming engine
RT_FIELDS_ALL = ('stage1_ratio', 'realtime_ratio', 'realtime_stage2_ratio',
                 'realtime_flagged', 'realtime_stage2_flagged', 'realtime_audit_flagged',
                 'frozen_cumulative_ledger', 'stabilized_regimes', 'dominant_sensor',
                 'dominant_sign', 'gate1_score', 'gate1_binary', 'gate1_unknown_mask',
                 'gate1_regimes', 'gate1_severity_margin', 'normal_confirmed_mask',
                 'observable_mask', 'hold_mask')

GATE1_FIELDS = (('gate1_score', 'score'), ('gate1_severity_margin', 'severity_margin'))
GATE1_EXACT = (('gate1_binary', 'binary'), ('gate1_unknown_mask', 'unknown_mask'),
               ('gate1_regimes', 'regimes'))
GATE2_FLOAT = ('stage1_ratio', 'realtime_ratio', 'realtime_stage2_ratio',
               'frozen_cumulative_ledger')
GATE2_EXACT = (('realtime_flagged', 'realtime_flagged'),
               ('realtime_stage2_flagged', 'realtime_stage2_flagged'),
               ('realtime_audit_flagged', 'realtime_audit_flagged'),
               ('dominant_sensor', 'dominant_sensor'),
               ('dominant_sign', 'dominant_sign'),
               ('stabilized_regimes', 'regimes'))


def assert_pinned() -> Dict[str, str]:
    """Refuse to run against anything but the pinned V5.1-core + V5.2-engine pair."""
    got = {}
    for rel, want in PINNED.items():
        dg = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        if dg[:16] != want:
            raise RuntimeError(f'{rel}: digest {dg[:16]} != pinned {want}')
        got[rel] = dg
    return got


# --------------------------------------------------------------- worlds

def make_world(seed: int, *, d: int = 12, n_train: int = 2500, n_test: int = 900,
               onsets: Optional[List[Tuple[int, int, int, float]]] = None):
    """Independent synthetic world. `onsets` is (start, length, sensor, amplitude).

    The default onsets are placed deliberately against the engine's own grid:
    one exactly on a 16-frame scout-block boundary, one a frame before, one a
    frame after, one inside the Stage-2 warmup, and one long weak drift.
    """
    rng = np.random.default_rng(seed)
    tr = rng.standard_normal((n_train, d))
    tr[:, 0] += 0.4 * np.sin(np.arange(n_train) / 40.0)
    te = rng.standard_normal((n_test, d))
    te[:, 0] += 0.4 * np.sin(np.arange(n_test) / 40.0)
    if onsets is None:
        onsets = [(L_BLK * 12, 40, 3, 3.0),          # exactly on a block boundary
                  (L_BLK * 20 - 1, 24, 4, 3.5),      # one frame before
                  (L_BLK * 28 + 1, 24, 5, -3.5),     # one frame after
                  (10, 8, 6, 4.0),                   # inside warmup
                  (L_BLK * 34, 160, 7, 0.5)]         # long weak drift
    truth = []
    for s, ln, j, amp in onsets:
        if s + ln <= n_test:
            te[s:s + ln, j] += amp
            truth.append((s, s + ln - 1))
    return tr, te, truth


def fit_models(tr: np.ndarray):
    """Fit the frozen Gate 1, spatial estimator and two-stage CUSUM once."""
    g1 = BlockNSAD().fit_blocks([tr], lookback_train=tr)
    det = g1.det
    d = tr.shape[1]
    dead = tr.std(axis=0) <= 1e-8
    safe_sd = np.where(dead, 1.0, det.clean_sd)
    Ztr = (tr - det.clean_mu) / safe_sd
    tr_reg = det.gmm.predict((tr - det.clean_mu) / det.clean_sd).astype(np.int32)
    covs = np.asarray(det.gmm.covariances_).copy()
    if np.any(dead):
        fix = np.where(dead, det.clean_sd / safe_sd, 1.0)
        covs = covs * (fix[None, :, None] * fix[None, None, :])
    mom = RegimeMoments.from_means_covs(
        np.asarray(det.gmm.means_) * np.where(dead, det.clean_sd / safe_sd, 1.0)[None, :],
        covs, np.asarray(det.gmm.weights_), reg_lambda=1e-3)
    w_long = max(64, 2 * d)
    sp = SpatialMomentDiagnosis(
        moments=mom, min_reference_windows=MIN_REF_WINDOWS, z_threshold=Z_THRESHOLD,
        estimator_mode='E_regime_ring_multiresolution', base_window_size=W_SHORT,
        long_window_size=w_long, ring_saddle_frames=RING_SADDLE,
    ).fit([Ztr], reference_regimes=[tr_reg])
    blocks = [Ztr[b:b + CUSUM_BLOCK_LEN] for b in range(0, len(Ztr), CUSUM_BLOCK_LEN)]
    breg = [tr_reg[b:b + CUSUM_BLOCK_LEN] for b in range(0, len(tr_reg), CUSUM_BLOCK_LEN)]
    ts = TwoStageOrthoCUSUM().fit(blocks, moments=mom, reference_regimes=breg)
    return {'g1': g1, 'ts': ts, 'sp': sp, 'Ztr': Ztr, 'tr_reg': tr_reg,
            'mu': det.clean_mu, 'sd': safe_sd}


def new_engine(M, *, extra: float = EXTRA_BUDGET, wakeup: str = WAKEUP, **kw):
    return NSADStreamingEngine(
        M['g1'], M['ts'], M['sp'], wakeup_mode=wakeup, extra_silent_audit_budget=extra,
        gate2_mu=M['mu'], gate2_sd=M['sd'],
        cusum_lookback_X=M['Ztr'][-64:], cusum_lookback_regimes=M['tr_reg'][-64:],
        ring_lookback_X=M['Ztr'][-512:], ring_lookback_regimes=M['tr_reg'][-512:], **kw)


# ---------------------------------------------------- the V5.1 batch oracle

def v51_oracle(M, te: np.ndarray, *, extra: float = EXTRA_BUDGET, wakeup: str = WAKEUP):
    g1, ts, sp = M['g1'], M['ts'], M['sp']
    pred = g1.predict(te)
    Zte = (te - M['mu']) / M['sd']
    oc = ts.score_series(
        Zte, regimes=np.asarray(pred['regimes'], dtype=np.int32),
        lookback_prefix=M['Ztr'][-64:], lookback_regimes=M['tr_reg'][-64:],
        unknown_mask=np.asarray(pred['unknown_mask'], dtype=bool),
        nonfire_exclude_mask=np.asarray(pred['binary'], dtype=int) > 0,
        wakeup_mode=wakeup, extra_silent_audit_budget=extra)
    ep_in = dict(pred)
    ep_in['thresholds_per_regime'] = {int(k): dict(v) for k, v
                                      in g1.det.thresholds_per_regime.items()}
    recs = diagnose_episodes(Zte, ep_in, sp, oc, window_size=W_SHORT,
                             saddle_frames=RING_SADDLE,
                             lookback_X=M['Ztr'][-512:], lookback_regimes=M['tr_reg'][-512:])
    life = simulate_episode_management(recs, ep_in, X_std=Zte, spatial_diag=sp,
                                       policy_mode='online_causal',
                                       lookback_X=M['Ztr'][-512:],
                                       lookback_regimes=M['tr_reg'][-512:])
    return {'pred': pred, 'oc': oc, 'records': recs, 'life': life, 'Zte': Zte}


# ------------------------------------------------------- chunk schedules

def chunk_schedule(name: str, n: int, truth=None) -> List[int]:
    """Chunk lengths. Lengths coprime to 16 and 32 are deliberate."""
    if name == 'one':
        return [1] * n
    if name.startswith('fixed'):
        k = int(name[5:])
        return [min(k, n - s) for s in range(0, n, k)]
    if name.startswith('random'):
        rng = np.random.default_rng(52_000 + int(name[6:]))
        out, s = [], 0
        while s < n:
            k = int(rng.integers(1, 98))
            k = min(k, n - s)
            out.append(k)
            s += k
        return out
    if name == 'boundary_in_every_anomaly':
        cuts = sorted({0, n} | {a + 1 for a, _ in (truth or [])}
                      | {b for _, b in (truth or [])})
        return [cuts[i + 1] - cuts[i] for i in range(len(cuts) - 1)
                if cuts[i + 1] > cuts[i]]
    raise ValueError(name)


def run_streaming(M, te: np.ndarray, lengths: List[int], *, extra: float = EXTRA_BUDGET,
                  wakeup: str = WAKEUP, engine=None):
    """Feed `te` through the engine in the given chunk lengths; concatenate outputs.

    Also records, for every emitted notification, the LAST VALID FRAME INDEX of
    the chunk that delivered it -- the delivered time, as opposed to the
    recorded `notification_frame`.
    """
    eng = new_engine(M, extra=extra, wakeup=wakeup) if engine is None else engine
    outs, deliveries, s, seen = [], [], 0, 0
    for k in lengths:
        o = eng.process_chunk(te[s:s + k])
        s += k
        seen += k
        outs.append(o)
        for dec in o.emitted_notifications:
            deliveries.append({'start_frame': int(dec.start_frame),
                               'action': str(dec.action),
                               'notification_frame': (None if dec.notification_frame is None
                                                      else int(dec.notification_frame)),
                               'delivered_after_frames_ingested': int(seen),
                               'delivery_last_index': int(seen - 1)})
    return eng, outs, deliveries


def cat(outs, field: str) -> np.ndarray:
    return np.concatenate([np.asarray(getattr(o, field)) for o in outs])


def _triage_sets(outs, flush_out):
    """Episode and decision sets of the V5.1-comparable RETROSPECTIVE channel.

    The real-time channel (`diagnosed_episodes`, `lifecycle_decisions`) has no
    V5.1 counterpart and must NOT be compared against the batch oracle: batch
    `diagnose_episodes` extracts candidate episodes from `ortho_res.flagged`,
    which is the retrospective channel. The engine therefore carries a separate
    `retrospective_v51_*` output for exactly this comparison, and episodes still
    open at the end of the stream only appear after `flush()`. Leaving the flush
    out makes the comparison fail for a reason that is not a defect -- a mistake
    the author of this fixture made first time round.
    """
    eps = {(int(r.start_frame), int(r.end_frame), str(r.primary_mechanism))
           for o in outs for r in o.retrospective_v51_episodes}
    decs = {(int(d.start_frame), str(d.action), bool(d.emits_notification),
             None if d.notification_frame is None else int(d.notification_frame))
            for o in outs for d in o.retrospective_v51_decisions}
    if flush_out is not None:
        eps |= {(int(r.start_frame), int(r.end_frame), str(r.primary_mechanism))
                for r in flush_out.get('retrospective_v51_episodes', [])}
        decs |= {(int(d.start_frame), str(d.action), bool(d.emits_notification),
                  None if d.notification_frame is None else int(d.notification_frame))
                 for d in flush_out.get('retrospective_v51_decisions', [])}
    return eps, decs


def realtime_sets(outs, flush_out):
    """The zero-horizon real-time channel's own episode and decision sets."""
    eps = {(int(r.start_frame), int(r.end_frame), str(r.primary_mechanism))
           for o in outs for r in o.diagnosed_episodes}
    decs = {(int(d.start_frame), str(d.action), bool(d.emits_notification),
             None if d.notification_frame is None else int(d.notification_frame))
            for o in outs for d in o.lifecycle_decisions}
    if flush_out is not None:
        eps |= {(int(r.start_frame), int(r.end_frame), str(r.primary_mechanism))
                for r in flush_out.get('realtime_episodes', [])}
        decs |= {(int(d.start_frame), str(d.action), bool(d.emits_notification),
                  None if d.notification_frame is None else int(d.notification_frame))
                 for d in flush_out.get('realtime_decisions', [])}
    return eps, decs


def compare(outs, ora, *, atol: float = FLOAT_ATOL, flush_out=None) -> Dict[str, object]:
    """Field-by-field comparison of a streaming run against the V5.1 oracle."""
    pred, oc = ora['pred'], ora['oc']
    diffs: Dict[str, object] = {}
    worst = 0.0
    for sf, bf in GATE1_FIELDS:
        a, b = cat(outs, sf), np.asarray(pred[bf], dtype=float)
        e = float(np.nanmax(np.abs(a - b))) if len(a) else 0.0
        worst = max(worst, e)
        if e > atol:
            diffs[sf] = {'max_abs': e}
    for sf, bf in GATE1_EXACT:
        a, b = cat(outs, sf), np.asarray(pred[bf])
        nd = int(np.sum(a != b.astype(a.dtype)))
        if nd:
            diffs[sf] = {'n_differing': nd}
    for sn in pred['per_scorer']:
        a = np.concatenate([np.asarray(o.gate1_per_scorer[sn]) for o in outs])
        b = np.asarray(pred['per_scorer'][sn], dtype=float)
        e = float(np.nanmax(np.abs(a - b))) if len(a) else 0.0
        worst = max(worst, e)
        if e > atol:
            diffs[f'per_scorer:{sn}'] = {'max_abs': e}
    for f in GATE2_FLOAT:
        a, b = cat(outs, f), np.asarray(getattr(oc, f), dtype=float)
        e = float(np.nanmax(np.abs(a - b))) if len(a) else 0.0
        worst = max(worst, e)
        if e > atol:
            diffs[f'gate2:{f}'] = {'max_abs': e}
    for sf, bf in GATE2_EXACT:
        a, b = cat(outs, sf), np.asarray(getattr(oc, bf))
        nd = int(np.sum(a != b.astype(a.dtype)))
        if nd:
            diffs[f'gate2:{sf}'] = {'n_differing': nd}

    s_eps, s_not = _triage_sets(outs, flush_out)
    rt_eps, rt_not = realtime_sets(outs, flush_out)
    b_eps = {(int(r.start_frame), int(r.end_frame), str(r.primary_mechanism))
             for r in ora['records']}
    b_not = {(int(d.start_frame), str(d.action), bool(d.emits_notification),
              None if d.notification_frame is None else int(d.notification_frame))
             for d in ora['life']['decisions']}
    return {
        'max_float_error': worst,
        'field_diffs': diffs,
        'n_episodes_streaming': len(s_eps), 'n_episodes_batch': len(b_eps),
        'episodes_only_streaming': sorted(s_eps - b_eps),
        'episodes_only_batch': sorted(b_eps - s_eps),
        'n_decisions_streaming': len(s_not), 'n_decisions_batch': len(b_not),
        'decisions_only_streaming': sorted(map(str, s_not - b_not)),
        'decisions_only_batch': sorted(map(str, b_not - s_not)),
        'n_realtime_episodes': len(rt_eps), 'n_realtime_decisions': len(rt_not),
        'equivalent': (not diffs) and (s_eps == b_eps) and (s_not == b_not),
    }
