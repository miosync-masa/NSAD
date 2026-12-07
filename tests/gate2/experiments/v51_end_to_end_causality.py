"""Check 8 of the V5.1 pre-registration: end-to-end online causality.

CUSUM-level prefix equivalence is not sufficient evidence. This runs the whole
chain -- frozen Gate 1 (BlockNSAD) -> V5.1 Gate 2 observers -> candidate
episode extraction -> spatial-moment diagnosis -> notification lifecycle --
on the full series and on prefixes, and asks whether the notification
decisions for episodes that had already closed before the prefix end are
identical.

Also runs the counterfactual version: one fixed prefix, several different
futures, and the same question.

Nothing here modifies a frozen implementation. Writes
v51_end_to_end_causality.json beside this file.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from lambda3_detector.gate2.episode_triage import (  # noqa: E402
    diagnose_episodes, extract_candidate_episodes, simulate_episode_management,
)
from lambda3_detector.gate2.ortho_cusum import TwoStageOrthoCUSUM  # noqa: E402
from lambda3_detector.gate2.spatial_moment import (  # noqa: E402
    RegimeMoments, SpatialMomentDiagnosis,
)
from tests.smd.phase2a.block_nsad import BlockNSAD  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent / 'v51_end_to_end_causality.json'
MOD = pathlib.Path(__file__).resolve().parents[3] / 'lambda3_detector' / 'gate2' / 'ortho_cusum.py'
V51_DIGEST = '73502639a52be83b'

W_SHORT, Z_THR, RING_SADDLE = 32, 4.0, 2
SPEC_EXTRA = 0.02


def _guard_module() -> str:
    dg = hashlib.sha256(MOD.read_bytes()).hexdigest()
    if dg[:16] != V51_DIGEST:
        raise RuntimeError(
            f'ortho_cusum.py digest {dg[:16]} is not the pinned V5.1 digest {V51_DIGEST}')
    return dg


def _world(seed: int, n_train: int = 1600, n_test: int = 1024, d: int = 12):
    rng = np.random.default_rng(seed)
    base = rng.standard_normal((n_train, d))
    base[:, 0] += 0.4 * np.sin(np.arange(n_train) / 40.0)
    te = rng.standard_normal((n_test, d))
    te[:, 0] += 0.4 * np.sin(np.arange(n_test) / 40.0)
    eps = []
    te[180:230, 3] += 3.2;  eps.append((180, 230))          # clear jump
    te[420:520, 5] += 0.45; eps.append((420, 520))          # weak structural drift
    te[700:716, 7] -= 4.0;  eps.append((700, 716))          # short spike
    return base, te, eps


def _pipeline(g1model, tr, te, *, extra, policy='online_causal'):
    """One full Gate 1 -> Gate 2 -> lifecycle pass. Returns the decision set."""
    pred = g1model.predict(te)
    det = g1model.det
    Ztr = (tr - det.clean_mu) / det.clean_sd
    Zte = (te - det.clean_mu) / det.clean_sd
    tr_reg = det.gmm.predict(Ztr).astype(np.int32)
    moments = RegimeMoments.from_means_covs(
        det.gmm.means_, det.gmm.covariances_, det.gmm.weights_, reg_lambda=1e-3)
    w_long = max(64, 2 * te.shape[1])

    sd = SpatialMomentDiagnosis(
        moments=moments, z_threshold=Z_THR, min_reference_windows=30,
        estimator_mode='E_regime_ring_multiresolution',
        base_window_size=W_SHORT, long_window_size=w_long,
        ring_saddle_frames=RING_SADDLE,
    ).fit([Ztr], reference_regimes=[tr_reg])

    blocks = [Ztr[b : b + 2000] for b in range(0, len(Ztr), 2000)]
    breg = [tr_reg[b : b + 2000] for b in range(0, len(tr_reg), 2000)]
    ts = TwoStageOrthoCUSUM(
        wakeup_mode='E_adaptive_allocator', scout_block_frames=16, subslack_k=0.25,
    ).fit(blocks, moments=moments, reference_regimes=breg)
    oc = ts.score_series(Zte, regimes=np.asarray(pred['regimes'], dtype=np.int32),
                         wakeup_mode='E_adaptive_allocator',
                         extra_silent_audit_budget=extra)

    # the real-time channel is what an operator would actually be notified by
    rt = np.asarray(oc.realtime_flagged, dtype=bool)
    eps = extract_candidate_episodes(np.asarray(pred['binary']),
                                     np.asarray(pred['unknown_mask']), rt)
    recs = diagnose_episodes(Zte, pred, sd, oc, window_size=W_SHORT,
                             saddle_frames=RING_SADDLE,
                             lookback_X=Ztr[-512:], lookback_regimes=tr_reg[-512:])
    life = simulate_episode_management(recs, pred, X_std=Zte, spatial_diag=sd,
                                       policy_mode=policy, spike_hold_frames=2,
                                       echo_hold_frames=8)
    decs = {}
    for dec in life['decisions']:
        decs[(int(dec.start_frame), int(dec.end_frame))] = str(
            getattr(dec, 'action', getattr(dec, 'decision', '')))
    return {
        'n_episodes': len(eps),
        'decisions': decs,
        'n_notified': int(life['n_emitted_notifications']),
        'reduction': float(life['notification_reduction_ratio']),
        'rt_flags': rt,
        'equivalent_od2': float(oc.equivalent_od2_compute_fraction),
    }


def _compare(pre, full, cut):
    """Decisions for episodes entirely inside [0, cut) must agree exactly."""
    diffs = []
    keys = {k for k in set(pre['decisions']) | set(full['decisions']) if k[1] < cut}
    for k in sorted(keys):
        a, b = pre['decisions'].get(k, '<absent>'), full['decisions'].get(k, '<absent>')
        if a != b:
            diffs.append({'episode': list(k), 'prefix': a, 'full': b})
    rt_diff = int(np.sum(pre['rt_flags'][:cut] != full['rt_flags'][:cut]))
    return {'n_closed_episodes_compared': len(keys), 'decision_mismatches': diffs,
            'realtime_frame_mismatches': rt_diff}


def main() -> dict:
    digest = _guard_module()
    t0 = time.time()
    out = {'module_sha256': digest, 'pinned_v51_digest_prefix': V51_DIGEST,
           'extra_silent_audit_budget': SPEC_EXTRA, 'prefix_runs': [],
           'counterfactual_runs': []}

    tr, te, truth = _world(20261207)
    g1 = BlockNSAD().fit_blocks([tr], lookback_train=tr)
    full = _pipeline(g1, tr, te, extra=SPEC_EXTRA)
    out['full_series'] = {'n_episodes': full['n_episodes'],
                          'n_notified': full['n_notified'],
                          'reduction': full['reduction'],
                          'equivalent_od2': full['equivalent_od2'],
                          'labelled_episodes': [list(e) for e in truth]}

    # --- prefix runs: the whole chain re-run on a truncated test series
    for T in (320, 560, 640, 800, 960):
        pre = _pipeline(g1, tr, te[:T], extra=SPEC_EXTRA)
        # an episode still open at the prefix end cannot be compared; use a
        # conservative cut one block + hold behind the prefix end
        cut = max(0, T - (16 + 8))
        rec = _compare(pre, full, cut)
        rec.update({'T': T, 'cut': cut, 'n_episodes_prefix': pre['n_episodes']})
        out['prefix_runs'].append(rec)

    # --- counterfactual runs: one prefix, several futures
    T = 640
    rng = np.random.default_rng(777)
    futures = {
        'benign': rng.standard_normal((384, te.shape[1])),
        'violent': rng.standard_normal((384, te.shape[1])) + 8.0,
        'hold': np.tile(te[T - 1], (384, 1)),
        'reversed_prefix': te[:T][::-1][:384].copy(),
    }
    ref = None
    for name, sfx in futures.items():
        cf = _pipeline(g1, tr, np.vstack([te[:T], sfx]), extra=SPEC_EXTRA)
        if ref is None:
            ref, ref_name = cf, name
            continue
        cut = T - (16 + 8)
        rec = _compare(cf, ref, cut)
        rec.update({'suffix': name, 'reference_suffix': ref_name, 'T': T, 'cut': cut})
        out['counterfactual_runs'].append(rec)

    out['verdict'] = {
        'prefix_decision_mismatches': sum(
            len(r['decision_mismatches']) for r in out['prefix_runs']),
        'prefix_realtime_frame_mismatches': sum(
            r['realtime_frame_mismatches'] for r in out['prefix_runs']),
        'counterfactual_decision_mismatches': sum(
            len(r['decision_mismatches']) for r in out['counterfactual_runs']),
        'counterfactual_realtime_frame_mismatches': sum(
            r['realtime_frame_mismatches'] for r in out['counterfactual_runs']),
    }
    out['elapsed_s'] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(out, indent=2, default=str) + '\n')
    return out


if __name__ == '__main__':
    r = main()
    print(json.dumps(r['verdict'], indent=2))
    print('full:', json.dumps(r['full_series']))
    print('elapsed', r['elapsed_s'], 's')
