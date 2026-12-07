"""Synthetic arm: mathematical complementarity, as pre-registered.

Pre-registration: doc/explorations/gate2_stage2_preregistration.md section 4.
Written before this ran. The prediction is kept whichever way it comes out.

Run:  PYTHONPATH=. python tests/gate2/experiments/synthetic_complementarity.py
Writes: tests/gate2/experiments/synthetic_complementarity.json
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from lambda3_detector.gate2 import (  # noqa: E402
    ARMS, AlarmRecord, DirectStructuralDiagnosis, run_all_arms,
)
from lambda3_detector.gate2.direct_structural import UNCOMPUTABLE  # noqa: E402
from lambda3_detector.gate2.power import independent_episodes  # noqa: E402
from tests.smd.nsad_wrapper import FrozenNSAD  # noqa: E402

# ----------------------------------------------- section 4, fixed before running
SEED = 20261207
D = 14                  # features, matching the Rack 30 feature count
N_TRAIN = 6000
N_TEST = 6000
W = 32                  # Gate 2a window
EP_LEN = 64             # frames per episode
N_EP_PER_FAMILY = 12    # >= the derived floor of 6
AR = 0.80               # base temporal correlation
MAX_REF_WINDOWS = 200
Z_THRESHOLD = 4.0
MIN_REF_WINDOWS = 30
MIN_AXES = 4
SEVERE_Q = 0.90
RANK_KEEP = 4           # D-str: effective rank reduced to this

OUT = pathlib.Path(__file__).resolve().parent / 'synthetic_complementarity.json'


def base_cov(rng):
    A = rng.normal(size=(D, D))
    C = A @ A.T / D
    C += np.eye(D) * 0.5
    s = np.sqrt(np.diag(C))
    return C / np.outer(s, s)


def ar_process(n, C, rng):
    L = np.linalg.cholesky(C)
    e = rng.normal(size=(n, D)) @ L.T
    x = np.zeros((n, D))
    x[0] = e[0]
    for t in range(1, n):
        x[t] = AR * x[t - 1] + np.sqrt(1 - AR ** 2) * e[t]
    return x


def rank_reduced_cov(C, keep, rng):
    """Rotate the structure and drop its tail eigenvalues."""
    w, V = np.linalg.eigh(C)
    order = np.argsort(w)[::-1]
    w, V = w[order], V[:, order]
    w2 = w.copy()
    w2[keep:] = w[keep:].mean() * 0.02
    Q = np.linalg.qr(rng.normal(size=(D, D)))[0]
    C2 = (Q @ V) @ np.diag(w2) @ (Q @ V).T
    s = np.sqrt(np.diag(C2))
    return C2 / np.outer(s, s)


def place_episodes(n, k, length, rng, reserved):
    """Disjoint episode starts, well clear of each other and of `reserved`."""
    starts, guard = [], 2 * W
    pool = list(range(W + guard, n - length - guard))
    rng.shuffle(pool)
    for s in pool:
        if len(starts) >= k:
            break
        span = range(s - guard, s + length + guard)
        if any(t in reserved for t in span):
            continue
        starts.append(s)
        reserved.update(range(s - guard, s + length + guard))
    starts.sort()
    return starts


def build():
    """The synthetic world of section 4. Factored out after the primary run so
    that section 7.4's axis measurement uses the same data, with the same rng
    call order -- verified by re-running the primary experiment and comparing
    its JSON byte for byte."""
    rng = np.random.default_rng(SEED)
    C0 = base_cov(rng)
    C1 = rank_reduced_cov(C0, RANK_KEEP, rng)

    train = ar_process(N_TRAIN, C0, rng)
    test = ar_process(N_TEST, C0, rng)

    reserved: set = set()
    dyn_starts = place_episodes(N_TEST, N_EP_PER_FAMILY, EP_LEN, rng, reserved)
    str_starts = place_episodes(N_TEST, N_EP_PER_FAMILY, EP_LEN, rng, reserved)

    # ---- D-dyn: permute time order inside each window of the episode
    for s in dyn_starts:
        seg = test[s:s + EP_LEN].copy()
        for a in range(0, EP_LEN, W):
            blk = seg[a:a + W]
            rng.shuffle(blk)                     # in place, rows permuted
            seg[a:a + W] = blk
        test[s:s + EP_LEN] = seg

    # ---- D-str: resample from the rotated, rank-reduced covariance,
    #      rescaled so the first-difference magnitude matches the base
    base_step = np.abs(np.diff(test, axis=0)).mean()
    for s in str_starts:
        seg = ar_process(EP_LEN, C1, rng)
        seg *= base_step / max(np.abs(np.diff(seg, axis=0)).mean(), 1e-12)
        seg += test[s:s + EP_LEN].mean(axis=0) - seg.mean(axis=0)
        test[s:s + EP_LEN] = seg

    fam = np.zeros(N_TEST, dtype=int)            # 1 = D-dyn, 2 = D-str
    for s in dyn_starts:
        fam[s:s + EP_LEN] = 1
    for s in str_starts:
        fam[s:s + EP_LEN] = 2
    return train, test, fam, dyn_starts, str_starts


def main() -> dict:
    t0 = time.time()
    train, test, fam, dyn_starts, str_starts = build()

    # ---- Gate 1: the frozen engine, fit on the clean train half
    g1 = FrozenNSAD().fit(train)
    pred = g1.predict(test)
    state = np.asarray(pred['state'])
    score = np.asarray(pred['score'], dtype=float)
    sev_cut = float(np.nanquantile(
        np.asarray(g1.train_out['severity_margin'], dtype=float), SEVERE_Q))
    sev = np.asarray(pred['severity_margin'], dtype=float) >= sev_cut

    # ---- Gate 2a: reference windows from the train half only
    mu, sd = train.mean(axis=0), train.std(axis=0)
    sd = np.where(sd <= 1e-12, 1.0, sd)
    Ztr = (train - mu) / sd
    refs = [Ztr[a:a + W] for a in range(0, len(Ztr) - W + 1, W)][:MAX_REF_WINDOWS]
    diag = DirectStructuralDiagnosis(min_reference_windows=MIN_REF_WINDOWS,
                                     z_threshold=Z_THRESHOLD,
                                     min_axes_for_decision=MIN_AXES).fit(refs)
    Zte = (test - mu) / sd

    records, outcomes = [], []
    for t in range(N_TEST):
        if t + 1 < W:
            o = UNCOMPUTABLE
        else:
            v = diag.diagnose(Zte[t + 1 - W:t + 1])
            o = v.outcome
        outcomes.append(o)
        records.append(AlarmRecord(
            key=t, gate1_fired=bool(state[t] == 1), gate2a_outcome=o,
            gate1_severe=bool(state[t] == 1 and sev[t]),
            gate1_score=float(score[t]), axes_evaluated=7))

    arms = run_all_arms(records)

    # ---- labels enter only here, after every arm has run
    def eps_of(family):
        return [(s, s + EP_LEN - 1)
                for s in (dyn_starts if family == 1 else str_starts)]

    def capture(keys, family):
        ks = set(keys)
        return sum(1 for a, b in eps_of(family) if any(k in ks for k in range(a, b + 1)))

    g1_fired = [t for t in range(N_TEST) if state[t] == 1]
    g2a_dev = [t for t in range(N_TEST) if outcomes[t] == 'DEVIATION']

    per_family = {}
    for f, name in ((1, 'D_dyn_time_order'), (2, 'D_str_structural')):
        lab = (fam == f).astype(float)
        eps, _ = independent_episodes(lab, gap_tolerance=0)
        per_family[name] = {
            'n_episodes_constructed': len(eps_of(f)),
            'n_episodes_measured': len(eps),
            'capture_gate1': capture(g1_fired, f),
            'capture_gate2a': capture(g2a_dev, f),
            'n_gate1_frames_in_family': int(sum(1 for t in g1_fired if fam[t] == f)),
            'n_gate2a_frames_in_family': int(sum(1 for t in g2a_dev if fam[t] == f)),
        }

    summary = {
        'pre_registration': 'gate2_stage2_preregistration.md section 4',
        'params': {'seed': SEED, 'D': D, 'n_train': N_TRAIN, 'n_test': N_TEST,
                   'W': W, 'episode_len': EP_LEN,
                   'n_episodes_per_family': N_EP_PER_FAMILY, 'ar': AR,
                   'rank_keep': RANK_KEEP, 'z_threshold': Z_THRESHOLD,
                   'severe_quantile': SEVERE_Q, 'severity_cut': sev_cut},
        'gate1': {'n_fired': len(g1_fired),
                  'n_unknown_state2': int((state == 2).sum())},
        'gate2a': {'outcome_counts': {k: int(outcomes.count(k)) for k in
                                      set(outcomes)}},
        'per_family': per_family,
        'arms': {a: {**arms[a].budgets,
                     'n_suppressed': len(arms[a].suppressed),
                     'quadrants': arms[a].quadrant_counts,
                     'capture_D_dyn': capture(arms[a].notified, 1),
                     'capture_D_str': capture(arms[a].notified, 2)}
                 for a in ARMS},
        'elapsed_s': round(time.time() - t0, 1),
    }
    OUT.write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == '__main__':
    s = main()
    print(json.dumps({'gate1': s['gate1'], 'gate2a': s['gate2a'],
                      'per_family': s['per_family'], 'arms': s['arms'],
                      'elapsed_s': s['elapsed_s']}, indent=2))
