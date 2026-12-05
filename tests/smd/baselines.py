"""SMD Phase 1 — lightweight baselines under the identical Train/Test protocol.

Frozen in plan §6.5. Every model and threshold is fitted on the official
train half; threshold = 99th percentile of the in-sample train score.
Scores are computed and saved for all machines BEFORE labels are read.

Also the registered secondary S1 (guardrail unknown channel): existing
opt-in high-d support path (PCA 90% on first 60% of train, BIC GMM,
0.5th-percentile floor on the held-out last 40% of train).

Usage::  python -m tests.smd.baselines
"""

from __future__ import annotations

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import json            # noqa: E402
import time            # noqa: E402

import numpy as np     # noqa: E402
import pandas as pd    # noqa: E402
from sklearn.decomposition import PCA            # noqa: E402
from sklearn.ensemble import IsolationForest     # noqa: E402

from lambda3_detector.regime import RegimeAwareDetector   # noqa: E402
from tests.baselines.mspc_baselines import MSPCModel      # noqa: E402
from tests.smd.metrics import channel_metrics             # noqa: E402
from tests.smd.paths import PER_MACHINE, RESULTS          # noqa: E402
from tests.smd.smd_datasets import (label_events, load_test,   # noqa: E402
                                    load_train, machine_ids)

Q = 99.0


def robust_z(tr):
    med = np.median(tr, axis=0)
    scale = 1.4826 * np.median(np.abs(tr - med), axis=0)
    sd = tr.std(axis=0)
    scale = np.where(scale > 0, scale, np.where(sd > 0, sd, 1e-10))
    return lambda X: np.max(np.abs(X - med) / scale, axis=1)


def s1_guardrail(ztr):
    """Existing opt-in floor path, applied through RegimeAwareDetector's own
    _fit_gmm_adaptive (same BIC/K rules)."""
    n_fit = int(0.6 * len(ztr))
    fit_part, floor_part = ztr[:n_fit], ztr[n_fit:]
    pca = PCA(n_components=0.90, svd_solver='full').fit(fit_part)
    helper = RegimeAwareDetector(K='auto', K_max=5, random_state=0)
    gmm, K, _ = helper._fit_gmm_adaptive(pca.transform(fit_part))
    ll_floor_part = gmm.score_samples(pca.transform(floor_part))
    floor = float(np.percentile(ll_floor_part, 0.5))
    q75, q25 = np.percentile(ll_floor_part, [75, 25])
    iqr = abs(q75 - q25) + 1e-12
    margin = lambda X: (floor - gmm.score_samples(pca.transform(X))) / iqr
    return margin, dict(K=int(K), dims=int(pca.n_components_), floor=floor)


def score_machine(m):
    tr, te = load_train(m), load_test(m)
    mu, sd = tr.mean(axis=0), tr.std(axis=0) + 1e-10
    z = lambda X: (X - mu) / sd
    ztr, zte = z(tr), z(te)
    out, info, t = {}, {}, {}
    t0 = time.perf_counter()
    f = robust_z(tr)
    out['robust_z'] = (f(tr), f(te))
    t['robust_z'] = time.perf_counter() - t0
    t0 = time.perf_counter()
    mspc = MSPCModel().fit(ztr)
    out['hotelling_t2'] = (mspc.t2(ztr), mspc.t2(zte))
    out['pca_spe'] = (mspc.spe(ztr), mspc.spe(zte))
    info['pca_k'] = mspc.k
    t['mspc'] = time.perf_counter() - t0
    t0 = time.perf_counter()
    iso = IsolationForest(n_estimators=100, max_samples='auto',
                          random_state=0).fit(ztr)
    out['isolation_forest'] = (-iso.score_samples(ztr), -iso.score_samples(zte))
    t['isolation_forest'] = time.perf_counter() - t0
    p = np.load(PER_MACHINE / f'{m}_nsad.npz')
    out['gmm_likelihood_only'] = (-p['train_log_likelihood'], -p['test_log_likelihood'])
    t0 = time.perf_counter()
    mg, info['s1'] = s1_guardrail(ztr)
    out['S1_guardrail_unknown'] = (mg(ztr), mg(zte))
    t['S1'] = time.perf_counter() - t0
    return out, info, t


def main():
    scores = {}
    for m in machine_ids():
        out, info, t = score_machine(m)
        thr = {}
        save = {}
        for b, (s_tr, s_te) in out.items():
            if b == 'S1_guardrail_unknown':
                thr[b] = 0.0                   # margin > 0  <=> ll < floor (0.5%)
            else:
                thr[b] = float(np.percentile(s_tr, Q))
            save[f'{b}_test'] = s_te
            save[f'{b}_train'] = s_tr
        np.savez_compressed(PER_MACHINE / f'{m}_baselines.npz', **save)
        scores[m] = (out, thr, info, t)
        print(m, 'scored', {k: round(v, 1) for k, v in t.items()}, flush=True)

    # ---- labels only after every baseline score is saved ----------------
    from tests.smd.smd_datasets import load_labels
    rows = []
    for m, (out, thr, info, t) in scores.items():
        y = load_labels(m)
        ev = label_events(y)
        for b, (s_tr, s_te) in out.items():
            alarm = s_te > thr[b]
            r = dict(machine=m, method=b, threshold=thr[b],
                     train_flag_rate=float((s_tr > thr[b]).mean()))
            r.update(channel_metrics(alarm, s_te, y, ev))
            rows.append(r)
        # NSAD channels for side-by-side
        p = np.load(PER_MACHINE / f'{m}_nsad.npz')
        for name, alarm, sc in (
                ('NSAD_A_binary', p['test_binary'].astype(bool), p['test_score']),
                ('NSAD_B_unknown', p['test_unknown_mask'].astype(bool),
                 p['test_severity_margin']),
                ('NSAD_C_state_nonzero', p['test_state'] != 0, None)):
            r = dict(machine=m, method=name, threshold=np.nan,
                     train_flag_rate=float(
                         (p['train_state'] != 0).mean() if 'C_' in name else
                         p['train_binary'].mean() if 'A_' in name else
                         p['train_unknown_mask'].mean()))
            r.update(channel_metrics(alarm, sc, y, ev))
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / 'baseline_comparison.csv', index=False)
    agg = df.groupby('method').agg(
        auroc_median=('auroc', 'median'), auprc_median=('auprc', 'median'),
        f1_median=('f1', 'median'), f1_mean=('f1', 'mean'),
        mcc_median=('mcc', 'median'),
        far_median=('fa_per_10k_normal', 'median'),
        event_det_median=('event_detection_rate', 'median'),
        events_detected=('events_detected', 'sum'), n_events=('n_events', 'sum'),
        delay_median=('delay_median', 'median'),
        pa_f1_ref_median=('pa_f1_reference_only', 'median'))
    agg['event_det_micro'] = agg.events_detected / agg.n_events
    agg.to_csv(RESULTS / 'baseline_summary.csv')
    meta = {m: dict(info=v[2], seconds=v[3]) for m, v in scores.items()}
    (RESULTS / 'baseline_meta.json').write_text(json.dumps(meta, indent=1, default=float))
    print(agg.to_string())


if __name__ == '__main__':
    main()
