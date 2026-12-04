"""Phase 2A baseline control (plan §7): Phase 1 baseline configurations
fitted on each condition's pooled reference frames, evaluated on the common
evaluation set. A0 = Phase 1 baseline scores (fit on official train).

Usage::  python -m tests.smd.phase2a.baselines_phase2a
"""

from __future__ import annotations

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import multiprocessing as mp     # noqa: E402
import time                      # noqa: E402

import numpy as np               # noqa: E402
import pandas as pd              # noqa: E402
from sklearn.ensemble import IsolationForest   # noqa: E402

from tests.baselines.mspc_baselines import MSPCModel      # noqa: E402
from tests.smd.baselines import robust_z                   # noqa: E402
from tests.smd.paths import REPO_ROOT                      # noqa: E402
from tests.smd.phase2a import blocks as bk                 # noqa: E402
from tests.smd.phase2a.evaluate_phase2a import metrics_for  # noqa: E402
from tests.smd.smd_datasets import (label_events, load_labels,   # noqa: E402
                                    load_test, load_train, machine_ids)

OUT = REPO_ROOT / 'results' / 'smd_phase2a'
P1 = REPO_ROOT / 'results' / 'smd_phase1' / 'per_machine'
METHODS = ('robust_z', 'hotelling_t2', 'pca_spe', 'isolation_forest', 'gmm_likelihood_only')


def fit_score(ref, te):
    mu, sd = ref.mean(axis=0), ref.std(axis=0) + 1e-10
    zr, zt = (ref - mu) / sd, (te - mu) / sd
    out = {}
    f = robust_z(ref)
    out['robust_z'] = (f(ref), f(te))
    ms = MSPCModel().fit(zr)
    out['hotelling_t2'] = (ms.t2(zr), ms.t2(zt))
    out['pca_spe'] = (ms.spe(zr), ms.spe(zt))
    iso = IsolationForest(n_estimators=100, max_samples='auto', random_state=0).fit(zr)
    out['isolation_forest'] = (-iso.score_samples(zr), -iso.score_samples(zt))
    return out


def run_machine(m):
    mi = machine_ids().index(m)
    sp = bk.machine_split(mi, m)
    tr, te = load_train(m), load_test(m)
    y = load_labels(m).astype(int)
    em = bk.eval_mask(sp)
    en = em & (y == 0)
    events = label_events(y)
    rows = []
    for cond in ('A0', 'A1', 'A2'):
        t0 = time.perf_counter()
        if cond == 'A0':
            b = np.load(P1 / f'{m}_baselines.npz')
            scores = {k: (b[f'{k}_train'], b[f'{k}_test']) for k in METHODS}
        else:
            src = {'train': tr, 'test': te}
            ref = np.vstack([src[s][a:c] for s, a, c in bk.select(sp, cond)])
            scores = fit_score(ref, te)
            p = np.load(OUT / 'per_machine' / f'{m}_{cond}_nsad.npz')
            scores['gmm_likelihood_only'] = (-p['ref_log_likelihood'], -p['test_log_likelihood'])
        sec = time.perf_counter() - t0
        for meth in METHODS:
            s_ref, s_te = scores[meth]
            thr = float(np.percentile(s_ref, 99.0))
            r = dict(machine=m, condition=cond, method=meth, threshold=thr,
                     ref_flag_rate=float((s_ref > thr).mean()), seconds_all_methods=sec)
            r.update(metrics_for(s_te > thr, s_te, y, em, en, events))
            rows.append(r)
    print(m, 'baselines done', flush=True)
    return rows


def main():
    ctx = mp.get_context('spawn')
    with ctx.Pool(4) as pool:
        res = pool.map(run_machine, machine_ids())
    df = pd.DataFrame([r for rr in res for r in rr])
    df.to_csv(OUT / 'baseline_comparison.csv', index=False)
    agg = df.groupby(['method', 'condition']).agg(
        auroc_median=('auroc', 'median'), auprc_median=('auprc', 'median'),
        f1_median=('f1', 'median'), fa_median=('fa_per_10k_normal', 'median'),
        events_detected=('events_detected', 'sum'),
        eqfar1_event_det_median=('eqfar1_event_detection_rate', 'median'))
    agg.to_csv(OUT / 'baseline_summary.csv')
    print(agg.to_string())


if __name__ == '__main__':
    main()
