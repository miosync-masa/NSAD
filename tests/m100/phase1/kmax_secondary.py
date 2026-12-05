"""M100 Phase 1 — §8 secondary experiment: is the K='auto' selection capped by K_max=5?

The primary runs all selected K = K_max = 5 for the shared conditions, so the cap was hit. This
secondary run repeats the GMM-only diagnostics with K_max = 10 and 20 for the compact shared
conditions, with everything else unchanged. K is never chosen using labels.

Usage::  python -m tests.m100.phase1.kmax_secondary
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import normalized_mutual_info_score as nmi

from lambda3_detector.regime import RegimeAwareDetector
from tests.m100.phase1 import conditions as C
from tests.m100.phase1 import data_p1 as dp
from tests.m100.phase1.gmm_diag import FLOOR_PCT
from tests.smd.nsad_wrapper import FROZEN_CONFIG

KMAXES = (5, 10, 20)
CONDS = ('M1-A', 'M1-B', 'M1-C1', 'M1-C2')


def fit(blocks, k_max):
    X = np.vstack(blocks)
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-10
    Z = (X - mu) / sd
    cfg = dict(FROZEN_CONFIG); cfg['K_max'] = k_max
    det = RegimeAwareDetector(**cfg)
    gmm, K, bic = det._fit_gmm_adaptive(Z)
    return dict(mu=mu, sd=sd, gmm=gmm, K=int(K), bic={int(a): float(b) for a, b in bic.items()},
                ll=gmm.score_samples(Z), labels=gmm.predict(Z))


def main():
    t0 = time.time()
    D = dp.load_all()
    res, cal, rel = C.fit_adapters(D)
    sel = C.budget(D, 'compact')
    rows = []
    for cond in CONDS:
        blocks = C.frames(D, sel, cond, cal, rel)
        nid = np.concatenate([np.full(sum(b - a for a, b in sel[n]), n) for n in dp.NODES])
        for k_max in KMAXES:
            M = fit(blocks, k_max)
            T0 = float(np.percentile(M['ll'], FLOOR_PCT))
            cl, unk = [], []
            for n in dp.NODES:
                d = D[n]
                for per, acc in (('cal', cl), ('eval', unk)):
                    m = d.nc.values & (d.period.values == per)
                    if m.any():
                        X = C.matrix(cond, d.loc[m, dp.FEATS], n, cal, rel)
                        acc.append((n, M['gmm'].score_samples((X - M['mu']) / M['sd'])))
            T1 = float(np.percentile(np.concatenate([v for _, v in cl]), FLOOR_PCT))
            per_node = [float(np.mean(v < T1)) for _, v in unk]
            sizes = np.bincount(M['labels'], minlength=M['K'])
            rows.append(dict(condition=cond, K_max=k_max, K_selected=M['K'],
                             bic_min_K=min(M['bic'], key=M['bic'].get),
                             capped=bool(M['K'] == k_max),
                             smallest_cluster=int(sizes.min()), largest_cluster=int(sizes.max()),
                             nmi_regime_node=float(nmi(nid, M['labels'])),
                             T0=T0, T1=T1,
                             unknown_eval_T1_mean=float(np.mean(per_node)),
                             unknown_eval_T1_worst=float(np.max(per_node)),
                             bic=json.dumps(M['bic'])))
            print(rows[-1]['condition'], k_max, '->K', M['K'], 'nmi %.3f' % rows[-1]['nmi_regime_node'],
                  'unk %.4f' % rows[-1]['unknown_eval_T1_mean'], f'{time.time()-t0:.0f}s', flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(dp.RES / 'kmax_secondary.csv', index=False)
    pd.set_option('display.width', 250)
    print(d[['condition', 'K_max', 'K_selected', 'capped', 'smallest_cluster', 'nmi_regime_node',
             'unknown_eval_T1_mean', 'unknown_eval_T1_worst']].round(4).to_string())


if __name__ == '__main__':
    main()
