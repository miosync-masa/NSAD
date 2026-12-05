"""M100 Phase 1 — §8 GMM-only diagnostics and §9 thresholds for the five M1 conditions.

Light diagnostics before any full NSAD validation: the GMM of the frozen core only
(`RegimeAwareDetector._fit_gmm_adaptive`, K='auto', K_max=5, min 50 frames per cluster),
the in-sample floor T0 and the independent calibration floor T1.

Usage::  python -m tests.m100.phase1.gmm_diag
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
from tests.smd.nsad_wrapper import FROZEN_CONFIG

RUNS = [('M1-I', 'all'), ('M1-A', 'compact'), ('M1-B', 'compact'),
        ('M1-C1', 'compact'), ('M1-C2', 'compact'),
        ('M1-A', 'matched'), ('M1-B', 'matched'), ('M1-C1', 'matched'), ('M1-C2', 'matched')]
FLOOR_PCT = FROZEN_CONFIG['unknown_ll_percentile']       # 0.5


def _det():
    cfg = {k: v for k, v in FROZEN_CONFIG.items()}
    return RegimeAwareDetector(**cfg)


def fit_gmm(blocks: list):
    """Pooled z-normalisation + adaptive GMM, exactly as block_nsad.fit_blocks steps 2-3."""
    X = np.vstack(blocks)
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-10
    Z = (X - mu) / sd
    det = _det()
    gmm, K, bic = det._fit_gmm_adaptive(Z)
    return dict(mu=mu, sd=sd, gmm=gmm, K=int(K), bic={int(k): float(v) for k, v in bic.items()},
                ll=gmm.score_samples(Z), labels=gmm.predict(Z), n=len(Z))


def period_frames(D, cond, cal, rel, period, nodes=dp.NODES):
    """Normal-candidate frames of `period` per node, as condition matrices."""
    out = {}
    for n in nodes:
        d = D[n]
        m = d.nc.values & (d.period.values == period)
        out[n] = C.matrix(cond, d.loc[m, dp.FEATS], n, cal, rel) if m.any() else np.empty((0, 0))
    return out


def score(M, X):
    if len(X) == 0:
        return np.empty(0)
    return M['gmm'].score_samples((X - M['mu']) / M['sd'])


def main():
    t0 = time.time()
    D = dp.load_all()
    res, cal, rel = C.fit_adapters(D)
    pd.DataFrame([dict(node=n, feature=f, median=cal[n].median[f], iqr=cal[n].iqr[f],
                       scale=cal[n].scale[f], resolution=res[f], iqr_below_resolution=cal[n].floored[f],
                       n_frames=cal[n].n_frames, source=cal[n].source)
                  for n in dp.NODES for f in dp.FEATS]).to_csv(
        dp.RES / 'node_calibration_parameters.csv', index=False)
    pd.DataFrame(rel.diag).to_csv(dp.RES / 'relational_model_parameters.csv', index=False)
    dp.save_json(dict(beta=rel.beta, alpha=rel.alpha, alpha_pop=rel.alpha_pop, sigma=rel.sigma),
                 dp.RES / 'relational_model_fit.json')

    sel_all = C.budget(D, 'all')
    sel_cmp = C.budget(D, 'compact')
    C.block_manifest(D, sel_all).assign(budget='all').to_csv(dp.RES / 'reference_block_manifest.csv', index=False)
    C.block_manifest(D, sel_cmp).assign(budget='compact').to_csv(
        dp.RES / 'reference_block_manifest.csv', mode='a', header=False, index=False)

    rows, comp, models, sels = [], [], {}, {}
    for cond, bud in RUNS:
        sel = sels[(cond, bud)] = sel_cmp if bud == 'compact' else sel_all
        if cond == 'M1-I':
            per_node = {}
            for n in dp.NODES:
                bl = C.frames(D, {n: sel[n]}, cond, cal, rel, nodes=[n])
                per_node[n] = fit_gmm(bl)
            models[(cond, bud)] = per_node
        else:
            models[(cond, bud)] = fit_gmm(C.frames(D, sel, cond, cal, rel))
        print(f'{cond}/{bud} fitted  {time.time()-t0:.0f}s', flush=True)

    for (cond, bud), M in models.items():
        sel = sels[(cond, bud)]
        cal_f = period_frames(D, cond, cal, rel, 'cal')
        ev_f = period_frames(D, cond, cal, rel, 'eval')
        if cond == 'M1-I':
            ll_ref = np.concatenate([M[n]['ll'] for n in dp.NODES])
            lab = np.concatenate([M[n]['labels'] for n in dp.NODES])
            nid = np.concatenate([np.full(M[n]['n'], n) for n in dp.NODES])
            K = {n: M[n]['K'] for n in dp.NODES}
            llc = {n: score(M[n], cal_f[n]) for n in dp.NODES}
            lle = {n: score(M[n], ev_f[n]) for n in dp.NODES}
            T0 = {n: float(np.percentile(M[n]['ll'], FLOOR_PCT)) for n in dp.NODES}
            T1 = {n: (float(np.percentile(llc[n], FLOOR_PCT)) if len(llc[n]) else float('nan'))
                  for n in dp.NODES}
            bic = {n: M[n]['bic'] for n in dp.NODES}
        else:
            ll_ref, lab, M0 = M['ll'], M['labels'], M
            nid = np.concatenate([np.full(sum(b - a for a, b in sel[n]), n) for n in dp.NODES])
            llc = {n: score(M0, cal_f[n]) for n in dp.NODES}
            lle = {n: score(M0, ev_f[n]) for n in dp.NODES}
            t0_ = float(np.percentile(ll_ref, FLOOR_PCT))
            allc = np.concatenate([llc[n] for n in dp.NODES if len(llc[n])])
            t1_ = float(np.percentile(allc, FLOOR_PCT))
            T0 = {n: t0_ for n in dp.NODES}
            T1 = {n: t1_ for n in dp.NODES}
            K = {n: M['K'] for n in dp.NODES}
            bic = {n: M['bic'] for n in dp.NODES}
        # regime x node composition and NMI with node id
        if len(nid) == len(lab):
            comp.append(pd.crosstab(pd.Series(lab, name='regime'), pd.Series(nid, name='node')).assign(
                condition=cond, budget=bud).reset_index())
            nmi_node = float(nmi(nid, lab))
        else:
            nmi_node = float('nan')
        for n in dp.NODES:
            rows.append(dict(
                condition=cond, budget=bud, node=n, K=K[n],
                ref_frames=int(sum(b - a for a, b in sel[n])),
                cal_frames=int(len(llc[n])), eval_frames=int(len(lle[n])),
                ll_ref_mean=float(np.mean(ll_ref)) if cond != 'M1-I' else float(np.mean(M[n]['ll'])),
                ll_cal_mean=float(np.mean(llc[n])) if len(llc[n]) else float('nan'),
                ll_eval_mean=float(np.mean(lle[n])) if len(lle[n]) else float('nan'),
                T0=T0[n], T1=T1[n],
                unknown_cal_T0=float(np.mean(llc[n] < T0[n])) if len(llc[n]) else float('nan'),
                unknown_eval_T0=float(np.mean(lle[n] < T0[n])) if len(lle[n]) else float('nan'),
                unknown_eval_T1=float(np.mean(lle[n] < T1[n])) if len(lle[n]) else float('nan'),
                nmi_regime_node=nmi_node,
                calibration_gap=(float(np.mean(llc[n])) - (float(np.mean(M[n]['ll'])) if cond == 'M1-I'
                                                           else float(np.mean(ll_ref))))
                if len(llc[n]) else float('nan'),
                bic=json.dumps(bic[n])))
    d = pd.DataFrame(rows)
    d.to_csv(dp.RES / 'gmm_diagnostics_node.csv', index=False)
    pd.concat(comp).to_csv(dp.RES / 'regime_node_composition.csv', index=False)
    agg = d.groupby(['condition', 'budget']).agg(
        K_median=('K', 'median'), nmi=('nmi_regime_node', 'first'),
        unknown_eval_T1_pooled=('unknown_eval_T1', 'mean'),
        unknown_eval_T1_worst=('unknown_eval_T1', 'max'),
        unknown_eval_T0_pooled=('unknown_eval_T0', 'mean'),
        unknown_cal_T0_pooled=('unknown_cal_T0', 'mean'),
        cal_gap_mean=('calibration_gap', 'mean'), ref_frames=('ref_frames', 'sum')).reset_index()
    agg.to_csv(dp.RES / 'gmm_diagnostics_summary.csv', index=False)
    print(agg.round(4).to_string(), flush=True)
    print(f'total {time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
