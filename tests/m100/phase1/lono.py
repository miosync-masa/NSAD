"""M100 Phase 1 — §10 leave-one-node-out transfer (M2) and the calibration ladder.

16 folds. The shared GMM is fitted on the 15 training nodes only (compact budget restricted to
them); the held-out node contributes no frame to the fit. Only offset/scale (M1-B) and the
relational intercepts (M1-C2) of the target are estimated, from the declared budget:

  zero-shot : population median of the 15 training nodes' parameters, no target data at all
  few-shot  : the target's earliest reference-period normal-candidate frames, 24 h / 72 h / 7 d / 30 d

No GMM refit, no slope change, no threshold tuned on the target.

Usage::  python -m tests.m100.phase1.lono
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from tests.m100.phase1 import conditions as C
from tests.m100.phase1 import data_p1 as dp
from tests.m100.phase1.gmm_diag import FLOOR_PCT, fit_gmm, score

LADDER = [('zero_shot', 0), ('24h', 96), ('72h', 288), ('7d', 672), ('30d', 2880)]
CONDS = ('M1-B', 'M1-C2')


def pop_median_calibration(cal: dict, nodes, res) -> dp.NodeCalibration:
    med = {f: float(np.median([cal[n].median[f] for n in nodes])) for f in dp.FEATS}
    iqr = {f: float(np.median([cal[n].iqr[f] for n in nodes])) for f in dp.FEATS}
    scale = {f: max(iqr[f], res[f]) for f in dp.FEATS}
    return dp.NodeCalibration(-1, med, scale, iqr, {f: iqr[f] < res[f] for f in dp.FEATS},
                              0, 'population_median_of_training_nodes')


def head_frames(d: pd.DataFrame, k: int) -> pd.DataFrame:
    """The target's earliest k reference-period normal-candidate frames (whole frames, in time
    order, never crossing into guard/cal/eval)."""
    m = d.nc.values & (d.period.values == 'ref')
    X = d.loc[m, dp.FEATS]
    return X.iloc[:k]


def main():
    t0 = time.time()
    D = dp.load_all()
    res, cal_full, rel_full = C.fit_adapters(D)
    sel_cmp = C.budget(D, 'compact')
    rows = []
    for target in dp.NODES:
        tr = [n for n in dp.NODES if n != target]
        # shared adapters re-estimated WITHOUT the target node
        ref_tr = C.ref_normal(D, tr)
        cal_tr = {n: dp.calibrate_node(n, ref_tr[n], res, 'reference_normal_candidates') for n in tr}
        rel_tr = dp.fit_relational(ref_tr, res)
        pop = pop_median_calibration(cal_tr, tr, res)
        d = D[target]
        ev_m = d.nc.values & (d.period.values == 'eval')
        ev_X = d.loc[ev_m, dp.FEATS]
        for cond in CONDS:
            M = fit_gmm(C.frames(D, {n: sel_cmp[n] for n in tr}, cond, cal_tr, rel_tr, nodes=tr))
            # T1 from the training nodes' calibration period only
            llc = []
            for n in tr:
                m = D[n].nc.values & (D[n].period.values == 'cal')
                if m.any():
                    llc.append(score(M, C.matrix(cond, D[n].loc[m, dp.FEATS], n, cal_tr, rel_tr)))
            T1 = float(np.percentile(np.concatenate(llc), FLOOR_PCT))
            T0 = float(np.percentile(M['ll'], FLOOR_PCT))
            for name, k in LADDER:
                if k == 0:
                    cb, ab, avail = {target: pop}, None, 0
                else:
                    H = head_frames(d, k)
                    avail = len(H)
                    if avail < k:
                        rows.append(dict(condition=cond, target_node=target, budget=name,
                                         budget_frames=k, frames_available=avail, K=M['K'],
                                         status='insufficient_calibration_data',
                                         reason=f'only {avail} reference normal-candidate frames'))
                        continue
                    c0 = dp.calibrate_node(target, H, res, f'few_shot_{name}')
                    cb = {target: c0}
                    ab = rel_tr.node_alpha(H) if cond == 'M1-C2' else None
                if len(ev_X) == 0:
                    rows.append(dict(condition=cond, target_node=target, budget=name, budget_frames=k,
                                     frames_available=avail, K=M['K'], status='no_eval_normal_candidate',
                                     reason='node has no evaluation-period normal candidate'))
                    continue
                Xe = C.matrix(cond, ev_X, target, cb, rel_tr, ab)
                ll = score(M, Xe)
                rows.append(dict(condition=cond, target_node=target, budget=name, budget_frames=k,
                                 variant='offset_and_scale', frames_available=avail, K=M['K'],
                                 status='ok', reason='', eval_frames=int(len(ll)), T0=T0, T1=T1,
                                 ll_mean=float(ll.mean()),
                                 unknown_T0=float(np.mean(ll < T0)),
                                 unknown_T1=float(np.mean(ll < T1))))
                if k > 0:
                    # secondary: offset from the few-shot window, scale from the training population
                    c2 = dp.NodeCalibration(target, c0.median, pop.scale, pop.iqr, pop.floored,
                                            c0.n_frames, f'few_shot_offset_only_{name}')
                    ll2 = score(M, C.matrix(cond, ev_X, target, {target: c2}, rel_tr, ab))
                    rows.append(dict(condition=cond, target_node=target, budget=name, budget_frames=k,
                                     variant='offset_only', frames_available=avail, K=M['K'],
                                     status='ok', reason='', eval_frames=int(len(ll2)), T0=T0, T1=T1,
                                     ll_mean=float(ll2.mean()),
                                     unknown_T0=float(np.mean(ll2 < T0)),
                                     unknown_T1=float(np.mean(ll2 < T1))))
        print(f'fold node {target} done {time.time()-t0:.0f}s', flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(dp.RES / 'leave_one_node_out.csv', index=False)
    ok = out[out.status == 'ok']
    lad = ok.groupby(['condition', 'variant', 'budget']).agg(
        folds=('target_node', 'nunique'), unknown_T1_mean=('unknown_T1', 'mean'),
        unknown_T1_worst=('unknown_T1', 'max'), unknown_T0_mean=('unknown_T0', 'mean')).reset_index()
    lad.to_csv(dp.RES / 'calibration_ladder.csv', index=False)
    print(lad.round(4).to_string())
    print(out[out.status != 'ok'][['condition', 'target_node', 'budget', 'status', 'reason']].to_string())
    print(f'total {time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
