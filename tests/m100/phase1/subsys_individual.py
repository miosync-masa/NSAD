"""M100 Phase 1 — §11 comparison: per-node individual-history subsystem GMMs.

Same subsystems, thresholds and persistence rule as `subsystems.py`, but each node's reference is
its own full reference blocks instead of the shared compact budget. This isolates how much of a
subsystem's apparent deviation is absorbed when the node's own history is the reference.

Usage::  python -m tests.m100.phase1.subsys_individual
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from tests.m100.phase1 import conditions as C
from tests.m100.phase1 import data_p1 as dp
from tests.m100.phase1.gmm_diag import fit_gmm
from tests.m100.phase1.subsystems import PERSIST, SUBSYS, THR_PCT, _mat, episodes


def main():
    t0 = time.time()
    D = dp.load_all()
    res, cal, rel = C.fit_adapters(D)
    sel = C.budget(D, 'all')
    rows = []
    for n in dp.NODES:
        d = D[n]
        ev = d.period.values == 'eval'
        for sub in SUBSYS:
            M = fit_gmm([_mat(sub, d.iloc[a:b], n, cal, rel) for a, b in sel[n]])
            m = d.nc.values & (d.period.values == 'cal')
            if not m.any():
                continue
            X = _mat(sub, d.loc[m, dp.FEATS], n, cal, rel)
            cl = -M['gmm'].score_samples((X - M['mu']) / M['sd'])
            med = float(np.median(cl))
            iqr = float(np.subtract(*np.percentile(cl, [75, 25]))) or 1.0
            thr = float((np.percentile(cl, THR_PCT) - med) / iqr)
            ok = d.loc[ev, SUBSYS[sub] if sub != 'Relational' else dp.FEATS].notna().all(axis=1).values
            s = np.full(int(ev.sum()), np.nan)
            if ok.any():
                Xe = _mat(sub, d.loc[ev, dp.FEATS][ok], n, cal, rel)
                s[ok] = (-M['gmm'].score_samples((Xe - M['mu']) / M['sd']) - med) / iqr
            eps = episodes(np.nan_to_num(s, nan=-np.inf) > thr)
            rows.append(dict(node=n, subsystem=sub, reference='individual_history', K=M['K'],
                             ref_frames=int(sum(b - a for a, b in sel[n])), threshold=thr,
                             episodes=len(eps), hours=sum(b - a for a, b in eps) * .25,
                             depth_max=float(np.nanmax(s)) if np.isfinite(s).any() else np.nan,
                             flagged_frac=float(np.mean(np.nan_to_num(s, nan=-np.inf) > thr))))
        print(f'node {n} done {time.time()-t0:.0f}s', flush=True)
    I = pd.DataFrame(rows)
    sh = pd.read_csv(dp.RES / 'subsystem_deviation_scores.csv')
    sh_g = sh.groupby(['node', 'subsystem']).agg(episodes_shared=('episode', 'size'),
                                                hours_shared=('persistence_h', 'sum'),
                                                depth_shared=('depth_max', 'max')).reset_index()
    out = I.merge(sh_g, on=['node', 'subsystem'], how='outer')
    out.to_csv(dp.RES / 'subsystem_individual_vs_shared.csv', index=False)
    pd.set_option('display.width', 250)
    print(out.groupby('subsystem')[['episodes', 'episodes_shared', 'hours', 'hours_shared']]
          .sum().round(1).to_string())
    print()
    print(out[out.node == 7][['subsystem', 'K', 'episodes', 'episodes_shared', 'hours',
                              'hours_shared', 'depth_max', 'depth_shared']].round(2).to_string())


if __name__ == '__main__':
    main()
