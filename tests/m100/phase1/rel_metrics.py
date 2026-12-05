"""M100 Phase 1 — relational residual metrics per relation and node (plan §6.4).

Usage::  python -m tests.m100.phase1.rel_metrics
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tests.m100.phase1 import conditions as C
from tests.m100.phase1 import data_p1 as dp


def main():
    D = dp.load_all()
    res, cal, rel = C.fit_adapters(D)
    diag = pd.DataFrame(rel.diag)
    rows = []
    for n in dp.NODES:
        d = D[n]
        for per in ('ref', 'cal', 'eval'):
            m = d.nc.values & (d.period.values == per)
            if not m.any():
                continue
            R = rel.residuals(d.loc[m, dp.FEATS], n)
            for name in R.columns:
                v = R[name].values
                g = diag[(diag.relation == name) & (diag.node == n)]
                rows.append(dict(relation=name, node=n, period=per, frames=int(m.sum()),
                                 mean=float(np.mean(v)), sd=float(np.std(v)),
                                 median=float(np.median(v)),
                                 iqr=float(np.subtract(*np.percentile(v, [75, 25]))),
                                 p01=float(np.percentile(v, 1)), p99=float(np.percentile(v, 99)),
                                 frac_abs_gt3=float(np.mean(np.abs(v) > 3)),
                                 identifiable=bool(g.identifiable.iloc[0]) if len(g) else None,
                                 within_r2_node=float(g.within_r2_node.iloc[0]) if len(g) else np.nan,
                                 sigma=rel.sigma[name]))
    M = pd.DataFrame(rows)
    M.to_csv(dp.RES / 'relational_residual_metrics.csv', index=False)
    pd.set_option('display.width', 250)
    print(M.groupby(['relation', 'period'])[['mean', 'sd', 'iqr', 'frac_abs_gt3']].median().round(3).to_string())
    print()
    print(diag.groupby('relation')[[c for c in diag.columns if c.startswith('identifiable')
                                    or c.startswith('range_over_resolution')
                                    or c == 'within_r2_node' or c == 'predictor_corr_within']]
          .mean(numeric_only=True).round(3).to_string())
    print()
    print(diag[['relation', 'node'] + [c for c in diag.columns if c.startswith('beta_shared')]]
          .drop_duplicates('relation').to_string())


if __name__ == '__main__':
    main()
