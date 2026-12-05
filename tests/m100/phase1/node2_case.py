"""M100 Phase 1 — §12 power-down and recovery (node 2, and every power-off-like episode).

For each power-off-like episode: the power, cooling, thermal and missingness state before, during
and after it; when the Nagios label returns to OK; and when the shared structural deviation
returns below the unknown floor (4 consecutive frames, the §11 persistence rule). Descriptive: no
cause is assigned, and a power-off is an operational action as often as a fault.

Usage::  python -m tests.m100.phase1.node2_case
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tests.m100.phase1 import conditions as C
from tests.m100.phase1 import data_p1 as dp
from tests.m100.phase1.gmm_diag import FLOOR_PCT, fit_gmm, score

PRE = POST = 48            # frames (12 h) around the episode
PERSIST = 4
WATCH = ['total_power', 'ps0_input_power', 'fan_rpm_mean', 'fan_disk_power', 'ambient',
         'cpu0_core_temp_mean', 'gpu_core_temp_mean', 'dimm_temp_mean']


def main():
    D = dp.load_all()
    res, cal, rel = C.fit_adapters(D)
    sel = C.budget(D, 'compact')
    M = fit_gmm(C.frames(D, sel, 'M1-B', cal, rel))
    T0 = float(np.percentile(M['ll'], FLOOR_PCT))
    rows = []
    for n in dp.NODES:
        d = D[n]
        ll = np.full(len(d), np.nan)
        ok = d.core_ok.values
        ll[ok] = score(M, C.matrix('M1-B', d.loc[ok, dp.FEATS], n, cal, rel))
        unk = np.where(np.isnan(ll), True, ll < T0)
        for k, (a, b) in enumerate(dp.runs(d.power_off_like.values)):
            pre = slice(max(0, a - PRE), a)
            post = slice(b, min(len(d), b + POST))
            r = dict(node=n, episode=k, start=d.index[a], end=d.index[b - 1], frames=b - a,
                     hours=(b - a) * .25, period=d.period.values[a])
            for c in WATCH:
                v = d[c].values
                r[f'{c}_pre'] = float(np.nanmedian(v[pre])) if pre.stop > pre.start else np.nan
                r[f'{c}_during'] = float(np.nanmedian(v[a:b]))
                r[f'{c}_post'] = float(np.nanmedian(v[post])) if post.stop > post.start else np.nan
            r['missing_frac_during'] = float(np.mean(~ok[a:b]))
            r['missing_frac_post12h'] = float(np.mean(~ok[post]))
            lab = d.label.values
            r['label_before'] = float(lab[a - 1]) if a else np.nan
            r['label_during_mode'] = (pd.Series(lab[a:b]).mode().iloc[0]
                                      if pd.notna(pd.Series(lab[a:b])).any() else np.nan)
            nxt = np.flatnonzero(lab[b:] == 0)
            r['label_ok_after_h'] = float(nxt[0] * .25) if len(nxt) else np.nan
            # structural recovery: 4 consecutive scorable frames at or above the floor
            tail = ~unk[b:] & ok[b:]
            rr = [(x, y) for x, y in dp.runs(tail) if y - x >= PERSIST]
            r['structural_recovery_h'] = float(rr[0][0] * .25) if rr else np.nan
            r['ll_during_median'] = float(np.nanmedian(ll[a:b]))
            r['ll_post_median'] = float(np.nanmedian(ll[post]))
            r['T0'] = T0
            rows.append(r)
    R = pd.DataFrame(rows)
    R.to_csv(dp.RES / 'power_off_recovery.csv', index=False)
    pd.set_option('display.width', 300)
    cols = ['node', 'episode', 'start', 'hours', 'period', 'total_power_pre', 'total_power_during',
            'total_power_post', 'fan_rpm_mean_during', 'cpu0_core_temp_mean_during',
            'missing_frac_during', 'label_before', 'label_ok_after_h', 'structural_recovery_h']
    print(R[R.node == 2][cols].round(2).to_string())
    print()
    print(R.groupby('period').agg(episodes=('hours', 'size'), hours=('hours', 'sum'),
                                  label_ok_after_h=('label_ok_after_h', 'median'),
                                  structural_recovery_h=('structural_recovery_h', 'median'),
                                  missing=('missing_frac_during', 'mean')).round(2).to_string())
    print(f"\nepisodes where the structural score recovers before the Nagios label: "
          f"{int((R.structural_recovery_h < R.label_ok_after_h).sum())} of "
          f"{int(R[['structural_recovery_h', 'label_ok_after_h']].notna().all(axis=1).sum())} comparable")


if __name__ == '__main__':
    main()
