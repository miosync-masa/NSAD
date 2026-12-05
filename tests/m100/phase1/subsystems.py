"""M100 Phase 1 — §11 subsystem structural-deviation scores (M3).

One GMM per subsystem on the calibrated (M1-B) shared reference data, compact budget. The score
is the negative log-likelihood standardised by the calibration period so subsystems are
comparable; the threshold is the calibration period's 99.5 percentile and the persistence rule is
four consecutive frames (1 h). Both are fixed before the evaluation period is scored.

Onset / depth / growth / persistence / recovery / order / co-occurrence are observed per
subsystem. Temporal precedence is NOT causation. `ambient` is an environmental covariate and has
no score of its own; it enters through the relational residuals.

Usage::  python -m tests.m100.phase1.subsystems
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from tests.m100.phase1 import conditions as C
from tests.m100.phase1 import data_p1 as dp
from tests.m100.phase1.gmm_diag import fit_gmm

SUBSYS = {g: [f for f in dp.FEATS if dp.GROUP[f] == g]
          for g in ('Node Power', 'CPU Power', 'Memory Power', 'PSU', 'CPU Thermal',
                    'GPU Thermal', 'Memory Thermal', 'Cooling', 'PCIe Thermal')}
SUBSYS['Relational'] = C.REL_COLS
THR_PCT = 99.5
PERSIST = 4                      # frames (1 h)
GROWTH_H = 24


def _mat(sub, X, node, cal, rel):
    if sub == 'Relational':
        return rel.residuals(X, node).to_numpy(float)
    Z = cal[node].apply(X)
    return Z[SUBSYS[sub]].to_numpy(float)


def episodes(flag: np.ndarray, persist: int = PERSIST) -> list:
    """Runs of `flag` of at least `persist` frames."""
    return [(a, b) for a, b in dp.runs(flag) if b - a >= persist]


def main():
    t0 = time.time()
    D = dp.load_all()
    res, cal, rel = C.fit_adapters(D)
    sel = C.budget(D, 'compact')
    rows, order_rows, rec_rows = [], [], []
    models, thr, scaler = {}, {}, {}

    for sub in SUBSYS:
        blocks = [_mat(sub, D[n].iloc[a:b], n, cal, rel) for n in dp.NODES for a, b in sel[n]]
        M = fit_gmm(blocks)
        models[sub] = M
        # calibration-period standardisation and threshold
        cl = []
        for n in dp.NODES:
            d = D[n]
            m = d.nc.values & (d.period.values == 'cal')
            if m.any():
                X = _mat(sub, d.loc[m, dp.FEATS], n, cal, rel)
                cl.append(-M['gmm'].score_samples((X - M['mu']) / M['sd']))
        cl = np.concatenate(cl)
        med = float(np.median(cl))
        iqr = float(np.subtract(*np.percentile(cl, [75, 25]))) or 1.0
        scaler[sub] = (med, iqr)
        thr[sub] = float((np.percentile(cl, THR_PCT) - med) / iqr)
        print(f'{sub:15s} K={M["K"]} dim={len(blocks[0][0])} thr={thr[sub]:.2f} {time.time()-t0:.0f}s',
              flush=True)

    # score the evaluation period (every scorable frame, not only normal candidates)
    store = {}
    for n in dp.NODES:
        d = D[n]
        ev = d.period.values == 'eval'
        idx = d.index[ev]
        S = pd.DataFrame(index=idx)
        for sub in SUBSYS:
            cols = dp.FEATS
            X = d.loc[ev, cols]
            ok = X[SUBSYS[sub] if sub != 'Relational' else dp.FEATS].notna().all(axis=1).values
            s = np.full(len(idx), np.nan)
            if ok.any():
                M = models[sub]
                Xm = _mat(sub, X[ok], n, cal, rel)
                med, iqr = scaler[sub]
                s[ok] = (-M['gmm'].score_samples((Xm - M['mu']) / M['sd']) - med) / iqr
            S[sub] = s
        S['label'] = d.loc[ev, 'label'].values
        S['power_off_like'] = d.loc[ev, 'power_off_like'].values
        S['core_ok'] = d.loc[ev, 'core_ok'].values
        store[n] = S
        S.to_parquet(dp.CACHE / f'subsystem_scores_node{n}.parquet')

        # per-subsystem episodes
        onsets = {}
        for sub in SUBSYS:
            s = S[sub].values
            flag = np.nan_to_num(s, nan=-np.inf) > thr[sub]
            eps = episodes(flag)
            for k, (a, b) in enumerate(eps):
                seg = s[a:b]
                g = min(b - a, GROWTH_H * 4)
                growth = float(np.polyfit(np.arange(g), np.nan_to_num(seg[:g]), 1)[0]) if g >= 2 else np.nan
                # recovery: first frame after b with PERSIST consecutive sub-threshold frames
                rec, rec_h = np.nan, np.nan
                tail = np.nan_to_num(s[b:], nan=-np.inf) <= thr[sub]
                rr = [(x, y) for x, y in dp.runs(tail) if y - x >= PERSIST]
                if rr:
                    rec = S.index[b + rr[0][0]]
                    rec_h = (rec - S.index[b - 1]).total_seconds() / 3600
                rows.append(dict(node=n, subsystem=sub, episode=k, onset=S.index[a], end=S.index[b - 1],
                                 frames=b - a, persistence_h=(b - a) * 0.25,
                                 depth_max=float(np.nanmax(seg)), depth_median=float(np.nanmedian(seg)),
                                 growth_per_frame_24h=growth, threshold=thr[sub],
                                 recovered_at=rec, recovery_h=rec_h,
                                 label_critical_frac=float(np.mean(S.label.values[a:b] == 2)),
                                 power_off_frac=float(np.mean(S.power_off_like.values[a:b])),
                                 missing_frac=float(np.mean(~S.core_ok.values[a:b]))))
                if k == 0:
                    onsets[sub] = S.index[a]
                if not np.isnan(rec_h):
                    rec_rows.append(dict(node=n, subsystem=sub, episode=k, end=S.index[b - 1],
                                         recovery_h=rec_h, depth_max=float(np.nanmax(seg))))
        if onsets:
            first = min(onsets.values())
            for sub, t in sorted(onsets.items(), key=lambda kv: kv[1]):
                dt = (t - first).total_seconds() / 60
                order_rows.append(dict(node=n, subsystem=sub, first_onset=t, minutes_after_first=dt,
                                       simultaneous_with_first=bool(dt <= 15)))
    pd.DataFrame(rows).to_csv(dp.RES / 'subsystem_deviation_scores.csv', index=False)
    pd.DataFrame(order_rows).to_csv(dp.RES / 'event_onset_order.csv', index=False)
    pd.DataFrame(rec_rows).to_csv(dp.RES / 'structural_recovery.csv', index=False)
    pd.DataFrame([dict(subsystem=s, K=models[s]['K'], dim=len(SUBSYS[s]), threshold=thr[s],
                       cal_median=scaler[s][0], cal_iqr=scaler[s][1],
                       features=';'.join(SUBSYS[s])) for s in SUBSYS]).to_csv(
        dp.RES / 'subsystem_models.csv', index=False)
    r = pd.DataFrame(rows)
    print(r.groupby('subsystem').agg(episodes=('episode', 'size'), nodes=('node', 'nunique'),
                                     depth=('depth_max', 'median'),
                                     hours=('persistence_h', 'sum')).round(2).to_string())
    print(f'total {time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
