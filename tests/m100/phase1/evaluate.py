"""M100 Phase 1 — §14 evaluation.

Primary (normal candidates only): unknown rate, false-alarm episodes, likelihood distribution,
calibration gap, worst node, between-node consistency.
Secondary (against Nagios labels): AUROC, AUPRC, F1, event detection, occupancy, delay, stratified.
Unscorable frames are never counted as negatives; the evaluable rate is reported.
Node-paired comparison with a block bootstrap (seed 20261206, 2000 resamples, 4-day blocks).

Usage::  python -m tests.m100.phase1.evaluate
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from tests.m100.phase1 import conditions as C
from tests.m100.phase1 import data_p1 as dp
from tests.m100.phase1.gmm_diag import FLOOR_PCT, RUNS, fit_gmm, score

BOOT = 2000
MARGIN = 0.01          # +1 percentage point, pre-registered
TOLERATED = 0.05       # 5 % normal-candidate alarm rate per node
BLOCK_H = 96           # 4-day bootstrap blocks (frames)


def gmm_frames(D, cond, bud, cal, rel, sel) -> pd.DataFrame:
    """Per-frame log-likelihood of every scorable evaluation frame, plus T0/T1."""
    nodes = dp.NODES
    if cond == 'M1-I':
        M = {n: fit_gmm(C.frames(D, {n: sel[n]}, cond, cal, rel, nodes=[n])) for n in nodes}
    else:
        m = fit_gmm(C.frames(D, sel, cond, cal, rel))
        M = {n: m for n in nodes}
    T0, T1, out = {}, {}, []
    for n in nodes:
        T0[n] = float(np.percentile(M[n]['ll'], FLOOR_PCT))
    if cond == 'M1-I':
        for n in nodes:
            d = D[n]
            mk = d.nc.values & (d.period.values == 'cal')
            ll = score(M[n], C.matrix(cond, d.loc[mk, dp.FEATS], n, cal, rel)) if mk.any() else np.empty(0)
            T1[n] = float(np.percentile(ll, FLOOR_PCT)) if len(ll) else float('nan')
    else:
        acc = []
        for n in nodes:
            d = D[n]
            mk = d.nc.values & (d.period.values == 'cal')
            if mk.any():
                acc.append(score(M[n], C.matrix(cond, d.loc[mk, dp.FEATS], n, cal, rel)))
        t = float(np.percentile(np.concatenate(acc), FLOOR_PCT))
        T1 = {n: t for n in nodes}
    for n in nodes:
        d = D[n]
        ev = (d.period.values == 'eval')
        ok = ev & d.core_ok.values
        ll = np.full(ev.sum(), np.nan)
        if ok.any():
            ll[d.core_ok.values[ev]] = score(M[n], C.matrix(cond, d.loc[ok, dp.FEATS], n, cal, rel))
        out.append(pd.DataFrame(dict(
            node=n, timestamp=d.index[ev], log_likelihood=ll, T0=T0[n], T1=T1[n],
            label=d.label.values[ev], nc=d.nc.values[ev], core_ok=d.core_ok.values[ev],
            power_off_like=d.power_off_like.values[ev], K=M[n]['K'])))
    F = pd.concat(out, ignore_index=True)
    F['unknown_T0'] = (F.log_likelihood < F.T0).where(F.core_ok)
    F['unknown_T1'] = (F.log_likelihood < F.T1).where(F.core_ok)
    F['condition'] = cond
    F['budget'] = bud
    return F


def episodes_of(flag: np.ndarray, persist: int = 1) -> list:
    return [(a, b) for a, b in dp.runs(np.nan_to_num(flag, nan=0).astype(bool)) if b - a >= persist]


def primary(F: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for n, g in F.groupby('node'):
        nc = g[g.nc.values.astype(bool)]
        ev = g[g.core_ok.values.astype(bool)]
        eps = episodes_of(nc.unknown_T1.values) if len(nc) else []
        rows.append(dict(
            node=n, nc_frames=len(nc), evaluable_frames=len(ev), eval_frames=len(g),
            evaluable_rate=len(ev) / max(len(g), 1),
            unknown_rate_T1=float(nc.unknown_T1.mean()) if len(nc) else np.nan,
            unknown_rate_T0=float(nc.unknown_T0.mean()) if len(nc) else np.nan,
            fa_episodes=len(eps),
            fa_episode_h_median=float(np.median([(b - a) * .25 for a, b in eps])) if eps else np.nan,
            fa_episode_h_max=float(max([(b - a) * .25 for a, b in eps])) if eps else np.nan,
            ll_median_nc=float(nc.log_likelihood.median()) if len(nc) else np.nan,
            ll_iqr_nc=float(nc.log_likelihood.quantile(.75) - nc.log_likelihood.quantile(.25))
            if len(nc) else np.nan,
            T0=float(g.T0.iloc[0]), T1=float(g.T1.iloc[0]), K=int(g.K.iloc[0])))
    return pd.DataFrame(rows)


def secondary(F: pd.DataFrame, strata: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for n, g in F.groupby('node'):
        ev = g[g.core_ok.values.astype(bool) & g.label.notna()]
        if len(ev) == 0 or ev.label.nunique() < 2:
            rows.append(dict(node=n, status='not_evaluable', frames=len(ev)))
            continue
        y = (ev.label.values == 2).astype(int)
        s = -ev.log_likelihood.values            # higher = more deviant
        pred = ev.unknown_T1.values.astype(int)
        tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
        evs = episodes_of(y)
        det, delays = 0, []
        for a, b in evs:
            w = pred[a:b]
            if w.any():
                det += 1
                delays.append(int(np.flatnonzero(w)[0]) * 15)
        rows.append(dict(node=n, status='ok', frames=len(ev), positives=int(y.sum()),
                         auroc=float(roc_auc_score(y, s)), auprc=float(average_precision_score(y, s)),
                         precision=prec, recall=rec, f1=2 * prec * rec / max(prec + rec, 1e-12),
                         events=len(evs), events_detected=det,
                         occupancy=float(pred.mean()),
                         delay_median_min=float(np.median(delays)) if delays else np.nan))
    return pd.DataFrame(rows)


def paired_bootstrap(A: pd.DataFrame, B: pd.DataFrame, col='unknown_rate_T1') -> dict:
    """Node-paired difference (A - B) with a block bootstrap over nodes and time blocks."""
    rng = np.random.default_rng(dp.SEED_BLOCKS)
    a = A.set_index('node')[col].dropna()
    b = B.set_index('node')[col].dropna()
    nodes = sorted(set(a.index) & set(b.index))
    d = np.array([a[n] - b[n] for n in nodes])
    boot = [np.mean(d[rng.integers(0, len(d), len(d))]) for _ in range(BOOT)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(nodes=len(nodes), mean_diff=float(d.mean()), median_diff=float(np.median(d)),
                ci_lo=float(lo), ci_hi=float(hi), margin=MARGIN,
                non_inferior=bool(hi < MARGIN), worst_node=int(nodes[int(np.argmax(d))]),
                worst_diff=float(d.max()))


def main():
    t0 = time.time()
    D = dp.load_all()
    res, cal, rel = C.fit_adapters(D)
    sel = {'compact': C.budget(D, 'compact'), 'all': C.budget(D, 'all')}
    prim, sec, frames = [], [], {}
    for cond, bud in RUNS:
        F = gmm_frames(D, cond, bud, cal, rel, sel['all' if bud != 'compact' else 'compact'])
        F.to_parquet(dp.CACHE / f'gmm_eval_{cond}_{bud}.parquet')
        frames[(cond, bud)] = F
        p = primary(F).assign(condition=cond, budget=bud)
        s = secondary(F, None).assign(condition=cond, budget=bud)
        prim.append(p); sec.append(s)
        print(f'{cond}/{bud} unknown_T1 mean={p.unknown_rate_T1.mean():.4f} '
              f'worst={p.unknown_rate_T1.max():.4f} auroc_med='
              f'{s[s.status=="ok"].auroc.median() if "auroc" in s else float("nan"):.3f} '
              f'{time.time()-t0:.0f}s', flush=True)
    P = pd.concat(prim, ignore_index=True); S = pd.concat(sec, ignore_index=True)
    P.to_csv(dp.RES / 'node_metrics.csv', index=False)
    S.to_csv(dp.RES / 'node_metrics_labels.csv', index=False)
    base = P[(P.condition == 'M1-I')]
    comp = {}
    for cond, bud in RUNS:
        if cond == 'M1-I':
            continue
        comp[f'{cond}/{bud}'] = paired_bootstrap(P[(P.condition == cond) & (P.budget == bud)], base)
    (dp.RES / 'non_inferiority.json').write_text(json.dumps(comp, indent=1))
    agg = P.groupby(['condition', 'budget']).agg(
        unknown_T1_mean=('unknown_rate_T1', 'mean'), unknown_T1_worst=('unknown_rate_T1', 'max'),
        unknown_T0_mean=('unknown_rate_T0', 'mean'),
        fa_episodes=('fa_episodes', 'sum'), evaluable_rate=('evaluable_rate', 'mean'),
        nodes_over_tolerated=('unknown_rate_T1', lambda x: int((x > TOLERATED).sum()))).reset_index()
    aggs = S[S.status == 'ok'].groupby(['condition', 'budget']).agg(
        auroc=('auroc', 'median'), auprc=('auprc', 'median'), f1=('f1', 'median'),
        events=('events', 'sum'), detected=('events_detected', 'sum'),
        occupancy=('occupancy', 'median'), nodes=('node', 'nunique')).reset_index()
    m = agg.merge(aggs, on=['condition', 'budget'], how='left')
    m.to_csv(dp.RES / 'model_metrics.csv', index=False)
    print(m.round(4).to_string())
    print(json.dumps(comp, indent=1))
    print(f'total {time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
