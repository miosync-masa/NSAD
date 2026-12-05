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
BLOCK_H = dp.BLOCK     # 384 frames = 4 days, the §7 block length (pre-registered)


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
    """Node-paired difference (A - B), resampling NODES only (between-node variation).

    This is the secondary scheme; the pre-registered one is `block_bootstrap`, which also
    resamples calendar blocks jointly across nodes so that autocorrelation and variation common
    to all nodes at the same time are respected."""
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


def block_bootstrap(FA: pd.DataFrame, FB: pd.DataFrame, flag='unknown_T1') -> dict:
    """Pre-registered scheme (plan §14.4): node-paired difference of the normal-candidate alarm
    rate, resampling 4-day calendar blocks JOINTLY across nodes (common cross-node variation and
    autocorrelation) and then nodes with replacement."""
    def tab(F):
        g = F[F.nc.values.astype(bool)].copy()
        # unit-safe: the cached timestamps are datetime64[us], so never divide raw int64 values
        t0_ = pd.Timestamp(dp.B_EVAL)
        g['blk'] = ((g.timestamp - t0_) // pd.Timedelta('15min') // BLOCK_H).astype(int)
        g['_f'] = g[flag].astype(float)          # object -> float (NaN only off normal candidates)
        return g.groupby(['node', 'blk'])['_f'].agg(['sum', 'count']).astype(float)
    a, b = tab(FA), tab(FB)
    nodes = sorted(set(a.index.get_level_values(0)) & set(b.index.get_level_values(0)))
    blocks = sorted(set(a.index.get_level_values(1)) | set(b.index.get_level_values(1)))
    rng = np.random.default_rng(dp.SEED_BLOCKS)
    A = a.unstack(fill_value=0).reindex(index=nodes); B = b.unstack(fill_value=0).reindex(index=nodes)
    As = A['sum'].reindex(columns=blocks, fill_value=0).values.astype(float)
    An = A['count'].reindex(columns=blocks, fill_value=0).values.astype(float)
    Bs = B['sum'].reindex(columns=blocks, fill_value=0).values.astype(float)
    Bn = B['count'].reindex(columns=blocks, fill_value=0).values.astype(float)
    obs = np.nanmean(np.where(An.sum(1) > 0, As.sum(1) / np.maximum(An.sum(1), 1), np.nan)
                     - np.where(Bn.sum(1) > 0, Bs.sum(1) / np.maximum(Bn.sum(1), 1), np.nan))
    boot = []
    for _ in range(BOOT):
        jb = rng.integers(0, len(blocks), len(blocks))
        jn = rng.integers(0, len(nodes), len(nodes))
        an, bn = An[np.ix_(jn, jb)], Bn[np.ix_(jn, jb)]
        ra = an.sum(1); rb = bn.sum(1)
        d = (np.where(ra > 0, As[np.ix_(jn, jb)].sum(1) / np.maximum(ra, 1), np.nan)
             - np.where(rb > 0, Bs[np.ix_(jn, jb)].sum(1) / np.maximum(rb, 1), np.nan))
        if np.isfinite(d).any():
            boot.append(np.nanmean(d))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(scheme='block_bootstrap_nodes_and_joint_time_blocks', nodes=len(nodes),
                blocks=len(blocks), resamples=len(boot), mean_diff=float(obs),
                ci_lo=float(lo), ci_hi=float(hi), margin=MARGIN, non_inferior=bool(hi < MARGIN))


def strata(D: dict) -> pd.DataFrame:
    """Label-episode strata (plan §14.2) for the evaluation period."""
    idx = D[2].index
    crit = pd.DataFrame({n: (D[n].label.reindex(idx) == 2).astype(float) for n in dp.NODES}).sum(axis=1)
    rows = []
    for n in dp.NODES:
        d = D[n]
        ev = d.period.values == 'eval'
        y = (d.label.values[ev] == 2)
        t = d.index[ev]
        for k, (a, b) in enumerate(episodes_of(y)):
            w = slice(a, b)
            rows.append(dict(node=n, episode=k, start=t[a], end=t[b - 1], frames=b - a,
                             hours=(b - a) * .25,
                             rack_wide=bool(crit.reindex(t[w]).max() >= 8),
                             power_off=bool(d.power_off_like.values[ev][w].any()),
                             missing=bool((~d.core_ok.values[ev][w]).any()),
                             long=bool((b - a) * .25 > 24)))
    S = pd.DataFrame(rows)
    if len(S):
        S['stratum'] = np.where(S.rack_wide, 'rack_wide',
                        np.where(S.power_off, 'power_off_associated',
                         np.where(S.missing, 'missingness_associated',
                          np.where(S.long, 'long_critical', 'isolated'))))
    return S


def stratified(F: pd.DataFrame, S: pd.DataFrame) -> pd.DataFrame:
    """Event-level detection by stratum (never counting an unscorable frame as a negative)."""
    rows = []
    for _, e in S.iterrows():
        g = F[(F.node == e.node) & (F.timestamp >= e.start) & (F.timestamp <= e.end)]
        sc = g[g.core_ok.values.astype(bool)]
        det = bool(sc.unknown_T1.any()) if len(sc) else None
        first = sc[sc.unknown_T1.values.astype(bool)].timestamp.min() if det else pd.NaT
        rows.append(dict(node=e.node, episode=e.episode, stratum=e.stratum, hours=e.hours,
                         frames=e.frames, evaluable_frames=len(sc),
                         evaluable_rate=len(sc) / max(e.frames, 1),
                         detected=det,
                         delay_min=((first - e.start).total_seconds() / 60) if det else np.nan))
    return pd.DataFrame(rows)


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
        comp[f'{cond}/{bud}'] = dict(
            primary_block_bootstrap=block_bootstrap(frames[(cond, bud)], frames[('M1-I', 'all')]),
            secondary_node_bootstrap=paired_bootstrap(
                P[(P.condition == cond) & (P.budget == bud)], base))
    (dp.RES / 'non_inferiority.json').write_text(json.dumps(comp, indent=1))
    S = strata(D)
    S.to_csv(dp.RES / 'label_episode_strata.csv', index=False)
    st = []
    for (cond, bud), F in frames.items():
        st.append(stratified(F, S).assign(condition=cond, budget=bud))
    ST = pd.concat(st, ignore_index=True)
    ST.to_csv(dp.RES / 'label_metrics_stratified.csv', index=False)
    print(ST.groupby(['condition', 'budget', 'stratum']).agg(
        episodes=('episode', 'size'), detected=('detected', 'sum'),
        evaluable_rate=('evaluable_rate', 'mean'),
        delay_median_min=('delay_min', 'median')).round(3).to_string(), flush=True)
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
