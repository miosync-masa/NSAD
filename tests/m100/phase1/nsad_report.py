"""M100 Phase 1 — §13.1 aggregation of the full-NSAD runs.

Reads every `cache/nsad_eval_<cond>.parquet` that exists and the matching
`nsad_profile_<cond>.csv`, and writes the §13.1 tables. Conditions with no output are listed as
not run, never silently dropped.

  nsad_state_summary.csv   per condition x node: state occupancy, binary/unknown rate, severity depth
  nsad_episodes.csv        per condition: episode count, duration quantiles, transient vs persistent
  nsad_vs_gmm.csv          NSAD state against the GMM unknown channel of the same condition
  nsad_cost.csv            fit / inference seconds, peak RSS, frames, per condition

Descriptive only. No threshold is tuned here and no fault is diagnosed.

Usage::  python -m tests.m100.phase1.nsad_report
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from tests.m100.phase1 import data_p1 as dp

CONDS = ('M1-I', 'M1-A', 'M1-B', 'M1-C1', 'M1-C2')
PERSIST = 4          # > 1 h, the §11 persistence criterion, reused here for comparability


def _load(cond: str):
    p = dp.CACHE / f'nsad_eval_{cond}.parquet'
    return pd.read_parquet(p) if p.exists() else None


def state_summary(cond: str, F: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for n, g in F.groupby('node'):
        nc = g.nc.values.astype(bool)
        d = dict(condition=cond, node=int(n), frames=len(g), nc_frames=int(nc.sum()))
        for s in sorted(F.state.unique()):
            d[f'state_{int(s)}_rate'] = float(np.mean(g.state.values == s))
        d.update(binary_rate=float(g.binary.mean()), unknown_rate=float(g.unknown.mean()),
                 binary_rate_nc=float(g.binary.values[nc].mean()) if nc.any() else np.nan,
                 unknown_rate_nc=float(g.unknown.values[nc].mean()) if nc.any() else np.nan,
                 score_median=float(g.score.median()),
                 severity_median=float(np.nanmedian(g.severity_margin.values)),
                 severity_p99=float(np.nanpercentile(g.severity_margin.values, 99)),
                 n_regimes_seen=int(g.regime.nunique()))
        rows.append(d)
    return pd.DataFrame(rows)


def episodes(cond: str, F: pd.DataFrame, col: str = 'unknown') -> pd.DataFrame:
    rows = []
    for n, g in F.groupby('node'):
        g = g.sort_values('timestamp')
        v = g[col].values.astype(bool)
        t = g.timestamp.values
        for a, b in dp.runs(v):
            sev = g.severity_margin.values[a:b]
            rows.append(dict(condition=cond, node=int(n), channel=col, start=t[a], end=t[b - 1],
                             frames=b - a, hours=(b - a) * .25,
                             persistent=bool((b - a) >= PERSIST),
                             severity_max=float(np.nanmax(sev)) if len(sev) else np.nan,
                             any_label_critical=bool((g.label.values[a:b] == 2).any()),
                             any_power_off=bool(g.power_off_like.values[a:b].any()),
                             all_nc=bool(g.nc.values[a:b].all())))
    return pd.DataFrame(rows)


def vs_gmm(cond: str, F: pd.DataFrame) -> pd.DataFrame:
    """NSAD unknown/binary against the GMM unknown channel of the same condition, same frames."""
    bud = 'all' if cond == 'M1-I' else 'compact'
    p = dp.CACHE / f'gmm_eval_{cond}_{bud}.parquet'
    if not p.exists():
        return pd.DataFrame([dict(condition=cond, status='no_gmm_cache', path=str(p.name))])
    G = pd.read_parquet(p)[['node', 'timestamp', 'unknown_T0', 'unknown_T1']]
    M = F.merge(G, on=['node', 'timestamp'], how='inner')
    rows = []
    for n, g in M.groupby('node'):
        nc = g.nc.values.astype(bool)
        if not nc.any():
            continue
        a = g.unknown.values[nc].astype(bool)
        for thr in ('unknown_T0', 'unknown_T1'):
            b = pd.to_numeric(g[thr], errors='coerce').values[nc].astype(float)
            m = np.isfinite(b)
            b = b[m].astype(bool); aa = a[m]
            rows.append(dict(condition=cond, node=int(n), gmm_threshold=thr, frames=int(m.sum()),
                             nsad_rate=float(aa.mean()), gmm_rate=float(b.mean()),
                             both=float((aa & b).mean()), nsad_only=float((aa & ~b).mean()),
                             gmm_only=float((~aa & b).mean()),
                             jaccard=float((aa & b).sum() / max((aa | b).sum(), 1))))
    return pd.DataFrame(rows)


def cost() -> pd.DataFrame:
    rows = []
    for c in CONDS:
        j = dp.RES / f'nsad_summary_{c}.json'
        if not j.exists():
            rows.append(dict(condition=c, status='not_run'))
            continue
        s = json.loads(j.read_text())
        P = pd.read_csv(dp.RES / f'nsad_profile_{c}.csv')
        inf = P[P.stage == 'inference']
        rows.append(dict(condition=c, status='ok', n_models=int((P.stage == 'fit').sum()),
                         fit_seconds=s['fit_seconds'], inference_seconds=s['inference_seconds'],
                         total_seconds=s['total_seconds'], frames_scored=s['frames_scored'],
                         peak_rss_mb=s['peak_rss_mb'], K=str(s['K']),
                         inference_s_per_node_median=float(inf.seconds.median()),
                         ms_per_frame=1000 * s['inference_seconds'] / max(s['frames_scored'], 1)))
    return pd.DataFrame(rows)


def main():
    S, E, V, missing = [], [], [], []
    for c in CONDS:
        F = _load(c)
        if F is None:
            missing.append(c)
            continue
        S.append(state_summary(c, F))
        E.append(episodes(c, F, 'unknown'))
        E.append(episodes(c, F, 'binary'))
        V.append(vs_gmm(c, F))
    if missing:
        print('NOT RUN (no cache):', ', '.join(missing))
    if not S:
        print('no NSAD output at all; nothing written')
        return
    Sd = pd.concat(S, ignore_index=True); Sd.to_csv(dp.RES / 'nsad_state_summary.csv', index=False)
    Ed = pd.concat(E, ignore_index=True); Ed.to_csv(dp.RES / 'nsad_episodes.csv', index=False)
    Vd = pd.concat(V, ignore_index=True); Vd.to_csv(dp.RES / 'nsad_vs_gmm.csv', index=False)
    Cd = cost(); Cd.to_csv(dp.RES / 'nsad_cost.csv', index=False)
    pd.set_option('display.width', 220)
    print('--- occupancy / rates, mean and worst over nodes ---')
    cols = [c for c in Sd.columns if c.startswith('state_')]
    print(Sd.groupby('condition')[cols + ['binary_rate_nc', 'unknown_rate_nc', 'severity_p99']]
          .agg(['mean', 'max']).round(4).to_string())
    print('\n--- episodes ---')
    print(Ed.groupby(['condition', 'channel']).agg(
        episodes=('frames', 'size'), persistent=('persistent', 'sum'),
        h_median=('hours', 'median'), h_p95=('hours', lambda x: x.quantile(.95)),
        h_max=('hours', 'max'), with_critical=('any_label_critical', 'sum'),
        with_power_off=('any_power_off', 'sum')).round(3).to_string())
    print('\n--- NSAD vs GMM channel (normal candidates) ---')
    if 'gmm_threshold' in Vd:
        print(Vd.groupby(['condition', 'gmm_threshold'])[['nsad_rate', 'gmm_rate', 'both',
              'nsad_only', 'gmm_only', 'jaccard']].median().round(4).to_string())
    print('\n--- cost ---')
    print(Cd.round(3).to_string())


if __name__ == '__main__':
    main()
