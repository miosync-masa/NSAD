"""M100 Phase 2 preparation (Rack 30) — the per-state successor-retention diagnostic D12 requires.

DATA PREPARATION AND DESCRIPTIVE AUDIT ONLY, like the rest of this package. Nothing here fits a
GMM, an NSAD detector, an anomaly model or a classifier; no detection metric is computed; nothing
is ranked and nothing is selected. No Rack 0 Phase 1 result is read, so no Phase 1 finding can
influence what Rack 30 looks at.

Why this exists
---------------
D12 of the Phase 1 plan found that the published net transition flux
``J_ab = pi_a T_ab - pi_b T_ba`` can return a direction opposite to the observed count asymmetry
when frames are missing, because ``pi`` is formed over every present frame while ``T`` is
conditioned on having a valid successor at the lag. Writing

    r = (occ_a / tot_a) / (occ_b / tot_b)

with ``occ_a`` the frames of state ``a`` and ``tot_a`` those of them that have a valid successor,
the published direction is reversed exactly when ``(C_ab - C_ba)(r*C_ab - C_ba) < 0``. On rack 0
the retention was near 1 for almost every state, so only 14 of 22,987 pairs reversed. D12 therefore
required that **Rack 30 be checked against the same diagnostic before its transition structure is
read**, and that a large state-dependent bias be met with a censoring model rather than with either
estimator form.

This module answers that question on the data Rack 30 already has, and it answers it **now, before
any scorer state for rack 30 exists**, because the quantity is a property of the missingness pattern
on the time grid and not of any model. The states here are the operating states of §3 of the
preparation write-up, not NSAD firing patterns; the diagnostic transfers because the estimator's
bias depends only on which frames have a successor.

What counts as present
----------------------
A frame is **scorable** if it is on the node's 15-min grid, present in the states table, and its
primary state is not ``monitoring_unavailable`` — that state has no thermal or power features at
all (its median total power is NA), so an NSAD pass could not score it and a transition out of it
could not be counted. ``job_info_unavailable`` *is* scorable: it means the job table says nothing,
not that the monitoring is absent. Frames absent from the table are holes, and so are frames
outside each node's own first-to-last window range only in the sense that they are not counted at
all; the range itself is per node.

Usage::  PYTHONPATH=. python -m tests.m100.phase2_prep.retention_diag
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tests.m100.phase2_prep import common as K

LAGS = (1, 2, 4, 12, 24, 48)                 # frames: 15 min, 30 min, 1 h, 3 h, 6 h, 12 h
LAG_NAME = {1: '15min', 2: '30min', 4: '1h', 12: '3h', 24: '6h', 48: '12h'}
UNSCORABLE = 'monitoring_unavailable'


def load_grid() -> pd.DataFrame:
    """One row per (node, window) that is scorable, with an integer grid index per node."""
    d = pd.read_parquet(K.CACHE / 'rack30_states.parquet',
                        columns=['node_id', 'window_start', 'primary_state'])
    d = d.sort_values(['node_id', 'window_start'], kind='mergesort')
    t0 = d.groupby('node_id').window_start.transform('min')
    d['k'] = ((d.window_start - t0) // K.WIN).astype('int64')
    d['scorable'] = d.primary_state != UNSCORABLE
    return d


def retention(d: pd.DataFrame) -> pd.DataFrame:
    """Per state and lag: occ, tot, retention = tot/occ, on each node's own grid."""
    rows = []
    for node, g in d.groupby('node_id', sort=True):
        s = g[g.scorable]
        present = set(zip(np.full(len(s), node), s.k.to_numpy()))
        kk, st = s.k.to_numpy(), s.primary_state.to_numpy()
        for L in LAGS:
            has = np.fromiter(((node, k + L) in present for k in kk), bool, len(kk))
            for state in np.unique(st):
                m = st == state
                rows.append(dict(node_id=node, lag_frames=L, lag=LAG_NAME[L], primary_state=state,
                                 occ=int(m.sum()), tot=int(has[m].sum())))
    R = pd.DataFrame(rows)
    R['retention'] = R.tot / R.occ.where(R.occ > 0)
    return R


def pair_bias(R: pd.DataFrame) -> pd.DataFrame:
    """For every ordered state pair at every lag, the r of D12, pooled over nodes."""
    P = (R.groupby(['lag_frames', 'lag', 'primary_state'])[['occ', 'tot']].sum().reset_index())
    P['ratio'] = P.occ / P.tot.where(P.tot > 0)          # occ_a / tot_a
    out = []
    for (Lf, L), g in P.groupby(['lag_frames', 'lag']):
        v = dict(zip(g.primary_state, g.ratio))
        for a in v:
            for b in v:
                if a >= b or not np.isfinite(v[a]) or not np.isfinite(v[b]):
                    continue
                r = v[a] / v[b]
                out.append(dict(lag_frames=Lf, lag=L, state_a=a, state_b=b, r=r,
                                # a published direction can be reversed only if the count
                                # asymmetry is inside this factor of equality
                                reversal_window=abs(r - 1.0) / max(r, 1.0) if r > 0 else np.nan))
    return pd.DataFrame(out)


def main() -> None:
    d = load_grid()
    n_all, n_sc = len(d), int(d.scorable.sum())
    print(f'rack 30 states table: {n_all:,} rows, {n_sc:,} scorable '
          f'({n_sc / n_all:.4f}), {d.node_id.nunique()} nodes')
    print(f'unscorable ({UNSCORABLE}): {n_all - n_sc:,} rows\n')

    R = retention(d)
    P = pair_bias(R)

    pooled = (R.groupby(['lag_frames', 'lag', 'primary_state'])[['occ', 'tot']].sum().reset_index())
    pooled['retention'] = pooled.tot / pooled.occ.where(pooled.occ > 0)
    print('=== per-state successor retention, pooled over the 18 nodes ===')
    print(pooled.pivot_table(index='primary_state', columns='lag', values='retention')
          .reindex(columns=[LAG_NAME[L] for L in LAGS]).round(4).to_string())
    print()
    print('=== the same, spread across nodes (min / median / max) at 15 min ===')
    a = R[R.lag_frames == 1].groupby('primary_state').retention.agg(['min', 'median', 'max', 'count'])
    print(a.round(4).to_string())
    print()
    print('=== D12 bias factor r between state pairs, pooled ===')
    for L in LAGS:
        g = P[P.lag_frames == L]
        if not len(g):
            continue
        w = g.loc[g.r.sub(1).abs().idxmax()]
        print(f'  {LAG_NAME[L]:>6}: r in [{g.r.min():.4f}, {g.r.max():.4f}]  '
              f'worst pair {w.state_a} / {w.state_b} r={w.r:.4f}')
    print()
    K.RES.mkdir(parents=True, exist_ok=True)
    for name, v in (('rack30_state_retention', R),
                    ('rack30_state_retention_pooled', pooled),
                    ('rack30_flux_bias_pairs', P)):
        v.to_csv(K.RES / f'{name}.csv', index=False)
        print(f'{name + ".csv":38s} {len(v):7d} rows')


if __name__ == '__main__':
    main()
