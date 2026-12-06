"""M100 Phase 2 (Rack 30) — the D12 successor-retention diagnostic on the REAL scorer firing states.

Plan: ``doc/explorations/experiment_plan_m100_phase2.md`` §9. This is the obligation the
preparation write-up left open in its own §6, limit 1:

    "These are operating states, not scorer firing patterns. ... this diagnostic must be re-run on
    the real scorer states once they exist."

The operating-state answer is **not** carried over. It is recomputed here on the frames the frozen
NSAD actually scored, with the same estimator algebra, and the two answers are printed side by
side so that the difference — not the agreement — is what gets reported.

D12, restated
-------------
The published net transition flux ``J_ab = pi_a T_ab - pi_b T_ba`` forms ``pi`` over every present
frame while ``T = C/C.sum(1)`` is conditioned on having a valid successor at the lag. With

    r = (occ_a / tot_a) / (occ_b / tot_b)

(``occ`` = frames of the state, ``tot`` = those of them with a valid successor at the lag) the
published direction is reversed exactly when ``(C_ab - C_ba)(r*C_ab - C_ba) < 0``. So only state
pairs whose counts are within a factor ``r`` of equality can have their direction decided by the
choice of estimator, and a large state-dependent ``r`` must be answered with a censoring model
rather than with either estimator form.

What counts as present
----------------------
A frame **has a scorer state** iff the frozen NSAD scored it: it is in the evaluation period, on
its node's 15-min grid, ``core_ok``, and inside a contiguous scorable run of at least
``nsad_rack30.MIN_RUN`` frames. Everything else in the evaluation period is a hole — including a
present frame dropped only because its run was too short, since that frame genuinely has no
scorer state. Each node's grid index is its own.

Two state views are reported, both of them frozen quantities and neither of them fitted:

* ``state`` — the published 128-state view (6 scorer bits + the unknown bit), as the frozen core
  emits it;
* ``firing_pattern`` — the 6 scorer bits alone (``state & 63``), which is the view a transition
  analysis of *co-firing* would use.

Nothing here fits, selects, ranks or thresholds anything, and no Rack 0 Phase 1 result is read.

Usage::  PYTHONPATH=. python -m tests.m100.phase2.retention_firing [P2-A]
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from tests.m100.phase2 import data_p2 as dp
from tests.m100.phase2.nsad_rack30 import MIN_RUN, eval_runs

LAGS = (1, 2, 4, 12, 24, 48)                 # frames: 15 min, 30 min, 1 h, 3 h, 6 h, 12 h
LAG_NAME = {1: '15min', 2: '30min', 4: '1h', 12: '3h', 24: '6h', 48: '12h'}
MIN_OCC = 50                                 # states rarer than this are pooled out of the r table


def load_scored(cond: str) -> pd.DataFrame:
    """One row per frame the frozen NSAD scored, with an integer grid index per node.

    The grid origin is each node's own first evaluation-period frame, so ``k`` counts 15-min
    windows of that node and a hole is simply a ``k`` with no row.
    """
    F = pd.read_parquet(dp.CACHE / f'nsad_eval_{cond}.parquet',
                        columns=['node', 'timestamp', 'state', 'unknown', 'binary'])
    F = F.sort_values(['node', 'timestamp'], kind='mergesort')
    t0 = F.groupby('node').timestamp.transform('min')
    F['k'] = ((F.timestamp - t0) // dp.STEP).astype('int64')
    F['firing_pattern'] = (F.state.astype('int64') & 63)
    return F


def eval_grid_census(cond: str) -> pd.DataFrame:
    """Why each evaluation-period grid frame does or does not have a scorer state."""
    D = dp.load_all()
    rows = []
    for n in dp.NODES:
        d = D[n]
        m = d.period.values == 'eval'
        scored = np.zeros(len(d), bool)
        for a, b in eval_runs(d):
            scored[a:b] = True
        rows.append(dict(
            node=n, eval_frames=int(m.sum()),
            scored=int(scored.sum()),
            absent=int((m & ~d.present.values).sum()),
            present_not_core_ok=int((m & d.present.values & ~d.core_ok.values).sum()),
            core_ok_but_run_too_short=int((m & d.core_ok.values & ~scored).sum())))
    return pd.DataFrame(rows)


def retention(F: pd.DataFrame, col: str) -> pd.DataFrame:
    """Per state and lag: occ, tot, retention = tot/occ, on each node's own grid."""
    rows = []
    for node, g in F.groupby('node', sort=True):
        present = set(g.k.to_numpy().tolist())
        kk, st = g.k.to_numpy(), g[col].to_numpy()
        for L in LAGS:
            has = np.fromiter(((k + L) in present for k in kk), bool, len(kk))
            for state in np.unique(st):
                m = st == state
                rows.append(dict(node=node, lag_frames=L, lag=LAG_NAME[L], view=col,
                                 state=state, occ=int(m.sum()), tot=int(has[m].sum())))
    R = pd.DataFrame(rows)
    R['retention'] = R.tot / R.occ.where(R.occ > 0)
    return R


def pair_bias(R: pd.DataFrame, min_occ: int = MIN_OCC) -> pd.DataFrame:
    """For every ordered state pair at every lag, the r of D12, pooled over nodes."""
    P = R.groupby(['lag_frames', 'lag', 'view', 'state'])[['occ', 'tot']].sum().reset_index()
    P = P[P.occ >= min_occ]
    P['ratio'] = P.occ / P.tot.where(P.tot > 0)
    out = []
    for (Lf, L, view), g in P.groupby(['lag_frames', 'lag', 'view']):
        v = dict(zip(g.state, g.ratio))
        for a in v:
            for b in v:
                if a >= b or not np.isfinite(v[a]) or not np.isfinite(v[b]):
                    continue
                r = v[a] / v[b]
                out.append(dict(lag_frames=Lf, lag=L, view=view, state_a=a, state_b=b, r=r,
                                reversal_window=abs(r - 1.0) / max(r, 1.0) if r > 0 else np.nan))
    return pd.DataFrame(out)


def main() -> None:
    cond = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith('-') else 'P2-A'
    F = load_scored(cond)
    print(f'condition {cond}: {len(F):,} scored evaluation frames, {F.node.nunique()} nodes')
    print(f'distinct published states: {F.state.nunique()}   '
          f'distinct 6-bit firing patterns: {F.firing_pattern.nunique()}')
    cen = eval_grid_census(cond)
    tot = cen[['eval_frames', 'scored', 'absent', 'present_not_core_ok',
               'core_ok_but_run_too_short']].sum()
    print(f'\nevaluation grid: {tot.eval_frames:,} frames, {tot.scored:,} scored '
          f'({tot.scored / tot.eval_frames:.4f}); holes: {tot.absent:,} absent, '
          f'{tot.present_not_core_ok:,} feature-incomplete, '
          f'{tot.core_ok_but_run_too_short:,} in a run shorter than {MIN_RUN} frames')

    allR, allP = [], []
    for view in ('state', 'firing_pattern'):
        R = retention(F, view)
        P = pair_bias(R)
        allR.append(R)
        allP.append(P)
        pooled = R.groupby(['lag_frames', 'lag', 'state'])[['occ', 'tot']].sum().reset_index()
        pooled['retention'] = pooled.tot / pooled.occ.where(pooled.occ > 0)
        big = pooled[pooled.occ >= MIN_OCC]
        print(f'\n=== view "{view}": successor retention, pooled over nodes '
              f'(states with >= {MIN_OCC} frames at the lag) ===')
        t = (big.pivot_table(index='state', columns='lag', values='retention')
             .reindex(columns=[LAG_NAME[L] for L in LAGS]))
        occ1 = pooled[pooled.lag_frames == 1].set_index('state').occ
        t.insert(0, 'frames', occ1.reindex(t.index))
        print(t.sort_values('frames', ascending=False).round(4).to_string())
        print(f'\n=== view "{view}": D12 bias factor r between state pairs, pooled ===')
        for L in LAGS:
            g = P[P.lag_frames == L]
            if not len(g):
                continue
            w = g.loc[g.r.sub(1).abs().idxmax()]
            print(f'  {LAG_NAME[L]:>6}: r in [{g.r.min():.4f}, {g.r.max():.4f}]  '
                  f'worst pair {int(w.state_a)} / {int(w.state_b)} r={w.r:.4f}  '
                  f'(pairs within {100 * w.reversal_window:.2f}% of equality are estimator-dependent)')

    R = pd.concat(allR, ignore_index=True)
    P = pd.concat(allP, ignore_index=True)

    # the operating-state answer, for side-by-side reporting only -- never carried over
    op = dp.REPO_ROOT / 'results' / 'm100_phase2_prep' / 'rack30_flux_bias_pairs.csv'
    if op.exists():
        O = pd.read_csv(op)
        print('\n=== the operating-state answer of the preparation write-up, for comparison '
              '(NOT carried over) ===')
        for L in LAGS:
            a = O[O.lag_frames == L]
            b = P[(P.lag_frames == L) & (P.view == 'firing_pattern')]
            if not len(a) or not len(b):
                continue
            print(f'  {LAG_NAME[L]:>6}: operating states r in [{a.r.min():.4f}, {a.r.max():.4f}]'
                  f'   firing patterns r in [{b.r.min():.4f}, {b.r.max():.4f}]')

    dp.RES.mkdir(parents=True, exist_ok=True)
    for name, v in ((f'firing_state_retention_{cond}', R),
                    (f'firing_state_flux_bias_pairs_{cond}', P),
                    (f'eval_grid_census_{cond}', cen)):
        v.to_csv(dp.RES / f'{name}.csv', index=False)
        print(f'{name + ".csv":44s} {len(v):8d} rows')


if __name__ == '__main__':
    main()
