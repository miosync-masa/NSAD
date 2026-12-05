"""M100 Phase 1 — §13.4 matched-control, censored, multi-horizon lead analysis.

§13.2 compared an episode-level rate against a frame-level base rate. The units did not match, so
the enrichment there is only indicative. This module fixes three things:

1. **Matched control.** Every Q01 episode onset is paired with a Q00 anchor on the **same node**,
   in the **same GMM regime**, with the **same normal-candidate status**, within **±7 days**, and
   quiescent for the **1 h before** it. Both arms are then followed forward from their anchor in
   exactly the same way, so the unit is "anchor point" on both sides.

   Two things went wrong in the first version of this module and are fixed here, because both of
   them decided the answer by themselves:

   - *Outcome leakage.* The quiescence condition originally looked ±1 h, i.e. forward as well as
     back, so a control was selected partly for not having an unknown frame in the next hour. The
     1 h horizon then had a control rate of exactly 0 by construction. Quiescence is now
     **backward-only**: the anchor and the hour before it.
   - *Over-matching in time.* Taking the nearest eligible anchor put controls a median of 1–3 h
     from their case, so the two follow-up windows overlapped and both arms counted the same
     unknown frames; any contrast is then destroyed by construction. The `separated` variant
     requires the control to be at least the longest horizon (48 h) away, so the windows are
     disjoint. The `nearest` variant is kept so the dependence on this choice is visible instead
     of hidden.

2. **Real time, with censoring.** The cached frames contain only *scorable* frames, so counting
   96 rows is not 24 hours whenever a gap intervenes. Follow-up windows are therefore taken on the
   15-min grid in wall-clock time. An anchor whose window reaches past the node's last frame, or
   whose window has less than `COV_MIN` scorable coverage, is **censored**, not counted as "no
   event". §13.2's row-counted figures are superseded by this module.

3. **Horizon sensitivity.** 1, 3, 6, 12, 24 and 48 h, so the 24 h of §13.2 can be seen as one
   point on a curve rather than a result.

Note on depth: `severity_margin` is a distance from the GMM likelihood floor, so it is negative
throughout Q01 by construction and says nothing about how deep the scorer deviation was. Scorer-side
depth is the per-scorer ratio to that scorer's own regime threshold (§13.3).

Descriptive only. "Precedes" here is temporal order, not prediction and not causation.

Usage::  python -m tests.m100.phase1.lead_matched
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tests.m100.phase1 import data_p1 as dp
from tests.m100.phase1.nsad_report import CONDS
from tests.m100.phase1.quadrant import SUBSYS_COLS, _subsys

HORIZONS_H = (1, 3, 6, 12, 24, 48)
MATCH_DAYS = 7            # a control anchor must lie within this of its case anchor
COV_MIN = 0.5             # minimum scorable coverage of the follow-up window, else censored
CLEAR_H = 1               # backward-only quiescence required of a control anchor
MIN_SEP_H = 48            # 'separated' variant: control window must not overlap the case window
VARIANTS = ('separated', 'nearest')
SEED = dp.SEED_BLOCKS


def node_grid(g: pd.DataFrame) -> dict:
    """Put one node's scorable frames back on the full 15-min grid."""
    t = pd.DatetimeIndex(g.timestamp).sort_values()
    grid = pd.date_range(t.min(), t.max(), freq=dp.STEP)
    g = g.set_index(pd.DatetimeIndex(g.timestamp)).reindex(grid)
    present = g.binary.notna().values
    unknown = (g['_u'].fillna(False).values.astype(bool)) & present
    binary = (g.binary.fillna(0).values.astype(float) > 0.5) & present
    return dict(grid=grid, present=present, unknown=unknown, binary=binary,
                regime=g.regime.values, nc=g.nc.fillna(False).values.astype(bool),
                q00=present & ~unknown & ~binary, q01=present & ~unknown & binary)


def follow(G: dict, anchor: int, h_frames: int) -> str:
    """'event' / 'no_event' / 'censored' for the window (anchor, anchor + h]."""
    n = len(G['grid'])
    lo, hi = anchor + 1, anchor + 1 + h_frames
    if hi > n:
        return 'censored'                      # window reaches past the node's record
    w = slice(lo, hi)
    if G['unknown'][w].any():
        return 'event'
    cov = G['present'][w].mean() if h_frames else 0.0
    return 'no_event' if cov >= COV_MIN else 'censored'


def match_controls(G: dict, cases: np.ndarray, rng, variant: str = 'separated') -> list:
    """Q00 anchor per case: same regime and nc, unused, within MATCH_DAYS.

    `separated` takes the nearest eligible anchor at least MIN_SEP_H away, so the two follow-up
    windows cannot overlap; `nearest` takes the nearest eligible anchor at any distance.
    Quiescence is backward-only, so nothing about the future enters the selection."""
    clear = int(CLEAR_H * 4)
    bad = G['binary'] | G['unknown']
    n = len(G['grid'])
    ok = G['q00'].copy()
    ok[0] = False
    ok[1:] &= G['q00'][:-1]                    # not a transition into Q00
    for p in np.flatnonzero(ok):
        a = max(0, p - clear)                  # backward-only: no look at p+1 onward
        if bad[a:p + 1].any() or not G['present'][a:p + 1].all():
            ok[p] = False
    pool = {}
    for p in np.flatnonzero(ok):
        pool.setdefault((G['regime'][p], bool(G['nc'][p])), []).append(p)
    pool = {k: np.array(v) for k, v in pool.items()}
    used = {k: np.zeros(len(v), bool) for k, v in pool.items()}
    span = int(MATCH_DAYS * 96)
    sep = int(MIN_SEP_H * 4) if variant == 'separated' else 0
    out = []
    for c in cases:
        k = (G['regime'][c], bool(G['nc'][c]))
        cand = pool.get(k)
        if cand is None:
            out.append(-1)
            continue
        d = np.abs(cand - c).astype(float)
        d[used[k]] = np.inf
        d[d < sep] = np.inf                    # windows must not overlap
        d[d > span] = np.inf
        if not np.isfinite(d).any():
            out.append(-1)
            continue
        j = int(np.argmin(d))
        used[k][j] = True
        out.append(int(cand[j]))
    return out


def run_condition(cond: str, channel: str, F: pd.DataFrame, variant: str, SS=None) -> tuple:
    rng = np.random.default_rng(SEED)
    SS = SS or {}
    pairs, rows = [], []
    for n, g in F.groupby('node'):
        G = node_grid(g)
        runs_ = list(dp.runs(G['q01']))
        cases = np.array([a for a, _ in runs_], dtype=int)
        if not len(cases):
            continue
        ends = {a: b for a, b in runs_}
        sub = SS.get(n)
        ctrl = match_controls(G, cases, rng, variant)
        for c, m in zip(cases, ctrl):
            rec = dict(condition=cond, unknown_channel=channel, variant=variant, node=int(n),
                       case_time=G['grid'][c], matched=bool(m >= 0),
                       control_time=G['grid'][m] if m >= 0 else pd.NaT,
                       gap_h=abs(int(m) - int(c)) * .25 if m >= 0 else np.nan,
                       regime=int(G['regime'][c]) if np.isfinite(G['regime'][c]) else -1,
                       nc=bool(G['nc'][c]),
                       episode_frames=int(ends[int(c)] - c))
            if sub is not None:
                w = sub.reindex(G['grid'][c:ends[int(c)]])
                if len(w) and w.notna().any().any():
                    mx = w.abs().max(axis=0)
                    rec['top_subsystem'] = str(mx.idxmax())
                    rec['top_subsystem_score'] = float(mx.max())
                    rec['n_subsystems_over_3sigma'] = int((mx > 3).sum())
            for h in HORIZONS_H:
                hf = int(h * 4)
                rec[f'case_{h}h'] = follow(G, int(c), hf)
                rec[f'ctrl_{h}h'] = follow(G, int(m), hf) if m >= 0 else 'unmatched'
            pairs.append(rec)
    P = pd.DataFrame(pairs)
    if not len(P):
        return P, pd.DataFrame()
    for h in HORIZONS_H:
        cs, ct = P[f'case_{h}h'], P[f'ctrl_{h}h']
        ev_c = int((cs == 'event').sum()); nv_c = int((cs == 'no_event').sum())
        ev_t = int((ct == 'event').sum()); nv_t = int((ct == 'no_event').sum())
        both = P[(cs != 'censored') & (ct != 'censored') & (ct != 'unmatched')]
        bc, bt = both[f'case_{h}h'] == 'event', both[f'ctrl_{h}h'] == 'event'
        n11 = int((bc & bt).sum()); n10 = int((bc & ~bt).sum())
        n01 = int((~bc & bt).sum()); n00 = int((~bc & ~bt).sum())
        rows.append(dict(
            condition=cond, unknown_channel=channel, variant=variant, horizon_h=h,
            anchors=len(P), matched=int(P.matched.sum()),
            case_event=ev_c, case_no_event=nv_c, case_censored=int((cs == 'censored').sum()),
            ctrl_event=ev_t, ctrl_no_event=nv_t, ctrl_censored=int((ct == 'censored').sum()),
            case_rate=ev_c / max(ev_c + nv_c, 1), ctrl_rate=ev_t / max(ev_t + nv_t, 1),
            enrichment_x=((ev_c / max(ev_c + nv_c, 1)) / (ev_t / max(ev_t + nv_t, 1)))
            if ev_t > 0 else np.nan,
            enrichment_defined=bool(ev_t > 0),
            complete_pairs=len(both), pair_case_only=n10, pair_ctrl_only=n01,
            pair_both=n11, pair_neither=n00,
            paired_diff=(n10 - n01) / max(len(both), 1),
            mcnemar_ratio=n10 / max(n01, 1)))
    return P, pd.DataFrame(rows)


def _curve(g: pd.DataFrame, keys: dict) -> list:
    """The matched horizon curve for one subgroup of pairs."""
    rows = []
    for h in HORIZONS_H:
        cs, ct = g[f'case_{h}h'], g[f'ctrl_{h}h']
        ec, nc_ = int((cs == 'event').sum()), int((cs == 'no_event').sum())
        et, nt = int((ct == 'event').sum()), int((ct == 'no_event').sum())
        cr, tr = ec / max(ec + nc_, 1), et / max(et + nt, 1)
        both = g[(cs != 'censored') & (~ct.isin(['censored', 'unmatched']))]
        bc, bt = both[f'case_{h}h'] == 'event', both[f'ctrl_{h}h'] == 'event'
        # with no control event the ratio is not a number: report it as undefined rather than as
        # a huge enrichment, which is what a 1e10 in this column always was.
        rows.append(dict(**keys, horizon_h=h, episodes=len(g),
                         case_event=ec, ctrl_event=et, case_rate=cr, ctrl_rate=tr,
                         enrichment_x=(cr / tr) if et > 0 else np.nan,
                         enrichment_defined=bool(et > 0),
                         pair_case_only=int((bc & ~bt).sum()),
                         pair_ctrl_only=int((~bc & bt).sum())))
    return rows


def scorer_split(Pd: pd.DataFrame) -> pd.DataFrame:
    """The matched horizon curve split by the temporal class of the scorer that carried the
    episode. Needs a `--scorers` pass; conditions without one are skipped."""
    from tests.m100.phase1.scorer_attr import INPUT_AXIS, temporal_class
    out = []
    for cond in Pd.condition.unique():
        sp = dp.CACHE / f'nsad_scorers_{cond}.parquet'
        if not sp.exists():
            continue
        S = pd.read_parquet(sp)[['node', 'timestamp', 'top_scorer']]
        S['timestamp'] = pd.DatetimeIndex(S.timestamp)
        byn = {n: g.set_index('timestamp').top_scorer for n, g in S.groupby('node')}
        Q = Pd[(Pd.condition == cond) & (Pd.variant == 'separated')].copy()
        dom = []
        for r in Q.itertuples():
            s = byn.get(r.node)
            if s is None or not np.isfinite(r.episode_frames):
                dom.append(None); continue
            end = pd.Timestamp(r.case_time) + pd.Timedelta(dp.STEP) * int(r.episode_frames)
            w = s.loc[(s.index >= pd.Timestamp(r.case_time)) & (s.index < end)]
            dom.append(str(w.value_counts().index[0]) if len(w) else None)
        Q['dominant_scorer'] = dom
        Q = Q[Q.dominant_scorer.notna()]
        Q['temporal'] = Q.dominant_scorer.map(temporal_class)
        Q['input_axis'] = Q.dominant_scorer.map(INPUT_AXIS)
        for ch, g1 in Q.groupby('unknown_channel'):
            for ax in ('temporal', 'input_axis'):
                for v, g2 in g1.groupby(ax):
                    out.extend(_curve(g2, dict(condition=cond, unknown_channel=ch,
                                               axis=ax, scorer_class=v)))
            for v, g2 in g1.groupby('dominant_scorer'):
                out.extend(_curve(g2, dict(condition=cond, unknown_channel=ch,
                                           axis='scorer', scorer_class=v)))
    return pd.DataFrame(out)


def amplitude_split(Pd: pd.DataFrame) -> pd.DataFrame:
    """The horizon curve split by whether any subsystem exceeded 3 sigma in the episode.

    This replaces the row-counted lead-time medians of the first pass, which could not be
    trusted across gaps. Case and matched-control arms are both re-aggregated inside each
    split, so the control adjusts with the split."""
    if 'n_subsystems_over_3sigma' not in Pd:
        return pd.DataFrame()
    Q = Pd[Pd.variant == 'separated'].copy()
    Q['amp'] = np.where(Q.n_subsystems_over_3sigma > 0, 'subsystem>3sigma',
                        'no subsystem>3sigma')
    rows = []
    for (cond, ch, amp), g in Q.groupby(['condition', 'unknown_channel', 'amp']):
        for h in HORIZONS_H:
            cs, ct = g[f'case_{h}h'], g[f'ctrl_{h}h']
            ec, nc_ = int((cs == 'event').sum()), int((cs == 'no_event').sum())
            et, nt = int((ct == 'event').sum()), int((ct == 'no_event').sum())
            cr = ec / max(ec + nc_, 1); tr = et / max(et + nt, 1)
            both = g[(cs != 'censored') & (~ct.isin(['censored', 'unmatched']))]
            bc = both[f'case_{h}h'] == 'event'; bt = both[f'ctrl_{h}h'] == 'event'
            rows.append(dict(condition=cond, unknown_channel=ch, amp=amp, horizon_h=h,
                             episodes=len(g), case_event=ec, ctrl_event=et,
                             case_rate=cr, ctrl_rate=tr,
                             enrichment_x=(cr / tr) if et > 0 else np.nan,
                             enrichment_defined=bool(et > 0),
                             pair_case_only=int((bc & ~bt).sum()),
                             pair_ctrl_only=int((~bc & bt).sum())))
    return pd.DataFrame(rows)


def main():
    SS = _subsys()
    P, S, missing = [], [], []
    for cond in CONDS:
        p = dp.CACHE / f'nsad_eval_{cond}.parquet'
        if not p.exists():
            missing.append(cond)
            continue
        F = pd.read_parquet(p)
        F1 = F.copy(); F1['_u'] = F1.unknown.astype(bool)
        for v in VARIANTS:
            a, b = run_condition(cond, 'native_T0', F1, v, SS)
            P.append(a); S.append(b)
        bud = 'all' if cond == 'M1-I' else 'compact'
        gp = dp.CACHE / f'gmm_eval_{cond}_{bud}.parquet'
        if gp.exists():
            G = pd.read_parquet(gp)[['node', 'timestamp', 'unknown_T1']]
            G['unknown_T1'] = pd.to_numeric(G.unknown_T1, errors='coerce')
            F2 = F.merge(G, on=['node', 'timestamp'], how='inner')
            F2 = F2[np.isfinite(F2.unknown_T1.values.astype(float))].copy()
            F2['_u'] = F2.unknown_T1.values.astype(bool)
            for v in VARIANTS:
                a, b = run_condition(cond, 'T1', F2, v, SS)
                P.append(a); S.append(b)
    if missing:
        print('NOT RUN (no NSAD cache):', ', '.join(missing))
    if not any(len(x) for x in S):
        print('nothing to report')
        return
    Pd = pd.concat([x for x in P if len(x)], ignore_index=True)
    Sd = pd.concat([x for x in S if len(x)], ignore_index=True)
    Pd.to_csv(dp.RES / 'nsad_lead_matched_pairs.csv', index=False)
    Sd.to_csv(dp.RES / 'nsad_lead_matched_summary.csv', index=False)
    pd.set_option('display.width', 260)
    print('=== matching ===')
    print(Pd.groupby(['condition', 'unknown_channel', 'variant']).agg(
        anchors=('matched', 'size'), matched=('matched', 'sum'),
        match_rate=('matched', 'mean'), gap_h_median=('gap_h', 'median')).round(3).to_string())
    print('\n=== horizon curve: case vs matched control, censored excluded ===')
    cols = ['anchors', 'matched', 'case_event', 'case_censored', 'case_rate',
            'ctrl_event', 'ctrl_censored', 'ctrl_rate', 'enrichment_x',
            'complete_pairs', 'pair_case_only', 'pair_ctrl_only', 'mcnemar_ratio']
    A = amplitude_split(Pd)
    if len(A):
        A.to_csv(dp.RES / 'nsad_lead_matched_amplitude_split.csv', index=False)
        print('\n=== horizon curve split by subsystem amplitude (separated variant) ===')
        print('Replaces the row-counted lead-time medians of the first pass, which are withdrawn.')
        for ch in A.unknown_channel.unique():
            print(f'\n[{ch}]')
            print(A[A.unknown_channel == ch].pivot_table(
                index=['condition', 'amp'], columns='horizon_h',
                values='enrichment_x').round(3).to_string())
            print('episodes per split:')
            print(A[(A.unknown_channel == ch) & (A.horizon_h == 24)]
                  .set_index(['condition', 'amp'])[['episodes', 'case_rate', 'ctrl_rate']]
                  .round(4).to_string())

    SPL = scorer_split(Pd)
    if len(SPL):
        SPL.to_csv(dp.RES / 'nsad_lead_matched_scorer_split.csv', index=False)
        print('\n=== horizon curve split by the carrying scorer (separated variant) ===')
        for ch in SPL.unknown_channel.unique():
            for ax in ('temporal', 'input_axis', 'scorer'):
                q = SPL[(SPL.unknown_channel == ch) & (SPL.axis == ax)]
                if not len(q):
                    continue
                print(f'\n[{ch} / {ax}] enrichment (blank = no control event, ratio undefined)')
                print(q.pivot_table(index=['condition', 'scorer_class'], columns='horizon_h',
                                    values='enrichment_x').round(3).to_string())
                print(q[q.horizon_h == 6].set_index(['condition', 'scorer_class'])[
                    ['episodes', 'case_rate', 'ctrl_rate']].round(4).to_string())

    for v in VARIANTS:
        for ch in Sd.unknown_channel.unique():
            print(f'\n[variant={v}  channel={ch}]')
            q = Sd[(Sd.unknown_channel == ch) & (Sd.variant == v)]
            print(q.set_index(['condition', 'horizon_h'])[cols].round(4).to_string())


if __name__ == '__main__':
    main()
