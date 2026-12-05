"""M100 Phase 1 — §11 onset order and co-occurrence, computed from the cached subsystem scores.

An "event" is a cluster of subsystem episodes of one node whose onsets are linked by gaps of at
most LINK_H hours; within an event the subsystems are ranked by onset. Two onsets in the same
15-min window count as simultaneous. Temporal precedence is NOT causation.

Usage::  python -m tests.m100.phase1.order_p1
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tests.m100.phase1 import data_p1 as dp

LINK_H = 24


def main():
    sm = pd.read_csv(dp.RES / 'subsystem_models.csv')
    ep = pd.read_csv(dp.RES / 'subsystem_deviation_scores.csv', parse_dates=['onset', 'end'])
    rows, co = [], []
    for n, g in ep.groupby('node'):
        g = g.sort_values('onset').reset_index(drop=True)
        ev, cur = [], [0]
        for i in range(1, len(g)):
            if (g.onset[i] - g.onset[i - 1]).total_seconds() / 3600 <= LINK_H:
                cur.append(i)
            else:
                ev.append(cur); cur = [i]
        ev.append(cur)
        for k, idx in enumerate(ev):
            sub = g.loc[idx]
            first = sub.onset.min()
            seen = {}
            for _, r in sub.sort_values('onset').iterrows():
                if r.subsystem in seen:
                    continue
                seen[r.subsystem] = True
                dt = (r.onset - first).total_seconds() / 60
                rows.append(dict(node=n, event=k, event_start=first, subsystem=r.subsystem,
                                 onset=r.onset, minutes_after_first=dt,
                                 simultaneous_with_first=bool(dt <= 15),
                                 rank=len(seen), depth_max=r.depth_max,
                                 persistence_h=r.persistence_h, recovery_h=r.recovery_h,
                                 label_critical_frac=r.label_critical_frac,
                                 missing_frac=r.missing_frac,
                                 subsystems_in_event=sub.subsystem.nunique(),
                                 event_span_h=(sub.end.max() - first).total_seconds() / 3600))
            s = sorted(seen)
            for i in range(len(s)):
                for j in range(len(s)):
                    if i != j:
                        co.append(dict(node=n, event=k, first=s[i], later=s[j]))
    O = pd.DataFrame(rows)
    O.to_csv(dp.RES / 'event_onset_order.csv', index=False)
    # co-occurrence matrix and the share of events in which each subsystem is first
    firsts = O[O['rank'] == 1].groupby('subsystem').size().rename('times_first')
    n_ev = O.groupby(['node', 'event']).ngroups
    occ = O.groupby('subsystem').agg(events=('event', 'size'),
                                     median_lag_min=('minutes_after_first', 'median'),
                                     simultaneous_share=('simultaneous_with_first', 'mean'))
    occ = occ.join(firsts).fillna(0)
    occ['first_share'] = occ.times_first / max(n_ev, 1)
    occ.reset_index().to_csv(dp.RES / 'subsystem_cooccurrence.csv', index=False)
    pd.set_option('display.width', 250)
    print(f'events (nodes x clusters): {n_ev}')
    print(occ.round(3).to_string())
    multi = O[O.subsystems_in_event >= 2]
    print(f'\nevents with >= 2 subsystems: {multi.groupby(["node","event"]).ngroups}')
    print(multi.groupby('subsystem').minutes_after_first.describe()[['count', '50%', 'max']].round(1).to_string())


if __name__ == '__main__':
    main()
