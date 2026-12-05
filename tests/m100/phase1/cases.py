"""M100 Phase 1 — §11.1 per-sensor retention and §12 case studies.

Exploratory. Nothing here diagnoses a fault: a low fan reading can be a fan fault, a sensor or
reporting fault, or normal control, and these data cannot separate them.

  node 7  cooling: each of the 8 fans individually, within-module differences, group min/max/median,
          imbalance, the order and duration of low-RPM states, separation from power-off, and
          propagation into the thermal subsystems; individual vs group reference; shared reference
          with and without node 7.
  node 18 the long CRITICAL stretch: Nagios state vs physical deviation, shared vs individual.
  node 2  power-down and recovery: power, cooling, thermal, missingness, recovery vs Nagios recovery.
  rack    rack-wide simultaneous events.

Usage::  python -m tests.m100.phase1.cases
"""

from __future__ import annotations

import re
import time

import numpy as np
import pandas as pd

from tests.m100.phase0.m100_data import load_node
from tests.m100.phase1 import conditions as C
from tests.m100.phase1 import data_p1 as dp
from tests.m100.phase1.gmm_diag import FLOOR_PCT, fit_gmm, score

LOW_RPM = 100.0            # the power-off-like criterion applies to ALL fans at once
THERMAL = ['cpu0_core_temp_mean', 'cpu1_core_temp_mean', 'gpu_core_temp_mean', 'dimm_temp_mean',
           'p0_vdd_temp', 'p1_vdd_temp', 'pcie']


def fan_table(n: int) -> pd.DataFrame:
    """Per-fan avg/min/max on the 15-min grid, with module and position parsed."""
    d = load_node(n).set_index('timestamp')
    idx = pd.date_range(d.index.min(), d.index.max(), freq=dp.STEP)
    d = d.reindex(idx)
    fans = sorted({c[:-4] for c in d.columns if re.match(r'^fan\d+_\d+_avg$', c)})
    out = pd.DataFrame(index=idx)
    for f in fans:
        out[f] = d[f'{f}_avg']
        out[f + '_min'] = d[f'{f}_min']
    out['n_fans'] = len(fans)
    return out, fans


def node7_cooling(D: dict) -> pd.DataFrame:
    rows = []
    for n in dp.NODES:
        T, fans = fan_table(n)
        d = D[n]
        A = T[fans]
        grp_min, grp_max, grp_med = A.min(axis=1), A.max(axis=1), A.median(axis=1)
        imbalance = (grp_max - grp_min) / grp_med.replace(0, np.nan)
        mods = sorted({f.split('_')[0] for f in fans})
        within = pd.DataFrame({m: A[[f for f in fans if f.startswith(m + '_')]].max(axis=1)
                               - A[[f for f in fans if f.startswith(m + '_')]].min(axis=1)
                               for m in mods})
        pof = d.power_off_like.reindex(T.index).fillna(False).values.astype(bool)
        for f in fans:
            low = (T[f + '_min'].values < LOW_RPM)
            lowc = low & ~pof                      # low on this fan, not an all-fan power-off
            runs = [(a, b) for a, b in dp.runs(lowc)]
            first = T.index[runs[0][0]] if runs else pd.NaT
            longest = max((b - a for a, b in runs), default=0)
            # persistent state: the longest run's own median rpm, and the thermal response
            therm = {}
            if runs:
                a, b = max(runs, key=lambda ab: ab[1] - ab[0])
                base = slice(max(0, a - 672), a)
                for c in THERMAL:
                    v = d[c].reindex(T.index)
                    therm[f'd_{c}'] = float(np.nanmedian(v.values[a:b]) - np.nanmedian(v.values[base]))
            rows.append(dict(node=n, fan=f, module=f.split('_')[0],
                             low_rpm_windows=int(lowc.sum()), low_rpm_runs=len(runs),
                             first_low=first, longest_run_frames=int(longest),
                             longest_run_h=longest * 0.25,
                             rpm_median_all=float(np.nanmedian(T[f].values)),
                             rpm_median_when_low=float(np.nanmedian(T[f].values[lowc])) if lowc.any() else np.nan,
                             all_fan_power_off_windows=int(pof.sum()),
                             group_imbalance_median=float(np.nanmedian(imbalance.values)),
                             within_module_spread_median=float(np.nanmedian(within[f.split('_')[0]].values)),
                             **therm))
    return pd.DataFrame(rows)


def node7_reference_sensitivity(D: dict) -> pd.DataFrame:
    """Cooling-subsystem likelihood of node 7 under four references."""
    res, cal, rel = C.fit_adapters(D)
    # the shared reference uses the compact budget (~ one individual model's worth of frames);
    # an individual reference uses that node's own full reference blocks (plan §7).
    sel = C.budget(D, 'compact')
    sel_all = C.budget(D, 'all')
    cool = [f for f in dp.FEATS if dp.GROUP[f] == 'Cooling']
    out = []

    def _blocks(nodes, s=None):
        s = s or sel
        return [cal[n].apply(D[n].iloc[a:b])[cool].to_numpy(float)
                for n in nodes for a, b in s[n]]

    refs = {'group_all_16_nodes': dp.NODES,
            'group_excluding_node7': [n for n in dp.NODES if n != 7],
            'individual_node7': [7]}
    for name, nodes in refs.items():
        M = fit_gmm(_blocks(nodes, sel_all if name == 'individual_node7' else sel))
        T0 = float(np.percentile(M['ll'], FLOOR_PCT))
        for per in ('cal', 'eval'):
            d = D[7]
            m = d.nc.values & (d.period.values == per)
            if not m.any():
                continue
            X = cal[7].apply(d.loc[m, dp.FEATS])[cool].to_numpy(float)
            ll = score(M, X)
            out.append(dict(reference=name, nodes=len(nodes), K=M['K'], period=per,
                            frames=len(ll), ll_mean=float(ll.mean()), T0=T0,
                            unknown_rate_T0=float(np.mean(ll < T0))))
    return pd.DataFrame(out)


def label_vs_physical(D: dict) -> pd.DataFrame:
    """§12 node 18 / node 2 / rack-wide: Nagios state against shared and individual deviation."""
    res, cal, rel = C.fit_adapters(D)
    sel = C.budget(D, 'compact')
    sel_all = C.budget(D, 'all')
    Ms = fit_gmm(C.frames(D, sel, 'M1-B', cal, rel))
    T0s = float(np.percentile(Ms['ll'], FLOOR_PCT))
    rows = []
    for n in dp.NODES:
        Mi = fit_gmm(C.frames(D, {n: sel_all[n]}, 'M1-B', cal, rel, nodes=[n]))
        T0i = float(np.percentile(Mi['ll'], FLOOR_PCT))
        d = D[n]
        ev = (d.period.values == 'eval') & d.core_ok.values
        if not ev.any():
            continue
        X = C.matrix('M1-B', d.loc[ev, dp.FEATS], n, cal, rel)
        lls, lli = score(Ms, X), score(Mi, X)
        lab = d.loc[ev, 'label'].values
        pof = d.loc[ev, 'power_off_like'].values
        for name, m in (('nagios_ok', lab == 0), ('nagios_critical', lab == 2),
                        ('nagios_unknown', lab == 3), ('label_na', pd.isna(lab)),
                        ('power_off_like', pof.astype(bool))):
            if not m.any():
                continue
            rows.append(dict(node=n, state=name, frames=int(m.sum()),
                             shared_unknown_rate=float(np.mean(lls[m] < T0s)),
                             individual_unknown_rate=float(np.mean(lli[m] < T0i)),
                             shared_ll_median=float(np.median(lls[m])),
                             individual_ll_median=float(np.median(lli[m]))))
    return pd.DataFrame(rows)


def rack_wide(D: dict) -> pd.DataFrame:
    """Frames where many nodes are simultaneously labelled or simultaneously power-off-like."""
    idx = D[2].index
    lab = pd.DataFrame({n: (D[n].label.reindex(idx) == 2).astype(float) for n in dp.NODES}, index=idx)
    pof = pd.DataFrame({n: D[n].power_off_like.reindex(idx).astype(float) for n in dp.NODES}, index=idx)
    miss = pd.DataFrame({n: (~D[n].core_ok.reindex(idx).fillna(False)).astype(float) for n in dp.NODES},
                        index=idx)
    out = pd.DataFrame(dict(n_critical=lab.sum(axis=1), n_power_off=pof.sum(axis=1),
                            n_missing=miss.sum(axis=1)), index=idx)
    out['period'] = dp.period_of(idx)
    ep = []
    for col, k in (('n_critical', 8), ('n_power_off', 8), ('n_missing', 8)):
        for a, b in dp.runs(out[col].values >= k):
            ep.append(dict(kind=col, start=idx[a], end=idx[b - 1], frames=b - a,
                           max_nodes=float(out[col].values[a:b].max()), period=out.period.values[a]))
    return pd.DataFrame(ep)


def main():
    t0 = time.time()
    D = dp.load_all()
    f = node7_cooling(D)
    f.to_csv(dp.RES / 'node7_cooling_case.csv', index=False)
    print(f[f.node == 7][['fan', 'low_rpm_windows', 'low_rpm_runs', 'first_low', 'longest_run_h',
                          'rpm_median_all', 'rpm_median_when_low', 'd_cpu0_core_temp_mean']].to_string())
    print(f.groupby('node').low_rpm_windows.sum().to_string(), flush=True)
    node7_reference_sensitivity(D).to_csv(dp.RES / 'node7_reference_sensitivity.csv', index=False)
    print(pd.read_csv(dp.RES / 'node7_reference_sensitivity.csv').round(4).to_string(), flush=True)
    label_vs_physical(D).to_csv(dp.RES / 'operational_label_disagreement.csv', index=False)
    rack_wide(D).to_csv(dp.RES / 'rack_wide_events.csv', index=False)
    print(f'total {time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
