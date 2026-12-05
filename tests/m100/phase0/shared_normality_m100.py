"""M100 Phase 0 — shared-normality audit across rack-0 nodes (descriptive only, nothing fitted).

Uses only the normal-candidate segments written by audit_m100.py (label OK, no feature NaN,
>= 6 h away from any anomaly label / NA label / missing row, >= 24 h long).

Core features are the documented 15-min ``_avg`` columns present on every rack-0 node, plus
DERIVED per-group means (marked ``derived:``) over sensor families whose members differ by node
(the set of reporting CPU cores differs between nodes).

Writes results/m100_phase0/shared_normality_{features,distribution,node_distance,correlation_pairs,
same_time,relations,states,summary}.{csv,json}

Usage::  python -m tests.m100.phase0.shared_normality_m100
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from tests.m100.phase0.m100_data import RESULTS, STEP, load_node

DIRECT = ['total_power', 'p0_power', 'p1_power', 'p0_mem_power', 'p1_mem_power', 'p0_io_power',
          'p1_io_power', 'ps0_input_power', 'ps1_input_power', 'fan_disk_power',
          'ambient', 'pcie', 'p0_vdd_temp', 'p1_vdd_temp']
DERIVED = {  # name -> regex over *_avg base metrics (mean over available members)
    'derived:cpu0_core_temp_mean': r'^p0_core\d+_temp$',
    'derived:cpu1_core_temp_mean': r'^p1_core\d+_temp$',
    'derived:dimm_temp_mean': r'^dimm\d+_temp$',
    'derived:gpu_core_temp_mean': r'^gpu\d+_core_temp$',
    'derived:gpu_mem_temp_mean': r'^gpu\d+_mem_temp$',
    'derived:fan_rpm_mean': r'^fan\d+_\d+$',
}
GROUP = {'total_power': 'Power', 'p0_power': 'Power', 'p1_power': 'Power', 'p0_mem_power': 'Power',
         'p1_mem_power': 'Power', 'p0_io_power': 'Power', 'p1_io_power': 'Power',
         'ps0_input_power': 'Power', 'ps1_input_power': 'Power', 'fan_disk_power': 'Power',
         'ambient': 'Thermal', 'pcie': 'Thermal', 'p0_vdd_temp': 'Thermal', 'p1_vdd_temp': 'Thermal',
         'derived:cpu0_core_temp_mean': 'Thermal', 'derived:cpu1_core_temp_mean': 'Thermal',
         'derived:dimm_temp_mean': 'Thermal', 'derived:gpu_core_temp_mean': 'Thermal',
         'derived:gpu_mem_temp_mean': 'Thermal', 'derived:fan_rpm_mean': 'Cooling'}
FEATS = list(GROUP)
# declared operating-state bins on total_power avg (W); heuristic, reported as such
STATES = [('idle-like', 0, 440), ('intermediate', 440, 1000), ('high', 1000, np.inf)]
SEED = 20261205


def node_frame(n: int) -> pd.DataFrame:
    d = load_node(n).set_index('timestamp')
    out = pd.DataFrame({f: d[f'{f}_avg'] for f in DIRECT}, index=d.index)
    for name, rx in DERIVED.items():
        cols = [c for c in d.columns if c.endswith('_avg') and pd.Series([c[:-4]]).str.match(rx).iloc[0]]
        out[name] = d[cols].mean(axis=1, skipna=False)
    out['cpu_power'] = out.p0_power + out.p1_power
    return out


def normal_frames():
    seg = pd.read_csv(RESULTS / 'normal_candidate_segments.csv', parse_dates=['start', 'end'])
    out = {}
    for n, s in seg.groupby('node'):
        f = node_frame(n)
        m = np.zeros(len(f), bool)
        for _, r in s.iterrows():
            m |= (f.index >= r.start) & (f.index < r.end)
        out[n] = f[m].dropna()
    return out


def corr_dist(a, b):
    iu = np.triu_indices_from(a, 1)
    return float(np.nanmean(np.abs(a[iu] - b[iu])))


def main():
    rng = np.random.default_rng(SEED)
    N = normal_frames()
    nodes = sorted(N)
    pooled = pd.concat(N.values())
    piqr = (pooled[FEATS].quantile(.75) - pooled[FEATS].quantile(.25)).replace(0, np.nan)
    pd.DataFrame(dict(feature=FEATS, group=[GROUP[f] for f in FEATS],
                      derived=[f.startswith('derived:') for f in FEATS],
                      pooled_median=pooled[FEATS].median().values, pooled_iqr=piqr.values)) \
        .to_csv(RESULTS / 'shared_normality_features.csv', index=False)

    # ---- A. distributions -------------------------------------------------------
    med = pd.DataFrame({n: N[n][FEATS].median() for n in nodes}).T
    iqr = pd.DataFrame({n: N[n][FEATS].quantile(.75) - N[n][FEATS].quantile(.25) for n in nodes}).T
    rows = []
    for f in FEATS:
        ks = []
        for i, a in enumerate(nodes):
            for b in nodes[i + 1:]:
                x, y = np.sort(N[a][f].values), np.sort(N[b][f].values)
                grid_ = np.union1d(x, y)
                ks.append(np.max(np.abs(np.searchsorted(x, grid_, 'right') / len(x)
                                        - np.searchsorted(y, grid_, 'right') / len(y))))
        rows.append(dict(feature=f, group=GROUP[f], node_median_min=med[f].min(), node_median_max=med[f].max(),
                         median_spread_over_pooled_iqr=float((med[f].max() - med[f].min()) / piqr[f]),
                         node_iqr_median=float(iqr[f].median()), ks_pairwise_median=float(np.median(ks)),
                         ks_pairwise_max=float(np.max(ks))))
    dist = pd.DataFrame(rows)
    dist.to_csv(RESULTS / 'shared_normality_distribution.csv', index=False)
    z = (med - pooled[FEATS].median()) / piqr
    D = pd.DataFrame([[float(np.nanmedian(np.abs(z.loc[a] - z.loc[b]))) for b in nodes] for a in nodes],
                     index=nodes, columns=nodes)

    # ---- B. correlation structure ------------------------------------------------
    C = {n: N[n][FEATS].rank().corr().values for n in nodes}
    within = {}
    for n in nodes:
        h = len(N[n]) // 2
        within[n] = corr_dist(N[n][FEATS].iloc[:h].rank().corr().values, N[n][FEATS].iloc[h:].rank().corr().values)
    CD = pd.DataFrame([[corr_dist(C[a], C[b]) for b in nodes] for a in nodes], index=nodes, columns=nodes)
    pairs = [dict(node_a=a, node_b=b, median_profile_distance=D.loc[a, b], corr_structure_distance=CD.loc[a, b])
             for i, a in enumerate(nodes) for b in nodes[i + 1:]]
    pd.DataFrame(pairs).to_csv(RESULTS / 'shared_normality_correlation_pairs.csv', index=False)
    nd = D.add_prefix('dist_').join(CD.add_prefix('corr_'))
    nd['within_node_corr_half_split'] = pd.Series(within)
    nd.to_csv(RESULTS / 'shared_normality_node_distance.csv', index_label='node')
    pooled_corr = pooled[FEATS].rank().corr()
    pooled_corr.to_csv(RESULTS / 'shared_normality_pooled_spearman.csv')

    # ---- C. same-time comparison --------------------------------------------------
    W = {f: pd.DataFrame({n: N[n][f] for n in nodes}) for f in FEATS}
    st = []
    for f in FEATS:
        w = W[f].dropna()
        cc = w.corr().values[np.triu_indices(len(nodes), 1)]
        cross_cv = (w.std(axis=1) / w.mean(axis=1).abs()).median()
        st.append(dict(feature=f, group=GROUP[f], common_timestamps=len(w),
                       crossnode_pearson_median=float(np.nanmedian(cc)), crossnode_pearson_min=float(np.nanmin(cc)),
                       crossnode_cv_median=float(cross_cv),
                       crossnode_sd_median=float(w.std(axis=1).median())))
    # lag of ambient between nodes on the 15-min grid
    amb = pd.DataFrame({n: node_frame(n)['ambient'] for n in nodes}).asfreq(STEP)
    lags = []
    ref = nodes[0]
    for n in nodes[1:]:
        cs = {L: amb[ref].corr(amb[n].shift(L)) for L in range(-4, 5)}
        lags.append(max(cs, key=cs.get))
    same = pd.DataFrame(st)
    same.to_csv(RESULTS / 'shared_normality_same_time.csv', index=False)

    # ---- D. physical relations per node ----------------------------------------------
    def fit(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        if np.std(x) < 1e-9:
            return np.nan, np.nan
        b = np.polyfit(x, y, 1)[0]
        return float(b), float(np.corrcoef(x, y)[0, 1])
    REL = [('cpu_power', 'derived:cpu0_core_temp_mean', 'Power->Thermal (CPU)', 'degC/W'),
           ('total_power', 'derived:gpu_core_temp_mean', 'Power->Thermal (GPU, total power as proxy)', 'degC/W'),
           ('p0_mem_power', 'derived:dimm_temp_mean', 'Power->Thermal (memory)', 'degC/W'),
           ('total_power', 'derived:fan_rpm_mean', 'Power->Cooling', 'RPM/W'),
           ('derived:fan_rpm_mean', 'derived:cpu0_core_temp_mean', 'Cooling<->Thermal (CPU)', 'degC/RPM'),
           ('ambient', 'derived:cpu0_core_temp_mean', 'Inlet->Thermal (CPU)', 'degC/degC'),
           ('ambient', 'derived:fan_rpm_mean', 'Inlet->Cooling', 'RPM/degC'),
           ('ps0_input_power', 'ps1_input_power', 'PSU0<->PSU1', 'W/W')]
    rel = []
    for n in nodes:
        f = N[n].copy()
        f['cpu_power'] = f.p0_power + f.p1_power
        for x, y, lab, unit in REL:
            b, r = fit(f[x], f[y])
            rel.append(dict(node=n, relation=lab, x=x, y=y, slope=b, unit=unit, pearson_r=r, n=len(f)))
    rel = pd.DataFrame(rel)
    rel.to_csv(RESULTS / 'shared_normality_relations.csv', index=False)

    # ---- E. operating states ----------------------------------------------------------
    srows = []
    for n in nodes:
        f = N[n]
        for name, lo, hi in STATES:
            m = (f.total_power >= lo) & (f.total_power < hi)
            srows.append(dict(node=n, state=name, frac_rows=float(m.mean()), rows=int(m.sum()),
                              cpu_temp_median=float(f.loc[m, 'derived:cpu0_core_temp_mean'].median()) if m.any() else np.nan,
                              gpu_temp_median=float(f.loc[m, 'derived:gpu_core_temp_mean'].median()) if m.any() else np.nan,
                              fan_median=float(f.loc[m, 'derived:fan_rpm_mean'].median()) if m.any() else np.nan))
    states = pd.DataFrame(srows)
    states.to_csv(RESULTS / 'shared_normality_states.csv', index=False)
    state_corr = {}
    for name, lo, hi in STATES:
        Cs = {n: N[n][(N[n].total_power >= lo) & (N[n].total_power < hi)][FEATS] for n in nodes}
        Cs = {n: c.rank().corr().values for n, c in Cs.items() if len(c) >= 200}
        ks = sorted(Cs)
        state_corr[name] = dict(n_nodes=len(ks), mean_between_node_corr_distance=float(np.mean(
            [corr_dist(Cs[a], Cs[b]) for i, a in enumerate(ks) for b in ks[i + 1:]])) if len(ks) > 1 else None)

    offd = CD.values[np.triu_indices(len(nodes), 1)]
    summ = dict(
        nodes=nodes, normal_rows_per_node={int(n): len(N[n]) for n in nodes},
        n_features=len(FEATS),
        distribution=dict(median_ks=float(dist.ks_pairwise_median.median()),
                          features_median_spread_gt_1_iqr=dist[dist.median_spread_over_pooled_iqr > 1].feature.tolist()),
        correlation=dict(between_node_mean_abs_drho_median=float(np.median(offd)),
                         between_node_max=float(offd.max()),
                         within_node_half_split_median=float(np.median(list(within.values()))),
                         within_node_half_split_max=float(np.max(list(within.values())))),
        same_time=dict(ambient_best_lag_steps_vs_first_node=dict(zip(map(int, nodes[1:]), map(int, lags))),
                       top_synchronous=same.sort_values('crossnode_pearson_median', ascending=False)
                       .head(5)[['feature', 'crossnode_pearson_median']].to_dict('records')),
        relations=rel.groupby('relation').agg(slope_median=('slope', 'median'),
                                              slope_cv=('slope', lambda s: float(s.std() / abs(s.mean()))),
                                              r_median=('pearson_r', 'median'), r_min=('pearson_r', 'min'))
        .reset_index().to_dict('records'),
        state_occupancy=states.groupby('state').frac_rows.median().to_dict(),
        state_between_node_corr_distance=state_corr,
        bootstrap_seed_unused=SEED)
    (RESULTS / 'shared_normality_summary.json').write_text(json.dumps(summ, indent=1, default=float))
    print(json.dumps(summ, indent=1, default=float)[:6000])


if __name__ == '__main__':
    main()
