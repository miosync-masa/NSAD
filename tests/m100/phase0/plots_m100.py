"""M100 Phase 0 figures -> doc/figures/m100_phase0/.

Usage::  python -m tests.m100.phase0.plots_m100
"""

from __future__ import annotations

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402
from matplotlib.colors import ListedColormap   # noqa: E402

from tests.m100.phase0.m100_data import FIGURES, RESULTS, load_node   # noqa: E402
from tests.m100.phase0.shared_normality_m100 import FEATS, GROUP, node_frame   # noqa: E402

NODES = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 16, 17, 18, 19]
STATE_COL = {0: '#4daf4a', 2: '#e41a1c', 3: '#984ea3'}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=120)
    plt.close(fig)


def shade_labels(ax, v: pd.Series):
    """Shade CRITICAL/UNKNOWN (red/purple) and NA label (grey) rows."""
    for val, col in ((2, '#e41a1c'), (3, '#984ea3'), ('na', '#999999')):
        m = (v.isna() if val == 'na' else (v == val)).values.astype(bool)
        d = np.diff(np.r_[0, m.astype(int), 0])
        for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
            ax.axvspan(v.index[s], v.index[min(e, len(v) - 1)], color=col, alpha=.18, lw=0)


def panels(n, t0, t1, title, name):
    f = node_frame(n).loc[t0:t1]
    d = load_node(n).set_index('timestamp').loc[t0:t1]
    idx = pd.date_range(f.index.min(), f.index.max(), freq='15min')
    f, v = f.reindex(idx), d['value'].astype('float').reindex(idx)
    fig, ax = plt.subplots(4, 1, figsize=(13, 9), sharex=True)
    ax[0].plot(f.total_power, label='total_power'); ax[0].plot(f.ps0_input_power, label='ps0_input_power')
    ax[0].plot(f.ps1_input_power, label='ps1_input_power'); ax[0].set_ylabel('W (Power)')
    ax[1].plot(f.p0_power, label='p0_power'); ax[1].plot(f.p1_power, label='p1_power')
    ax[1].plot(f.p0_mem_power, label='p0_mem_power'); ax[1].plot(f.p0_io_power, label='p0_io_power'); ax[1].set_ylabel('W (CPU/Mem power)')
    for c in ('ambient', 'derived:cpu0_core_temp_mean', 'derived:gpu_core_temp_mean', 'derived:dimm_temp_mean', 'pcie'):
        ax[2].plot(f[c], label=c.replace('derived:', 'd:'))
    ax[2].set_ylabel('°C (Thermal)')
    ax[3].plot(f['derived:fan_rpm_mean'], label='d:fan_rpm_mean', color='k'); ax[3].set_ylabel('RPM (Cooling)')
    for a in ax:
        shade_labels(a, v)
        a.legend(fontsize=7, loc='upper right')
    ax[0].set_title(f'{title} — node {n} (shading: red CRITICAL, purple UNKNOWN, grey no label; gaps = missing)')
    save(fig, name)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    ns = pd.read_csv(RESULTS / 'node_summary.csv')
    ev = pd.read_csv(RESULTS / 'event_summary.csv', parse_dates=['start', 'end'])
    seg = pd.read_csv(RESULTS / 'normal_candidate_segments.csv', parse_dates=['start', 'end'])

    # fig1 daily label / availability matrix
    days = None
    M = {}
    for n in NODES:
        d = load_node(n).set_index('timestamp')
        idx = pd.date_range('2020-03-09', '2022-09-29', freq='15min', tz='UTC')
        v = d['value'].astype('float').reindex(idx)
        pres = pd.Series(idx.isin(d.index), index=idx)
        code = pd.Series(np.where(~pres, 0, np.where(v.isna(), 1, np.where(v == 0, 2, np.where(v == 2, 3, 4)))), index=idx)
        M[n] = code.resample('1D').agg(lambda x: np.bincount(x.astype(int), minlength=5).argmax() if len(x) else 0)
        days = M[n].index
    A = np.array([M[n].values for n in NODES])
    cmap = ListedColormap(['white', '#bbbbbb', '#4daf4a', '#e41a1c', '#984ea3'])
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.imshow(A, aspect='auto', cmap=cmap, vmin=-.5, vmax=4.5, interpolation='nearest')
    ax.set_yticks(range(len(NODES)), NODES)
    tk = np.arange(0, len(days), 90)
    ax.set_xticks(tk, [days[i].strftime('%Y-%m') for i in tk], rotation=45)
    ax.set_title('Daily majority state per node: white missing, grey no Nagios label, green OK(0), red CRITICAL(2), purple UNKNOWN(3)')
    ax.set_ylabel('node (rack 0)')
    save(fig, 'fig1_label_availability_timeline.png')

    # fig2 representative normal segment (longest segment of node 9, first 7 days)
    s = seg[seg.node == 9].sort_values('hours').iloc[-1]
    panels(9, s.start, min(s.end, s.start + pd.Timedelta('7D')), 'Normal-candidate segment (7 days)', 'fig2_normal_segment_node9.png')

    # fig3 representative long anomaly (node 18: longest event with features present) ±3 days
    ep = pd.read_csv(RESULTS / 'episode_summary.csv', parse_dates=['start', 'end'])
    e = ep[(ep.node == 18) & ep.span_h.between(24, 400)].sort_values('span_h').iloc[-1]
    panels(18, e.start - pd.Timedelta('3D'), e.end + pd.Timedelta('3D'),
           f'CRITICAL episode (merged, span {e.span_h:.1f} h) ±3 days', 'fig3_anomaly_episode_node18.png')
    # fig4 a heavy-anomaly node (node 4: an episode of 24-200 h)
    e = ep[(ep.node == 2) & ep.span_h.between(12, 200)].sort_values('span_h').iloc[-1]
    panels(2, e.start - pd.Timedelta('3D'), e.end + pd.Timedelta('3D'),
           f'CRITICAL episode (merged, span {e.span_h:.1f} h) ±3 days', 'fig4_anomaly_episode_node2.png')

    # fig5 pooled Spearman correlation (normal candidates), grouped by physical system
    C = pd.read_csv(RESULTS / 'shared_normality_pooled_spearman.csv', index_col=0)
    order = sorted(FEATS, key=lambda f: (GROUP[f], f))
    C = C.loc[order, order]
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(C.values, cmap='RdBu_r', vmin=-1, vmax=1)
    lab = [f"{GROUP[f][0]}:{f.replace('derived:', 'd:')}" for f in order]
    ax.set_xticks(range(len(order)), lab, rotation=90, fontsize=7)
    ax.set_yticks(range(len(order)), lab, fontsize=7)
    plt.colorbar(im, label='Spearman ρ (pooled normal candidates, 16 nodes)')
    ax.set_title('Correlation structure by physical system (P Power, T Thermal, C Cooling)')
    save(fig, 'fig5_pooled_correlation_by_system.png')

    # fig6 node distance matrices
    nd = pd.read_csv(RESULTS / 'shared_normality_node_distance.csv', index_col=0)
    nodes = list(nd.index)
    D = nd[[f'dist_{n}' for n in nodes]].values
    CD = nd[[f'corr_{n}' for n in nodes]].values
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    for a, X, t in ((ax[0], D, 'median-profile distance (pooled-IQR units)'), (ax[1], CD, 'correlation-structure distance (mean |Δρ|)')):
        im = a.imshow(X, cmap='viridis')
        a.set_xticks(range(len(nodes)), nodes, fontsize=7)
        a.set_yticks(range(len(nodes)), nodes, fontsize=7)
        a.set_title(t)
        plt.colorbar(im, ax=a)
    off = CD[np.triu_indices(len(nodes), 1)]
    ax[2].hist(off, bins=20, alpha=.7, label='between nodes (pairs)')
    ax[2].hist(nd.within_node_corr_half_split, bins=10, alpha=.7, label='within node (1st vs 2nd half)')
    ax[2].set(xlabel='mean |Δρ|', title='correlation-structure distance')
    ax[2].legend()
    save(fig, 'fig6_node_distances.png')

    # fig7 physical relations per node
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for n in nodes:
        f = node_frame(n).dropna()
        s = seg[seg.node == n]
        m = np.zeros(len(f), bool)
        for _, r in s.iterrows():
            m |= (f.index >= r.start) & (f.index < r.end)
        f = f[m].sample(min(1500, m.sum()), random_state=0)
        ax[0].scatter(f.cpu_power, f['derived:cpu0_core_temp_mean'], s=2, alpha=.4, label=str(n))
        ax[1].scatter(f.ambient, f['derived:cpu0_core_temp_mean'], s=2, alpha=.4)
        ax[2].scatter(f['derived:cpu0_core_temp_mean'], f['derived:fan_rpm_mean'], s=2, alpha=.4)
    ax[0].set(xlabel='p0_power + p1_power (W)', ylabel='d:cpu0 core temp mean (°C)', title='Power → CPU temperature')
    ax[1].set(xlabel='ambient inlet (°C)', ylabel='d:cpu0 core temp mean (°C)', title='Inlet → CPU temperature')
    ax[2].set(xlabel='d:cpu0 core temp mean (°C)', ylabel='d:fan rpm mean', title='CPU temperature ↔ fans')
    ax[0].legend(fontsize=6, markerscale=4, ncol=2)
    save(fig, 'fig7_physical_relations.png')

    # fig8 events: duration and concurrency
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    for grp, sub in (('nodes 2-6', ev[ev.node <= 6]), ('nodes 7-19', ev[ev.node >= 7])):
        ax[0].hist(np.log10(sub.duration_h), bins=30, alpha=.6, label=grp)
        ax[1].hist(sub.other_nodes_in_anomaly_median, bins=np.arange(-.5, 16), alpha=.6, label=grp)
    ax[0].set(xlabel='log10 event duration (h)', title='Nagios CRITICAL/UNKNOWN episode durations')
    ax[1].set(xlabel='median # other rack-0 nodes simultaneously labelled', title='label concurrency during episode')
    ax[0].legend(); ax[1].legend()
    save(fig, 'fig8_event_duration_concurrency.png')

    # fig9 daily median total power per node
    fig, ax = plt.subplots(figsize=(14, 4))
    for n in NODES:
        p = load_node(n).set_index('timestamp').total_power_avg.resample('1D').median()
        ax.plot(p, lw=.7)
    ax.set(ylabel='daily median total_power (W)', title='Rack-0 node power over the whole period (16 nodes)')
    save(fig, 'fig9_total_power_timeline.png')
    print(sorted(p.name for p in FIGURES.glob('*.png')))


if __name__ == '__main__':
    main()
