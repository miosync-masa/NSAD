"""SMD Phase 1 figures (doc/figures/smd/). Reads results/smd_phase1 only
(+ per-machine npz and labels for the time-series panels).

Usage::  python -m tests.smd.plots
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402

from tests.smd.paths import FIGURES, PER_MACHINE, RESULTS   # noqa: E402
from tests.smd.smd_datasets import label_events, load_labels, machine_ids  # noqa: E402

SERIES = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17',
          '#6a4ce2', '#ec4647']
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
CH = ['A_binary', 'B_unknown', 'C_state_nonzero', 'D_state1_exclusive']
CH_LABEL = {'A_binary': 'A native binary', 'B_unknown': 'B unknown (State 2)',
            'C_state_nonzero': 'C State≠0', 'D_state1_exclusive': 'D State 1 only'}
plt.rcParams.update({
    'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
    'xtick.color': INK2, 'ytick.color': INK2, 'axes.grid': True,
    'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.spines.top': False,
    'axes.spines.right': False, 'legend.frameon': False, 'savefig.dpi': 160,
    'lines.linewidth': 2})


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / f'{name}.png')
    plt.close(fig)


def short(m):
    return m.replace('machine-', '')


def fig1_performance():
    md = pd.read_csv(RESULTS / 'machine_metrics.csv')
    metrics = [('auroc', 'AUROC'), ('f1', 'raw point-wise F1'),
               ('event_detection_rate', 'event detection rate'),
               ('fa_per_10k_normal', 'false alarms / 10k normal frames (log)')]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    rng = np.random.default_rng(0)
    for ax, (k, title) in zip(axes, metrics):
        for i, c in enumerate(CH):
            v = md[md.channel == c][k].astype(float).dropna().values
            if len(v) == 0:
                continue
            x = i + rng.uniform(-0.15, 0.15, len(v))
            ax.scatter(x, np.maximum(v, 0.1) if 'fa_' in k else v, s=14,
                       color=SERIES[i], edgecolor='white', linewidth=0.5, zorder=3)
            med = np.median(v)
            ax.plot([i - 0.3, i + 0.3], [max(med, 0.1) if 'fa_' in k else med] * 2,
                    color=INK, lw=2, zorder=4)
        ax.set_xticks(range(4))
        ax.set_xticklabels(['A', 'B', 'C', 'D'])
        ax.set_title(title, color=INK)
        if 'fa_' in k:
            ax.set_yscale('log')
            ax.axhline(100, color=INK2, ls='--', lw=1)
            ax.text(3.4, 110, 'design ≈100', color=INK2, fontsize=7, ha='right')
        if k == 'auroc':
            ax.axhline(0.5, color=INK2, ls='--', lw=1)
    fig.suptitle('Fig 1 — per-machine detection performance, 28 machines (dot = machine, bar = median). '
                 'A binary, B unknown, C State≠0, D State 1 only; AUROC N/A for C/D',
                 color=INK, fontsize=9)
    _save(fig, 'fig1_performance_distribution')


def fig2_complementarity():
    cc = pd.read_csv(RESULTS / 'channel_complementarity.csv')
    ev = cc[cc.level == 'event'].copy()
    ev['m'] = ev.machine.map(short)
    cols = [('both', SERIES[2], 'both'), ('binary_only', SERIES[0], 'binary only'),
            ('unknown_only', SERIES[1], 'unknown only'), ('neither', '#bdbdbd', 'neither')]
    fig, ax = plt.subplots(figsize=(12, 3.8))
    bottom = np.zeros(len(ev))
    for k, col, lab in cols:
        frac = ev[k].values / ev.n.values
        ax.bar(ev.m, frac, bottom=bottom, color=col, label=lab,
               edgecolor='white', linewidth=1.5, width=0.75)
        bottom += frac
    ax.set_ylabel('fraction of label events')
    ax.set_ylim(0, 1)
    ax.tick_params(axis='x', rotation=60)
    tot = ev[['both', 'binary_only', 'unknown_only', 'neither']].sum()
    ax.set_title(f'Fig 2 — which channel detects each event (all 28 machines: both={tot.both}, '
                 f'binary-only={tot.binary_only}, unknown-only={tot.unknown_only}, '
                 f'neither={tot.neither})', color=INK)
    ax.legend(ncol=4, loc='upper center', bbox_to_anchor=(0.5, -0.28))
    _save(fig, 'fig2_state_complementarity')


def fig3_regimes():
    rs = pd.read_csv(RESULTS / 'regime_statistics.csv')
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 3.8),
                               gridspec_kw=dict(width_ratios=[3, 2]))
    for i, r in rs.iterrows():
        occ = json.loads(r.occupancy_train)
        bottom = 0.0
        for k, o in enumerate(sorted(occ, reverse=True)):
            a.bar(short(r.machine), o, bottom=bottom, color=SERIES[0],
                  alpha=1.0 - 0.17 * k, edgecolor='white', linewidth=1.5, width=0.75)
            bottom += o
    a.set_ylabel('train occupancy (regimes sorted by size)')
    a.tick_params(axis='x', rotation=60)
    a.set_title('Fig 3a — normal regime composition (K = number of segments)', color=INK)
    x = rs.unknown_rate_test_normal * 100
    b.scatter(rs.unknown_rate_train_insample * 100, np.maximum(x, 0.01), s=24,
              c=[SERIES[1] if v else SERIES[0] for v in rs.shift_confounded],
              edgecolor='white', linewidth=0.5, zorder=3)
    for _, r in rs.iterrows():
        if r.unknown_rate_test_normal >= 0.05:
            b.annotate(short(r.machine), (r.unknown_rate_train_insample * 100,
                       r.unknown_rate_test_normal * 100), fontsize=6, color=INK2,
                       xytext=(3, 0), textcoords='offset points')
    b.set_yscale('log')
    b.axhline(5, color=INK2, ls='--', lw=1)
    b.set_xlabel('State-2 rate, train in-sample (%)  [design 0.5]')
    b.set_ylabel('State-2 rate, label-normal test (%)')
    b.set_title('Fig 3b — train→test support shift (orange = shift-confounded)', color=INK)
    _save(fig, 'fig3_regime_composition')


def _ts_panel(axes, m, title):
    p = np.load(PER_MACHINE / f'{m}_nsad.npz')
    y = load_labels(m)
    t = np.arange(len(y))
    sc = np.clip(p['test_score'], 1e-3, None)
    mg = p['test_severity_margin']
    for ax in axes:
        for s, e in label_events(y):
            ax.axvspan(s, e, color='#ec4647', alpha=0.18, lw=0)
    axes[0].plot(t, sc, color=SERIES[0], lw=0.6)
    axes[0].axhline(1, color=INK2, ls='--', lw=1)
    axes[0].set_yscale('log')
    axes[0].set_ylabel('combined score')
    axes[0].set_title(title, color=INK, fontsize=9)
    axes[1].plot(t, np.sign(mg) * np.log10(1 + np.abs(mg)), color=SERIES[1], lw=0.6)
    axes[1].axhline(0, color=INK2, ls='--', lw=1)
    axes[1].set_ylabel('margin\nsign·log10(1+|m|)')
    st = p['test_state']
    axes[2].scatter(t[st == 1], np.ones((st == 1).sum()), s=1, color=SERIES[0])
    axes[2].scatter(t[st == 2], 2 * np.ones((st == 2).sum()), s=1, color=SERIES[1])
    axes[2].set_yticks([1, 2])
    axes[2].set_yticklabels(['State 1', 'State 2'])
    axes[2].set_ylim(0.5, 2.5)
    axes[2].set_xlabel('test frame (red = label event)')


def fig4_timeseries():
    md = pd.read_csv(RESULTS / 'machine_metrics.csv')
    a = md[md.channel == 'A_binary'].set_index('machine')
    rs = pd.read_csv(RESULTS / 'regime_statistics.csv').set_index('machine')
    best = a.auroc.idxmax()
    worst = a.auroc.idxmin()
    flooded = rs.unknown_rate_test_normal.idxmax()
    picks = [(best, f'{best}: best channel-A AUROC ({a.auroc[best]:.3f})'),
             (worst, f'{worst}: worst channel-A AUROC ({a.auroc[worst]:.3f})'),
             (flooded, f'{flooded}: highest State-2 rate on normal frames '
                       f'({100 * rs.unknown_rate_test_normal[flooded]:.1f}%)')]
    seen = []
    for m, title in picks:
        if m in seen:
            continue
        seen.append(m)
        fig, axes = plt.subplots(3, 1, figsize=(12, 5), sharex=True,
                                 gridspec_kw=dict(height_ratios=[2, 2, 1]))
        _ts_panel(axes, m, 'Fig 4 — ' + title)
        _save(fig, f'fig4_timeseries_{m}')


def fig5_preonset():
    d = np.load(RESULTS / 'pre_onset_trajectories.npz')
    off = d['offsets']
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.3))
    specs = [('margin', 'severity margin (symlog)'), ('score', 'combined score'),
             ('conf', 'regime confidence'), ('state2', 'State-2 fraction')]
    for ax, (k, lab) in zip(axes, specs):
        for arr, col, name in ((d[f'event_{k}'], SERIES[1], 'events'),
                               (d[f'control_{k}'], SERIES[0], 'controls')):
            arr = np.asarray(arr, dtype=float)
            if k == 'state2':
                ax.plot(off, np.nanmean(arr, axis=0), color=col, label=name)
            else:
                med = np.nanmedian(arr, axis=0)
                q1, q3 = np.nanpercentile(arr, [25, 75], axis=0)
                ax.plot(off, med, color=col, label=name)
                ax.fill_between(off, q1, q3, color=col, alpha=0.18, lw=0)
        ax.axvline(0, color=INK, lw=1)
        ax.set_title(lab, color=INK)
        ax.set_xlabel('frames from label onset')
        if k == 'margin':
            ax.set_yscale('symlog')
        if k == 'score':
            ax.set_yscale('log')
    axes[0].legend()
    fig.suptitle(f'Fig 5 — event-aligned trajectories (median + IQR; n_events={len(d["event_margin"])}, '
                 f'controls = first matched control, W=120)', color=INK, fontsize=9)
    _save(fig, 'fig5_preonset_trajectories')


def fig6_margins():
    fig, ax = plt.subplots(figsize=(13, 3.8))
    data_n, data_a, labels = [], [], []
    for m in machine_ids():
        p = np.load(PER_MACHINE / f'{m}_nsad.npz')
        y = load_labels(m).astype(bool)
        mg = p['test_severity_margin']
        f = lambda v: np.sign(v) * np.log10(1 + np.abs(v))
        data_n.append(f(mg[~y]))
        data_a.append(f(mg[y]))
        labels.append(short(m))
    pos = np.arange(len(labels))
    for arr, dx, col, name in ((data_n, -0.18, SERIES[0], 'label-normal'),
                               (data_a, 0.18, SERIES[1], 'label-anomaly')):
        bp = ax.boxplot(arr, positions=pos + dx, widths=0.32, showfliers=False,
                        patch_artist=True, medianprops=dict(color=INK))
        for b in bp['boxes']:
            b.set_facecolor(col)
            b.set_edgecolor(col)
        ax.plot([], [], color=col, lw=6, label=name)
    ax.axhline(0, color=INK2, ls='--', lw=1)
    ax.set_xticks(pos)
    ax.set_xticklabels(labels, rotation=60)
    ax.set_ylabel('severity margin, sign·log10(1+|m|)')
    ax.set_title('Fig 6 — severity margin distributions per machine (0 = support floor; >0 = State 2)',
                 color=INK)
    ax.legend(loc='upper left')
    _save(fig, 'fig6_margin_distributions')


def fig7_delays():
    em = pd.read_csv(RESULTS / 'event_metrics.csv')
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), sharey=True)
    bins = np.r_[0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 4000]
    for ax, (c, col) in zip(axes, zip(CH[:3], SERIES[:3])):
        d = em[f'{c}_delay'].dropna()
        und = int(em[f'{c}_delay'].isna().sum())
        ax.hist(d + 0.5, bins=bins + 0.5, color=col, edgecolor='white', linewidth=1.5)
        ax.set_xscale('log')
        ax.set_title(f'{CH_LABEL[c]}: median {d.median():.0f} f; undetected {und}/{len(em)}',
                     color=INK)
        ax.set_xlabel('delay from label onset (frames, log)')
    axes[0].set_ylabel('events')
    _save(fig, 'fig7_detection_delay')


def fig8_profile():
    pr = pd.read_csv(RESULTS / 'computational_profile.csv')
    pr = pr[pr.status == 'ok']
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 3.4))
    x = np.arange(len(pr))
    a.bar(x - 0.2, pr.fit_s / 60, width=0.4, color=SERIES[0], label='fit (train)')
    a.bar(x + 0.2, pr.inference_s / 60, width=0.4, color=SERIES[1], label='inference (test)')
    a.set_xticks(x)
    a.set_xticklabels(pr.machine.map(short), rotation=60)
    a.set_ylabel('wall minutes (1 BLAS thread)')
    a.legend()
    a.set_title('Fig 8a — runtime per machine', color=INK)
    b.scatter(pr.n_train, pr.peak_rss_mb, color=SERIES[0], s=24, edgecolor='white')
    b.set_xlabel('train frames')
    b.set_ylabel('peak RSS (MB)')
    b.set_title('Fig 8b — peak memory (chunked kernel)', color=INK)
    _save(fig, 'fig8_runtime_memory')


def main():
    fig1_performance()
    fig2_complementarity()
    fig3_regimes()
    fig4_timeseries()
    fig5_preonset()
    fig6_margins()
    fig7_delays()
    fig8_profile()
    print('figures ->', FIGURES)


if __name__ == '__main__':
    main()
