"""Phase 2B-K figures -> doc/figures/smd_phase2b_k/.

Usage::  python -m tests.smd.phase2b_k.plots_k
"""

from __future__ import annotations

import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402

from tests.smd.paths import REPO_ROOT   # noqa: E402

OUT = REPO_ROOT / 'results' / 'smd_phase2b_k'
FIG = REPO_ROOT / 'doc' / 'figures' / 'smd_phase2b_k'
GC = {1: '#1f77b4', 2: '#ff7f0e', 3: '#2ca02c'}
KMAXES = (5, 10, 20, 40, 60)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=130)
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    bic = pd.read_csv(OUT / 'bic_vs_K.csv')
    sel = pd.read_csv(OUT / 'selected_K.csv')
    cv = pd.read_csv(OUT / 'k_curve_metrics.csv')
    mm = pd.read_csv(OUT / 'machine_metrics.csv')
    pc = pd.read_csv(OUT / 'paired_comparison.csv')
    comp = pd.read_csv(OUT / 'regime_machine_composition.csv')
    u = cv[cv.rule == 'unknown05']
    ctl = mm[(mm.rule == 'unknown05') & mm.condition.isin(['A1', 'A2', 'B2'])]

    # fig1 BIC vs K
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for i, g in enumerate((1, 2, 3)):
        b = bic[bic.group == g]
        ax[i].plot(b.K, b.bic, '-', color=GC[g])
        ax[i].plot(b.K[~b.eligible], b.bic[~b.eligible], 'x', color='k', label='ineligible (<50 frames)')
        for km in KMAXES:
            k = int(sel[(sel.group == g) & (sel.K_max == km)].selected_K.iloc[0])
            ax[i].axvline(k, ls=':', color='grey')
            ax[i].annotate(f'KM{km}', (k, b.bic.max()), rotation=90, fontsize=7, va='top')
        ax[i].set(title=f'G{g}: BIC vs K', xlabel='K', ylabel='BIC')
        ax[i].legend(fontsize=7)
    save(fig, 'fig1_bic_vs_K.png')

    # fig2 per-group median AUROC / unknown rate vs K
    fig, ax = plt.subplots(2, 3, figsize=(14, 7), sharex=True)
    for i, g in enumerate((1, 2, 3)):
        s = u[u.group == g].groupby('K')
        c = ctl[ctl.group == g].groupby('condition')
        ax[0, i].plot(s.auroc.median(), color=GC[g], label='GMM ll (median)')
        ax[1, i].plot(s.unknown_rate_eval_normal.median(), color=GC[g], label='median')
        ax[1, i].plot(s.unknown_rate_eval_normal.apply(lambda x: (x >= 0.05).sum()) / 100, '--',
                      color=GC[g], alpha=.6, label='flooded count / 100')
        for cond, ls in (('A1', '-'), ('A2', '--'), ('B2', ':')):
            ax[0, i].axhline(c.auroc.median()[cond], color='k', ls=ls, lw=.8, label=f'{cond} NSAD-B')
            ax[1, i].axhline(c.unknown_rate_eval_normal.median()[cond], color='k', ls=ls, lw=.8, label=cond)
        for km in KMAXES:
            k = int(sel[(sel.group == g) & (sel.K_max == km)].selected_K.iloc[0])
            ax[0, i].axvline(k, ls=':', color='grey', lw=.6)
            ax[1, i].axvline(k, ls=':', color='grey', lw=.6)
        ax[0, i].set(title=f'G{g}', ylabel='AUROC (-ll)')
        ax[1, i].set(xlabel='K', ylabel='unknown rate (0.5% floor)')
        ax[0, i].legend(fontsize=6)
        ax[1, i].legend(fontsize=6)
    save(fig, 'fig2_group_auroc_unknown_vs_K.png')

    # fig3 all-28 curves for both rules
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for rule, ls in (('unknown05', '-'), ('gmm1pct', '--')):
        s = cv[cv.rule == rule].groupby('K')
        ax[0].plot(s.auroc.median(), ls=ls, label=rule)
        ax[1].plot(s.f1.median(), ls=ls, label=rule)
        ax[2].plot(s.event_detection_rate.median(), ls=ls, label=f'{rule} event det.')
        ax[2].plot(s.in_event_occupancy_mean.median(), ls=ls, alpha=.6, label=f'{rule} occupancy')
    for a, t in zip(ax, ('median AUROC (28)', 'median raw F1 (28)', 'event detection / occupancy')):
        a.set(title=t, xlabel='K (fixed, all groups)')
        a.legend(fontsize=7)
    save(fig, 'fig3_all28_curves_vs_K.png')

    # fig4 focus machines
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for m, c in (('machine-1-8', 'tab:red'), ('machine-3-5', 'tab:purple')):
        s = u[u.machine == m].sort_values('K')
        ax[0].plot(s.K, s.auroc, color=c, label=m)
        ax[1].plot(s.K, s.unknown_rate_eval_normal, color=c, label=m)
        cc = ctl[ctl.machine == m].set_index('condition')
        for cond, mk in (('A1', 'o'), ('A2', 's'), ('B2', '^')):
            ax[0].plot(62, cc.loc[cond, 'auroc'], mk, color=c)
            ax[1].plot(62, cc.loc[cond, 'unknown_rate_eval_normal'], mk, color=c)
    ax[0].set(title='AUROC vs K (markers at right: A1 o, A2 s, B2 ^)', xlabel='K')
    ax[1].set(title='unknown rate vs K', xlabel='K')
    ax[0].legend()
    save(fig, 'fig4_focus_machines.png')

    # fig5 paired forest vs A1 / vs KM5
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for j, mt in enumerate(('auroc', 'unknown_rate_eval_normal')):
        rows = []
        for c in [f'KM{k}' for k in KMAXES]:
            for base in ('A1', 'A2', 'KM5'):
                q = pc[(pc.rule == 'unknown05') & (pc.condition == c) & (pc.control == base)
                       & (pc.metric == mt) & (pc.group == 'all')]
                if len(q):
                    rows.append((f'{c} vs {base}', *q[['delta_median', 'ci_lo', 'ci_hi']].iloc[0]))
        for i, (lab, d, lo, hi) in enumerate(rows):
            ax[j].errorbar(d, i, xerr=[[d - lo], [hi - d]], fmt='o', color='k')
        ax[j].set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=7)
        ax[j].axvline(0, color='grey')
        ax[j].set(title=f'Δ median {mt} (95% CI)')
    save(fig, 'fig5_paired_forest.png')

    # fig6 per-machine ΔAUROC vs A1 heatmap
    w = mm[mm.rule == 'unknown05'].pivot_table(index='machine', columns='condition', values='auroc')
    cols = ['A2', 'B2'] + [f'KM{k}' for k in KMAXES]
    D = w[cols].sub(w['A1'], axis=0)
    fig, ax = plt.subplots(figsize=(7, 9))
    im = ax.imshow(D.values, cmap='RdBu', vmin=-.3, vmax=.3, aspect='auto')
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(D)), D.index, fontsize=7)
    plt.colorbar(im, label='ΔAUROC vs A1')
    ax.set_title('per-machine ΔAUROC (channel B / -ll) vs A1')
    save(fig, 'fig6_machine_delta_auroc.png')

    # fig7 NMI / regime classes vs selected K
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for g in (1, 2, 3):
        s = comp[comp.group == g].sort_values('K')
        ax[0].plot(s.K, s.normalized_MI, 'o-', color=GC[g], label=f'G{g} ref')
        ax[0].plot(s.K, s.normalized_MI_eval_normal, 's--', color=GC[g], alpha=.6, label=f'G{g} eval-normal')
        ax[1].plot(s.K, s.n_machine_specific / s.K, 'o-', color=GC[g], label=f'G{g} machine-specific share')
    ax[0].set(title='NMI(machine; regime)', xlabel='selected K')
    ax[1].set(title='share of machine-specific regimes', xlabel='selected K')
    ax[0].legend(fontsize=7)
    ax[1].legend(fontsize=7)
    save(fig, 'fig7_nmi_vs_K.png')

    # fig8 compute
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for g in (1, 2, 3):
        b = bic[bic.group == g]
        ax[0].plot(b.K, b.fit_s, color=GC[g], label=f'G{g}')
        ax[1].plot(b.K, b.model_bytes / 1e6, color=GC[g], label=f'G{g}')
        ax[2].plot(b.K, b.peak_rss_mb, color=GC[g], label=f'G{g}')
    for a, t in zip(ax, ('fit seconds (single thread)', 'pickled model MB', 'peak RSS MB (worker)')):
        a.set(title=t, xlabel='K')
        a.legend()
    save(fig, 'fig8_compute_vs_K.png')

    # fig9 BIC rank vs AUROC (descriptive)
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for i, g in enumerate((1, 2, 3)):
        b = bic[bic.group == g].set_index('K')
        a = u[u.group == g].groupby('K').auroc.median()
        ax[i].scatter(b.bic, a.reindex(b.index), c=b.index, cmap='viridis', s=14)
        ax[i].set(title=f'G{g}: median AUROC vs BIC (colour = K)', xlabel='BIC', ylabel='median AUROC')
    save(fig, 'fig9_bic_vs_auroc.png')
    print('figures written', sorted(p.name for p in FIG.glob('*.png')))


if __name__ == '__main__':
    main()
