"""Phase 2A figures → doc/figures/smd_phase2a/.

Usage::  python -m tests.smd.phase2a.plots_phase2a
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402

from tests.smd.paths import REPO_ROOT                     # noqa: E402
from tests.smd.phase2a import blocks as bk                # noqa: E402
from tests.smd.phase2a.evaluate_phase2a import load_cond  # noqa: E402
from tests.smd.smd_datasets import label_events, load_labels, machine_ids  # noqa: E402

OUT = REPO_ROOT / 'results' / 'smd_phase2a'
FIG = REPO_ROOT / 'doc' / 'figures' / 'smd_phase2a'
FIG.mkdir(parents=True, exist_ok=True)
S = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
COND_C = {'A0': '#666666', 'A1': S[0], 'A2': S[1]}
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.grid': True,
                     'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.spines.top': False,
                     'axes.spines.right': False, 'legend.frameon': False,
                     'savefig.dpi': 160, 'lines.linewidth': 2})


def short(m):
    return m.replace('machine-', '')


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f'{name}.png')
    plt.close(fig)


def md():
    return pd.read_csv(OUT / 'machine_metrics.csv')


def fig1(d):
    b = d[(d.channel == 'B_unknown') & d.condition.isin(['A0', 'A1', 'A2'])]
    w = b.pivot(index='machine', columns='condition', values='state2_rate_eval_normal') * 100
    grp = b.drop_duplicates('machine').set_index('machine').group
    w = w.loc[w.A0.sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(13, 4))
    x = np.arange(len(w))
    for i, m in enumerate(w.index):
        ax.plot([i, i], [max(w.loc[m].min(), 0.01), max(w.loc[m].max(), 0.01)],
                color=GRID, lw=3, zorder=1)
    for c, dx in (('A0', -0.18), ('A1', 0), ('A2', 0.18)):
        ax.scatter(x + dx, np.maximum(w[c], 0.01), s=26, color=COND_C[c], label=c,
                   edgecolor='white', linewidth=0.5, zorder=3)
    ax.set_yscale('log')
    ax.axhline(0.5, color=INK2, ls=':', lw=1)
    ax.axhline(5, color=INK2, ls='--', lw=1)
    ax.text(len(w) - 0.5, 5.5, 'flooded ≥5%', ha='right', color=INK2, fontsize=7)
    ax.text(len(w) - 0.5, 0.55, 'design 0.5%', ha='right', color=INK2, fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([short(m) + ('*' if grp[m] == 'flooded' else '') for m in w.index],
                       rotation=60)
    ax.set_ylabel('State-2 rate on eval-normal frames (%)')
    ax.set_title('Fig 1 — Unknown FAR per machine: A0 train-only vs A1 full-period vs A2 size-matched '
                 '(* = Phase 1 flooded; sorted by A0)', color=INK)
    ax.legend(ncol=3, loc='upper right')
    save(fig, 'fig1_unknown_far_A0_A1_A2')


def fig2(d):
    panels = [('A_binary', 'auroc', 'AUROC channel A'), ('B_unknown', 'auroc', 'AUROC channel B'),
              ('A_binary', 'auprc', 'AUPRC channel A'), ('B_unknown', 'auprc', 'AUPRC channel B'),
              ('C_state_nonzero', 'f1', 'raw F1 channel C'), ('C_state_nonzero', 'mcc', 'MCC channel C')]
    fig, axes = plt.subplots(1, 6, figsize=(15, 3.4))
    for ax, (ch, k, t) in zip(axes, panels):
        s = d[(d.channel == ch) & d.condition.isin(['A0', 'A1', 'A2'])]
        w = s.pivot(index='machine', columns='condition', values=k)
        for m in w.index:
            ax.plot([0, 1, 2], w.loc[m, ['A0', 'A1', 'A2']], color=S[0], alpha=0.25, lw=1)
        ax.plot([0, 1, 2], w[['A0', 'A1', 'A2']].median(), color=INK, lw=2.5, marker='o')
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(['A0', 'A1', 'A2'])
        ax.set_title(t, color=INK)
    fig.suptitle('Fig 2 — paired per-machine comparison (thin = machine, bold = median)',
                 color=INK, fontsize=9)
    save(fig, 'fig2_paired_auroc_auprc_f1')


def fig3(d):
    pc = pd.read_csv(OUT / 'phase1_phase2a_comparison.csv')
    cols = [('state2_rate_eval_normal|B_unknown', 'Δ State-2 eval-normal rate'),
            ('auroc|A_binary', 'Δ AUROC A'), ('auroc|B_unknown', 'Δ AUROC B'),
            ('events_detected|C_state_nonzero', 'Δ events detected (C)')]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
    rng = np.random.default_rng(0)
    for ax, (c, t) in zip(axes, cols):
        for j, (cond, g) in enumerate([(cn, g) for cn in ('A1', 'A2') for g in ('flooded', 'non_flooded')]):
            v = pc[pc.group == g][f'{c}|d_{cond}'].dropna().values
            ax.scatter(j + rng.uniform(-0.12, 0.12, len(v)), v, s=14,
                       color=COND_C[cond], alpha=1.0 if g == 'flooded' else 0.55,
                       edgecolor='white', linewidth=0.5)
            ax.plot([j - 0.25, j + 0.25], [np.median(v)] * 2, color=INK, lw=2)
        ax.axhline(0, color=INK2, lw=1)
        ax.set_xticks(range(4))
        ax.set_xticklabels(['A1\nflooded', 'A1\nnon-fl.', 'A2\nflooded', 'A2\nnon-fl.'])
        ax.set_title(t, color=INK)
    fig.suptitle('Fig 3 — change vs A0 by Phase 1 group (19 flooded / 9 non-flooded; bar = median)',
                 color=INK, fontsize=9)
    save(fig, 'fig3_flooded_vs_nonflooded')


def fig4():
    lad = pd.read_csv(OUT / 'coverage_ladder.csv')
    order = ['L10', 'L25', 'L50', 'L75', 'A1']
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    specs = [('state2_rate_eval_normal|B_unknown', 'State-2 rate eval-normal', True),
             ('auroc|B_unknown', 'AUROC B (margin)', False),
             ('event_detection_rate|C_state_nonzero', 'event detection C', False)]
    for ax, (k, t, logy) in zip(axes, specs):
        for g, col in (('flooded', S[1]), ('non_flooded', S[0])):
            sub = lad[(lad.group == g) & lad.condition.isin(order)]
            for m, s in sub.groupby('machine'):
                s = s.set_index('condition').reindex(order).dropna(subset=['pool_fraction'])
                ax.plot(s.pool_fraction, s[k], color=col, alpha=0.18, lw=1)
            med = sub.groupby('condition')[[k, 'pool_fraction']].median().reindex(order).dropna()
            ax.plot(med.pool_fraction, med[k], color=col, lw=2.5, marker='o',
                    label=f'{g} median (n={sub.machine.nunique()})')
            a0 = lad[(lad.group == g) & (lad.condition == 'A0')]
            a2 = lad[(lad.group == g) & (lad.condition == 'A2')]
            ax.scatter([a0.pool_fraction.median()], [a0[k].median()], marker='s', s=40,
                       color=col, edgecolor=INK, zorder=5)
            ax.scatter([a2.pool_fraction.median()], [a2[k].median()], marker='D', s=40,
                       color=col, edgecolor=INK, zorder=5)
        if logy:
            ax.set_yscale('log')
        ax.set_xlabel('reference size / full pool (square = A0 train-only, diamond = A2)')
        ax.set_title(t, color=INK)
    axes[0].legend(fontsize=7)
    fig.suptitle('Fig 4 — normal-reference coverage ladder (L10…L75, L100 = A1)', color=INK, fontsize=9)
    save(fig, 'fig4_coverage_curve')


def fig5(d):
    c = d[(d.channel == 'C_state_nonzero') & d.condition.isin(['A0', 'A1', 'A2'])]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for cond in ('A0', 'A1', 'A2'):
        s = c[c.condition == cond]
        ax.scatter(np.maximum(s.fa_per_10k_normal, 1), s.event_detection_rate, s=22,
                   color=COND_C[cond], label=cond, edgecolor='white', linewidth=0.5)
    ax.set_xscale('log')
    ax.set_xlabel('FA per 10k eval-normal frames (channel C, log)')
    ax.set_ylabel('event detection rate (channel C)')
    ax.set_title('Fig 5 — FAR vs event detection, per machine', color=INK)
    ax.legend()
    save(fig, 'fig5_far_vs_detection')


def fig6():
    m = 'machine-3-4'
    y = load_labels(m)
    sp = bk.machine_split(machine_ids().index(m), m)
    fig, axes = plt.subplots(3, 1, figsize=(12, 6), sharex=True,
                             gridspec_kw=dict(height_ratios=[2, 2, 0.6]))
    t = np.arange(len(y))
    for ax, cond in zip(axes[:2], ('A0', 'A1')):
        p, js = load_cond(m, cond)
        mg = p['test_severity_margin']
        for s, e in label_events(y):
            ax.axvspan(s, e, color='#ec4647', alpha=0.2, lw=0)
        ax.plot(t, np.sign(mg) * np.log10(1 + np.abs(mg)), color=COND_C[cond], lw=0.6)
        ax.axhline(0, color=INK2, ls='--', lw=1)
        ax.set_ylabel(f'{cond} margin\nsign·log10(1+|m|)')
        st2 = float(p['test_unknown_mask'][bk.eval_mask(sp) & (y == 0)].mean())
        ax.set_title(f'{m} — {cond}: State-2 rate on eval-normal {100 * st2:.1f}%', color=INK,
                     fontsize=9)
    r = sp['role']
    for k, col in (('test_ref', S[0]), ('eval_normal', S[2]), ('guard', '#bdbdbd'),
                   ('anomaly', '#ec4647')):
        for s, e in bk.runs(r == k):
            axes[2].axvspan(s, e, color=col, lw=0)
        axes[2].plot([], [], color=col, lw=6, label=k)
    axes[2].set_yticks([])
    axes[2].legend(ncol=4, fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.6))
    axes[2].set_xlabel('test frame')
    fig.suptitle('Fig 6 — machine-3-4 before/after the first incident (red = label events)',
                 color=INK, fontsize=9)
    save(fig, 'fig6_machine_3_4_timeseries')


def fig7():
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    f = lambda v: np.sign(v) * np.log10(1 + np.abs(v))
    splits = bk.all_splits()
    for ax, cond in zip(axes, ('A0', 'A1', 'A2')):
        nrm, an = [], []
        for m in machine_ids():
            p, _ = load_cond(m, cond)
            y = load_labels(m)
            en = bk.eval_mask(splits[m]) & (y == 0)
            nrm.append(np.median(f(p['test_severity_margin'][en])))
            an.append(np.median(f(p['test_severity_margin'][y == 1])))
        for i in range(len(nrm)):
            ax.plot([0, 1], [nrm[i], an[i]], color=COND_C[cond], alpha=0.35, lw=1)
        ax.scatter(np.zeros(len(nrm)), nrm, s=14, color=COND_C[cond])
        ax.scatter(np.ones(len(an)), an, s=14, color=COND_C[cond])
        ax.axhline(0, color=INK2, ls='--', lw=1)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['eval-normal', 'anomaly'])
        ax.set_title(f'{cond}: per-machine median margin', color=INK)
    axes[0].set_ylabel('sign·log10(1+|margin|)')
    fig.suptitle('Fig 7 — severity margin, normal vs anomaly (line = machine)', color=INK, fontsize=9)
    save(fig, 'fig7_margin_distributions')


def fig8():
    ab = pd.read_csv(OUT / 'anomaly_absorption_audit.csv')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    f = lambda v: np.sign(v) * np.log10(1 + np.abs(v))
    for ax, cond in zip(axes, ('A1', 'A2')):
        lost = ab[f'{cond}_C_state_nonzero_newly_undetected'].astype(bool)
        ax.scatter(f(ab.A0_margin_median[~lost]), f(ab[f'{cond}_margin_median'][~lost]),
                   s=10, color=COND_C[cond], alpha=0.5, label='detected status kept/gained')
        ax.scatter(f(ab.A0_margin_median[lost]), f(ab[f'{cond}_margin_median'][lost]),
                   s=40, color='#ec4647', edgecolor=INK, label=f'newly undetected (n={int(lost.sum())})')
        lim = [-1.5, 6]
        ax.plot(lim, lim, color=INK2, lw=1, ls=':')
        ax.axhline(0, color=INK2, lw=1, ls='--')
        ax.axvline(0, color=INK2, lw=1, ls='--')
        ax.set_xlabel('A0 in-event median margin (signed log)')
        ax.set_ylabel(f'{cond} in-event median margin (signed log)')
        ax.set_title(f'Fig 8 — absorption audit, {cond} vs A0 (327 events)', color=INK)
        ax.legend(fontsize=7)
    save(fig, 'fig8_lost_detections')


def fig9():
    pr = pd.read_csv(OUT / 'computational_profile.csv')
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 3.6))
    for cond, col in (('A0', COND_C['A0']), ('A1', S[0]), ('A2', S[1]),
                      ('L10', S[2]), ('L25', S[3]), ('L50', S[4]), ('L75', S[6])):
        s = pr[pr.condition == cond]
        if s.empty:
            continue
        a.scatter(s.n_ref_frames, s.fit_s / 60, s=16, color=col, label=cond, edgecolor='white')
        b.scatter(s.n_ref_frames, s.peak_rss_mb, s=16, color=col, edgecolor='white')
    a.set_xlabel('reference frames')
    a.set_ylabel('fit wall minutes (1 BLAS thread)')
    a.legend(ncol=2, fontsize=7)
    b.set_xlabel('reference frames')
    b.set_ylabel('peak RSS (MB)')
    a.set_title('Fig 9a — fit time vs reference size', color=INK)
    b.set_title('Fig 9b — peak memory vs reference size', color=INK)
    save(fig, 'fig9_compute_cost')


def main():
    d = md()
    fig1(d)
    fig2(d)
    fig3(d)
    if (OUT / 'coverage_ladder.csv').exists():
        fig4()
    fig5(d)
    fig6()
    fig7()
    fig8()
    if (OUT / 'computational_profile.csv').exists():
        fig9()
    print('figures ->', FIG)


if __name__ == '__main__':
    main()
