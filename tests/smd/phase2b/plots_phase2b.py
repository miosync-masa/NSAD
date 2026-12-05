"""Phase 2B figures → doc/figures/smd_phase2b/ (B1 panels drawn when present).

Usage::  python -m tests.smd.phase2b.plots_phase2b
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
from tests.smd.phase2b import groups as gr                # noqa: E402
from tests.smd.phase2b.evaluate_phase2b import load       # noqa: E402
from tests.smd.smd_datasets import label_events, load_labels, machine_ids  # noqa: E402

OUT = REPO_ROOT / 'results' / 'smd_phase2b'
FIG = REPO_ROOT / 'doc' / 'figures' / 'smd_phase2b'
FIG.mkdir(parents=True, exist_ok=True)
S = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
CC = {'A1': S[0], 'A2': S[1], 'B1': S[6], 'B2': S[2]}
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


MD = pd.read_csv(OUT / 'machine_metrics.csv')
CONDS = [c for c in ('A1', 'A2', 'B1', 'B2') if c in set(MD.condition)]
BS = [c for c in ('B1', 'B2') if c in CONDS]


def fig1():
    cs = pd.read_csv(OUT / 'computational_summary.csv').set_index('condition')
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    cc = [c for c in CONDS if c in cs.index]
    col = [CC[c] for c in cc]
    axes[0].bar(cc, cs.loc[cc, 'n_models'], color=col)
    axes[0].set_title('trained models', fontsize=9)
    for i, c in enumerate(cc):
        axes[0].text(i, cs.loc[c, 'n_models'], int(cs.loc[c, 'n_models']), ha='center', va='bottom')
    axes[1].bar(cc, cs.loc[cc, 'total_ref_frames'] / 1e3, color=col)
    axes[1].set_title('total reference frames (k)', fontsize=9)
    axes[2].bar(cc, cs.loc[cc, 'total_model_mb_deployed'], color=col, label='deployed once')
    if 'total_model_mb_if_replicated' in cs:
        rep = cs.loc[cc, 'total_model_mb_if_replicated']
        axes[2].scatter(cc, rep, color=INK, marker='_', s=300, label='replicated per machine')
    axes[2].set_title('total serialized model size (MB)', fontsize=9)
    axes[2].legend(fontsize=7)
    fig.suptitle('Fig 1 — 28 individual models (A1, A2) vs 3 group-shared models (B1, B2)',
                 color=INK, fontsize=9)
    save(fig, 'fig1_individual_vs_shared')


def fig2():
    st = MD[MD.channel == 'B_unknown'].pivot(index='machine', columns='condition',
                                              values='state2_rate_eval_normal')
    ms = machine_ids()
    fig, ax = plt.subplots(figsize=(13, 3.8))
    x = np.arange(len(ms))
    off = dict(zip(CONDS, np.linspace(-0.27, 0.27, len(CONDS))))
    for c in CONDS:
        ax.scatter(x + off[c], 100 * st.loc[ms, c].clip(lower=1e-4), s=16, color=CC[c], label=c)
    ax.set_yscale('log')
    ax.axhline(5, color=INK2, ls='--', lw=1)
    ax.axhline(0.5, color=INK2, ls=':', lw=1)
    for b in (7.5, 16.5):
        ax.axvline(b, color=INK2, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([short(m) for m in ms], rotation=60)
    ax.set_ylabel('State-2 rate on eval-normal (%)')
    ax.legend(ncol=4)
    ax.set_title('Fig 2 — unknown FAR per machine (dashed 5% = flooded, dotted 0.5% = design); '
                 'groups G1 | G2 | G3', color=INK, fontsize=9)
    save(fig, 'fig2_unknown_far_per_machine')


def fig3():
    p = pd.read_csv(OUT / 'paired_comparison.csv')
    items = [('auroc', 'A_binary'), ('auroc', 'B_unknown'), ('auprc', 'B_unknown'),
             ('f1', 'A_binary'), ('f1', 'B_unknown'), ('f1', 'C_state_nonzero'),
             ('state2_rate_eval_normal', 'B_unknown')]
    pairs = [(c, 'A1') for c in BS] + ([('B2', 'B1')] if 'B1' in BS else [])
    fig, ax = plt.subplots(figsize=(9, 4.2))
    y0 = np.arange(len(items))
    for j, (c, b) in enumerate(pairs):
        for i, (mt, ch) in enumerate(items):
            q = p[(p.condition == c) & (p.control == b) & (p.metric == mt) & (p.channel == ch) & (p.group == 'all')]
            if q.empty:
                continue
            q = q.iloc[0]
            yy = i + (j - (len(pairs) - 1) / 2) * 0.22
            ax.errorbar(q.delta_median, yy, xerr=[[q.delta_median - q.ci_lo], [q.ci_hi - q.delta_median]],
                        fmt='o', color=CC[c] if b == 'A1' else S[3], ms=4,
                        label=f'{c} − {b}' if i == 0 else None)
    ax.axvline(0, color=INK2, lw=1)
    ax.axvline(-0.02, color=INK2, ls=':', lw=1)
    ax.set_yticks(y0)
    ax.set_yticklabels([f'{m} {c.split("_")[0]}' for m, c in items])
    ax.set_xlabel('paired median Δ (95% bootstrap CI over 28 machines)')
    ax.legend(fontsize=7)
    ax.set_title('Fig 3 — paired comparison, shared vs individual (dotted = −0.02 margin)',
                 color=INK, fontsize=9)
    save(fig, 'fig3_paired_comparison')


def fig4():
    g = pd.read_csv(OUT / 'group_metrics.csv')
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, (col, ch, lab) in zip(axes, [('median_state2_rate_eval_normal', 'B_unknown', 'median State-2 eval-normal'),
                                         ('median_auroc', 'B_unknown', 'median AUROC B'),
                                         ('median_f1', 'C_state_nonzero', 'median F1 C')]):
        w = 0.8 / len(CONDS)
        for j, c in enumerate(CONDS):
            v = [g[(g.group == k) & (g.condition == c) & (g.channel == ch)][col].iloc[0] for k in gr.GROUPS]
            ax.bar(np.arange(3) + (j - (len(CONDS) - 1) / 2) * w, v, w, color=CC[c], label=c)
        ax.set_xticks(range(3))
        ax.set_xticklabels(['G1 (8)', 'G2 (9)', 'G3 (11)'])
        ax.set_title(lab, fontsize=9)
    axes[0].legend(fontsize=7)
    fig.suptitle('Fig 4 — sharing by group', color=INK, fontsize=9)
    save(fig, 'fig4_group_sharing')


def fig5():
    c = pd.read_csv(OUT / 'regime_machine_composition.csv')
    conds = [x for x in ('B1', 'B2') if x in set(c.condition)]
    fig, axes = plt.subplots(len(conds), 3, figsize=(13, 2.6 * len(conds)), squeeze=False)
    for i, cond in enumerate(conds):
        for j, g in enumerate(gr.GROUPS):
            ax = axes[i, j]
            s = c[(c.condition == cond) & (c.group == g)]
            ms = gr.group_machines(g)
            M = s[[f'ref|{m}' for m in ms]].to_numpy(float)
            M = M / M.sum(axis=1, keepdims=True)
            ax.imshow(M, aspect='auto', cmap='Blues', vmin=0, vmax=1)
            ax.set_xticks(range(len(ms)))
            ax.set_xticklabels([short(m) for m in ms], rotation=60, fontsize=7)
            ax.set_yticks(range(len(s)))
            ax.set_yticklabels([f'r{int(r)} {k[:5]}' for r, k in zip(s.regime, s.regime_class)], fontsize=7)
            ax.grid(False)
            ax.set_title(f'{cond} G{g}: machine share per regime', fontsize=8)
    fig.suptitle('Fig 5 — regime × machine composition of the shared reference (row-normalized)',
                 color=INK, fontsize=9)
    save(fig, 'fig5_regime_machine_heatmap')


def fig6():
    ev = pd.read_csv(OUT / 'event_table.csv')
    fig, axes = plt.subplots(1, len(BS), figsize=(5.5 * len(BS), 4.2), squeeze=False)
    f = lambda v: np.sign(v) * np.log10(1 + np.abs(v))
    try:
        aud = pd.read_csv(OUT / 'cross_machine_absorption_audit.csv')
    except Exception:
        aud = pd.DataFrame()
    for ax, c in zip(axes[0], BS):
        ax.scatter(f(ev.A1_margin_median), f(ev[f'{c}_margin_median']), s=8, color='#bdbdbd', label='event')
        fl = ev[ev[f'{c}_vs_A1_absorption_flag'].astype(bool)]
        ax.scatter(f(fl.A1_margin_median), f(fl[f'{c}_margin_median']), s=14, color=S[1], label='absorption flag')
        lost = ev[ev[f'{c}_vs_A1_C_state_nonzero_newly_undetected'].astype(bool)]
        ax.scatter(f(lost.A1_margin_median), f(lost[f'{c}_margin_median']), s=40, facecolor='none',
                   edgecolor=S[7], lw=1.5, label='C newly undetected')
        if len(aud):
            a = aud[(aud.condition == c) & aud.cross_machine_candidate]
            k = ev.set_index(['machine', 'event_index']).loc[list(zip(a.machine, a.event_index))]
            ax.scatter(f(k.A1_margin_median), f(k[f'{c}_margin_median']), marker='x', s=30, color=S[6],
                       label='cross-machine candidate')
        lim = [-1.5, 6]
        ax.plot(lim, lim, color=INK2, lw=1, ls='--')
        ax.axhline(0, color=INK2, lw=0.8)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_xlabel('A1 in-event median margin (signed log10)')
        ax.set_ylabel(f'{c} in-event median margin')
        ax.legend(fontsize=7)
    fig.suptitle('Fig 6 — newly undetected events and absorption (327 events)', color=INK, fontsize=9)
    save(fig, 'fig6_absorption')


def fig7():
    fig, ax = plt.subplots(figsize=(7, 4.5))
    c = MD[MD.channel == 'C_state_nonzero']
    for cond in CONDS:
        s = c[c.condition == cond]
        ax.scatter(s.fa_per_10k_normal, s.event_detection_rate, s=12, color=CC[cond], alpha=0.5)
        ax.scatter(s.fa_per_10k_normal.median(), s.event_detection_rate.median(), s=120, marker='*',
                   color=CC[cond], edgecolor=INK, label=f'{cond} median')
    b = pd.read_csv(OUT / 'baseline_comparison.csv')
    for cond, mk in (('A1', 'o'), ('B2', 's'), ('B1', 'D')):
        s = b[(b.method == 'gmm_likelihood_only') & (b.condition == cond)]
        if len(s):
            ax.scatter(s.fa_per_10k_normal.median(), s.event_detection_rate.median(), s=70, marker=mk,
                       color='none', edgecolor=INK, label=f'GMM-only {cond} median')
    ax.set_xscale('symlog', linthresh=10)
    ax.set_xlabel('FA per 10k eval-normal frames (C: State≠0)')
    ax.set_ylabel('event detection rate (C)')
    ax.legend(fontsize=7)
    ax.set_title('Fig 7 — FAR vs event detection per machine', color=INK, fontsize=9)
    save(fig, 'fig7_far_vs_detection')


def fig8():
    cs = pd.read_csv(OUT / 'computational_summary.csv').set_index('condition')
    cc = [c for c in CONDS if c in cs.index]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.2))
    for ax, (col, lab) in zip(axes, [('n_models', 'models'), ('total_fit_h', 'total fit wall (h)'),
                                     ('test_fps_median', 'inference frames/s (median)'),
                                     ('total_model_mb_deployed', 'deployed model size (MB)')]):
        ax.bar(cc, cs.loc[cc, col], color=[CC[c] for c in cc])
        ax.set_title(lab, fontsize=9)
    fig.suptitle('Fig 8 — cost (B1 uses the equivalent batched kernel / blockwise recon; '
                 'others the original path)', color=INK, fontsize=9)
    save(fig, 'fig8_cost')


def fig9():
    m = 'machine-3-4'
    y = load_labels(m)
    sp = bk.machine_split(machine_ids().index(m), m)
    en = bk.eval_mask(sp) & (y == 0)
    cs = ['A1'] + BS
    fig, axes = plt.subplots(len(cs), 1, figsize=(12, 2.2 * len(cs)), sharex=True)
    t = np.arange(len(y))
    for ax, c in zip(axes, cs):
        p, _ = load(m, c)
        mg = p['test_severity_margin']
        for s, e in label_events(y):
            ax.axvspan(s, e, color='#ec4647', alpha=0.2, lw=0)
        ax.plot(t, np.sign(mg) * np.log10(1 + np.abs(mg)), color=CC[c], lw=0.6)
        ax.axhline(0, color=INK2, ls='--', lw=1)
        ax.set_ylabel(f'{c}\nsign·log10(1+|m|)')
        ax.set_title(f'{m} — {c}: State-2 eval-normal {100 * p["test_unknown_mask"][en].mean():.1f}%',
                     fontsize=8, color=INK)
    axes[-1].set_xlabel('test frame')
    fig.suptitle('Fig 9 — machine-3-4: individual (A1) vs group-shared models (red = label events)',
                 color=INK, fontsize=9)
    save(fig, 'fig9_machine_3_4')


def main():
    for f in (fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9):
        try:
            f()
        except Exception as e:   # keep going; report
            print('figure failed:', f.__name__, type(e).__name__, e)
    print('figures ->', FIG)


if __name__ == '__main__':
    main()
