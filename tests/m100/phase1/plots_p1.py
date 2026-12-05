"""M100 Phase 1 figures -> doc/figures/m100_phase1/.

Usage::  python -m tests.m100.phase1.plots_p1
"""

from __future__ import annotations

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt            # noqa: E402
import numpy as np                         # noqa: E402
import pandas as pd                        # noqa: E402

from tests.m100.phase1 import data_p1 as dp   # noqa: E402

FIG = dp.FIG
RES = dp.RES


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=120)
    plt.close(fig)
    print(name, flush=True)


def _csv(name, **kw):
    p = RES / name
    return pd.read_csv(p, **kw) if p.exists() else None


def fig1_split():
    s = _csv('split_manifest.csv')
    if s is None:
        return
    piv = s.pivot_table(index='node', columns='period', values='normal_candidate', fill_value=0)
    piv = piv[[c for c in ('ref', 'guard', 'cal', 'eval') if c in piv]]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    piv.plot(kind='bar', stacked=True, ax=ax, color=['#4daf4a', '#bbbbbb', '#377eb8', '#e41a1c'])
    ax.set(ylabel='normal-candidate frames', title='Phase 1 split: normal-candidate frames per node '
           f'(boundaries {dp.B_CAL.date()} / {dp.B_EVAL.date()}, 7-day guards)')
    save(fig, 'fig1_split_normal_candidates.png')


def fig2_calibration():
    c = _csv('node_calibration_parameters.csv')
    if c is None:
        return
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    for i, (col, t) in enumerate([('median', 'per-node median (level)'),
                                  ('scale', 'per-node robust scale = max(IQR, resolution)')]):
        piv = c.pivot_table(index='feature', columns='node', values=col)
        piv = piv.loc[[f for f in dp.FEATS if f in piv.index]]
        rel = piv.div(piv.median(axis=1).replace(0, np.nan), axis=0)
        im = ax[i].imshow(rel.values, aspect='auto', cmap='RdBu_r', vmin=0.5, vmax=1.5)
        ax[i].set_yticks(range(len(rel)), rel.index, fontsize=7)
        ax[i].set_xticks(range(rel.shape[1]), rel.columns, fontsize=7)
        ax[i].set_title(t + ' / feature median over nodes')
        plt.colorbar(im, ax=ax[i])
    save(fig, 'fig2_calibration_parameters.png')


def fig3_relations():
    r = _csv('relational_model_parameters.csv')
    if r is None:
        return
    rels = sorted(r.relation.unique())
    fig, ax = plt.subplots(1, len(rels), figsize=(4.2 * len(rels), 4))
    for a, rel in zip(np.atleast_1d(ax), rels):
        g = r[r.relation == rel]
        bc = [c for c in g.columns if c.startswith('beta_node_')]
        for c in bc:
            sh = 'beta_shared_' + c[len('beta_node_'):]
            a.scatter(g.node, g[c], label=c[len('beta_node_'):], s=18)
            if sh in g:
                a.axhline(g[sh].iloc[0], ls='--', lw=1, color='k')
        a.set(title=f'{rel}: per-node vs shared slope', xlabel='node', ylabel='slope')
        a.legend(fontsize=7)
    save(fig, 'fig3_relational_slopes.png')


def fig4_residual_quality():
    r = _csv('relational_model_parameters.csv')
    if r is None:
        return
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for rel, g in r.groupby('relation'):
        ax[0].scatter(g.node, g.within_r2_node if 'within_r2_node' in g else g.within_r2_pooled,
                      label=rel, s=18)
        ax[1].scatter(g.node, g.resid_iqr_node, label=rel, s=18)
    ax[0].set(xlabel='node', ylabel='within-node R² of the shared fit', title='relational fit quality')
    ax[1].set(xlabel='node', ylabel='residual IQR (physical units)', title='residual spread')
    ax[0].legend(fontsize=7)
    save(fig, 'fig4_relational_residual_quality.png')


def fig5_gmm_summary():
    s = _csv('gmm_diagnostics_summary.csv')
    if s is None:
        return
    s['run'] = s.condition + '/' + s.budget
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    ax[0].bar(s.run, s.unknown_eval_T1_pooled, label='pooled')
    ax[0].plot(s.run, s.unknown_eval_T1_worst, 'r^', label='worst node')
    ax[0].axhline(0.05, ls='--', color='k', lw=1, label='tolerated 5%')
    ax[0].set(ylabel='unknown rate on evaluation normal candidates (T1)', yscale='log')
    ax[1].bar(s.run, s.nmi.fillna(0))
    ax[1].set(ylabel='NMI(regime, node id)')
    ax[2].bar(s.run, s.cal_gap_mean)
    ax[2].set(ylabel='mean calibration gap (cal − reference log-likelihood)')
    for a in ax:
        a.tick_params(axis='x', rotation=70, labelsize=7)
    ax[0].legend(fontsize=7)
    save(fig, 'fig5_gmm_diagnostics.png')


def fig6_regime_node():
    c = _csv('regime_node_composition.csv')
    if c is None:
        return
    runs = c[['condition', 'budget']].drop_duplicates().values.tolist()
    runs = [r for r in runs if r[1] == 'compact' or r[0] == 'M1-I'][:5]
    fig, ax = plt.subplots(1, len(runs), figsize=(3.6 * len(runs), 4))
    for a, (cond, bud) in zip(np.atleast_1d(ax), runs):
        g = c[(c.condition == cond) & (c.budget == bud)]
        cols = [x for x in g.columns if x not in ('condition', 'budget', 'regime')]
        A = g.set_index('regime')[cols].values.astype(float)
        A = A / A.sum(axis=0, keepdims=True)
        im = a.imshow(A, aspect='auto', cmap='viridis')
        a.set(title=f'{cond}/{bud}', xlabel='node', ylabel='regime')
        a.set_xticks(range(len(cols)), cols, fontsize=6, rotation=90)
        plt.colorbar(im, ax=a)
    save(fig, 'fig6_regime_node_composition.png')


def fig7_node_unknown():
    p = _csv('node_metrics.csv')
    if p is None:
        return
    piv = p.pivot_table(index='node', columns=p.condition + '/' + p.budget, values='unknown_rate_T1')
    fig, ax = plt.subplots(figsize=(12, 4.5))
    piv.plot(kind='bar', ax=ax)
    ax.axhline(0.05, ls='--', color='k', lw=1)
    ax.set(ylabel='unknown rate (T1), normal candidates', yscale='log',
           title='Per-node false-unknown rate by condition (dashed: tolerated 5 %)')
    ax.legend(fontsize=7, ncol=3)
    save(fig, 'fig7_node_unknown_rate.png')


def fig8_ladder():
    l = _csv('calibration_ladder.csv')
    if l is None:
        return
    order = ['zero_shot', '24h', '72h', '7d', '30d']
    fig, ax = plt.subplots(figsize=(9, 4.5))
    keys = ['condition', 'variant'] if 'variant' in l.columns else ['condition']
    for key, g in l.groupby(keys):
        g = g.drop_duplicates('budget').set_index('budget')
        g = g.reindex([o for o in order if o in g.index])
        lab = '/'.join(np.atleast_1d(key).astype(str))
        ax.plot(g.index, g.unknown_T1_mean, 'o-', label=f'{lab} mean')
        ax.plot(g.index, g.unknown_T1_worst, '^--', lw=.8, label=f'{lab} worst')
    ax.axhline(0.05, ls='--', color='k', lw=1)
    ax.set(ylabel='held-out-node unknown rate (T1)', yscale='log',
           title='M2 leave-one-node-out calibration ladder')
    ax.legend(fontsize=7)
    save(fig, 'fig8_calibration_ladder.png')


def fig9_subsystem_depth():
    s = _csv('subsystem_deviation_scores.csv')
    if s is None:
        return
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    g = s.groupby('subsystem')
    ax[0].bar(g.size().index, g.size().values)
    ax[0].set(ylabel='episodes (evaluation period)', title='subsystem deviation episodes')
    for sub, gg in s.groupby('subsystem'):
        ax[1].scatter(gg.persistence_h, gg.depth_max, s=10, label=sub)
    ax[1].set(xlabel='persistence (h)', ylabel='max standardised deviation', xscale='log', yscale='log',
              title='depth vs persistence')
    ax[1].legend(fontsize=6)
    for a in (ax[0],):
        a.tick_params(axis='x', rotation=70, labelsize=7)
    save(fig, 'fig9_subsystem_episodes.png')


def fig10_onset_order():
    o = _csv('event_onset_order.csv')
    if o is None:
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    subs = sorted(o.subsystem.unique())
    for i, sub in enumerate(subs):
        g = o[o.subsystem == sub]
        ax.scatter(g.minutes_after_first / 60, [i] * len(g), s=22, alpha=.7)
    ax.set_yticks(range(len(subs)), subs, fontsize=8)
    ax.set(xlabel='hours after the node\'s first subsystem onset', xscale='symlog',
           title='Onset order across subsystems (precedence is not causation)')
    save(fig, 'fig10_onset_order.png')


def fig11_recovery():
    r = _csv('structural_recovery.csv')
    if r is None:
        return
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for sub, g in r.groupby('subsystem'):
        ax.scatter(g.recovery_h, g.depth_max, s=14, label=sub)
    ax.set(xlabel='recovery time after episode end (h)', ylabel='max depth', xscale='log', yscale='log',
           title='Structural recovery')
    ax.legend(fontsize=6)
    save(fig, 'fig11_structural_recovery.png')


def fig12_node7():
    f = _csv('node7_cooling_case.csv')
    if f is None:
        return
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    g = f[f.node == 7].sort_values('fan')
    ax[0].bar(g.fan, g.low_rpm_windows)
    ax[0].set(ylabel='windows with fan min < 100 RPM (excluding all-fan power-off)',
              title='node 7: per-fan low-RPM occupancy')
    ax[0].tick_params(axis='x', rotation=60, labelsize=7)
    tot = f.groupby('node').low_rpm_windows.sum()
    ax[1].bar(tot.index.astype(str), tot.values)
    ax[1].set(xlabel='node', ylabel='low-RPM windows (all fans summed)',
              title='node 7 against the rest of rack 0')
    save(fig, 'fig12_node7_cooling.png')


def fig13_label_disagreement():
    d = _csv('operational_label_disagreement.csv')
    if d is None:
        return
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    for i, col in enumerate(('shared_unknown_rate', 'individual_unknown_rate')):
        piv = d.pivot_table(index='node', columns='state', values=col)
        piv.plot(kind='bar', ax=ax[i])
        ax[i].set(ylabel=col, title=col.replace('_', ' '))
        ax[i].legend(fontsize=6)
    save(fig, 'fig13_label_vs_physical.png')


def fig14_cost():
    c = _csv('computational_profile.csv')
    if c is None:
        return
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    g = c.groupby('condition')[['fit_seconds', 'inference_seconds']].sum()
    g.plot(kind='bar', stacked=True, ax=ax[0])
    ax[0].set(ylabel='seconds', title='compute cost per condition')
    if 'model_bytes' in c:
        c.groupby('condition').model_bytes.max().plot(kind='bar', ax=ax[1])
        ax[1].set(ylabel='model size (bytes)', title='model and calibration-record size')
    save(fig, 'fig14_computational_cost.png')


def main():
    for f in (fig1_split, fig2_calibration, fig3_relations, fig4_residual_quality, fig5_gmm_summary,
              fig6_regime_node, fig7_node_unknown, fig8_ladder, fig9_subsystem_depth,
              fig10_onset_order, fig11_recovery, fig12_node7, fig13_label_disagreement, fig14_cost):
        try:
            f()
        except Exception as e:                       # keep partial figure sets
            print(f'{f.__name__} FAILED: {type(e).__name__}: {e}', flush=True)


if __name__ == '__main__':
    main()
