"""Phase 2B evaluation (plan §4–§5, §7). Same evaluation set and metric
functions as Phase 2A.

Usage::  python -m tests.smd.phase2b.evaluate_phase2b
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from lambda3_detector.regime.commissioning import commission_unit
from tests.smd.metrics import confusion, prf_mcc, ranking
from tests.smd.paths import REPO_ROOT
from tests.smd.phase2a import blocks as bk
from tests.smd.phase2a.evaluate_phase2a import (boot_median_ci, channel_arrays,
                                                load_cond, metrics_for)
from tests.smd.phase2b import groups as gr
from tests.smd.smd_datasets import label_events, load_labels, machine_ids

OUT = REPO_ROOT / 'results' / 'smd_phase2b'
PER, PERG = OUT / 'per_machine', OUT / 'per_group'
P1 = REPO_ROOT / 'results' / 'smd_phase1'
CHS = ('A_binary', 'B_unknown', 'C_state_nonzero', 'D_state1_exclusive')
CONDS = ('A0', 'A1', 'A2', 'B1', 'B2')
PAIRS = (('B1', 'A1'), ('B2', 'A1'), ('B2', 'A2'), ('B1', 'A2'), ('B2', 'B1'))
SEED, NB = 20261210, 2000
LOWER_BETTER = ('state2_rate_eval_normal', 'fa_per_10k_normal', 'fa_episodes_per_10k_eval_normal')


def load(m, cond):
    if cond in ('A0', 'A1', 'A2'):
        return load_cond(m, cond)
    f = PER / f'{m}_{cond}_nsad.npz'
    if not f.exists():
        return None, None
    g = gr.group_of(m)
    js = json.loads((PERG / f'g{g}_{cond}.json').read_text())
    js['machine_json'] = json.loads((PER / f'{m}_{cond}_nsad.json').read_text())
    return np.load(f), js


def main():
    rs1 = pd.read_csv(P1 / 'regime_statistics.csv').set_index('machine')
    splits = bk.all_splits()
    rows, evrows, b3 = [], [], []
    present = set()
    for m in machine_ids():
        sp = splits[m]
        y = load_labels(m).astype(int)
        em = bk.eval_mask(sp)
        en = em & (y == 0)
        events = label_events(y)
        flood = 'flooded' if rs1.loc[m, 'unknown_flooded'] else 'non_flooded'
        g = gr.group_of(m)
        cache = {}
        for cond in CONDS:
            p, js = load(m, cond)
            if p is None:
                continue
            present.add(cond)
            al, sc = channel_arrays(p)
            cache[cond] = (p, al)
            mg = p['test_severity_margin']
            for ch in CHS:
                r = dict(machine=m, group=g, flood_group=flood, condition=cond, channel=ch,
                         K=js['K_eff'], n_ref_frames=js.get('n_ref_frames', sp['n_train']),
                         state2_rate_eval_normal=float(p['test_unknown_mask'][en].mean()),
                         margin_median_eval_normal=float(np.median(mg[en])),
                         margin_median_anomaly=float(np.median(mg[y == 1])))
                r.update(metrics_for(al[ch], sc[ch], y, em, en, events))
                rows.append(r)
            # B3: commissioning on the machine's official train (shared models only)
            if cond in ('B1', 'B2'):
                ref = np.load(PERG / f'g{g}_{cond}_ref.npz')
                uc = commission_unit(ref['ref_log_likelihood'], p['train_log_likelihood'])
                cm = uc.alarm_margin(p['test_log_likelihood'], js['ll_floor'])
                adm = cm > 0
                rk = ranking(cm[em], y[em])
                b3.append(dict(machine=m, group=g, flood_group=flood, base_condition=cond,
                               commissioning_frames=len(p['train_log_likelihood']),
                               unit_loc=uc.loc, unit_iqr=uc.scale, ref_loc=uc.ref_loc,
                               ref_iqr=uc.ref_iqr,
                               not_admitted_rate_eval_normal=float(adm[en].mean()),
                               shared_state2_rate_eval_normal=float(p['test_unknown_mask'][en].mean()),
                               commissioned_margin_auroc_descriptive=rk.get('auroc', np.nan),
                               events_margin_positive_descriptive=int(sum(adm[s:e].any() for s, e in events)),
                               n_events=len(events)))
        for i, (s, e) in enumerate(events):
            row = dict(machine=m, group=g, flood_group=flood, event_index=i, start=s, end=e,
                       length=e - s)
            for cond, (p, al) in cache.items():
                st = p['test_state'][s:e]
                row[f'{cond}_margin_median'] = float(np.median(p['test_severity_margin'][s:e]))
                row[f'{cond}_ll_median'] = float(np.median(p['test_log_likelihood'][s:e]))
                row[f'{cond}_state2_frac'] = float((st == 2).mean())
                row[f'{cond}_state0_frac'] = float((st == 0).mean())
                row[f'{cond}_C_occupancy'] = float(al['C_state_nonzero'][s:e].mean())
                vals, cnt = np.unique(p['test_regimes'][s:e], return_counts=True)
                row[f'{cond}_majority_regime'] = int(vals[np.argmax(cnt)])
                for ch in CHS:
                    row[f'{cond}_{ch}_detected'] = bool(al[ch][s:e].any())
            for c, base in PAIRS:
                if c not in cache or base not in cache:
                    continue
                k = f'{c}_vs_{base}'
                for ch in CHS:
                    row[f'{k}_{ch}_newly_undetected'] = row[f'{base}_{ch}_detected'] and not row[f'{c}_{ch}_detected']
                    row[f'{k}_{ch}_newly_detected'] = row[f'{c}_{ch}_detected'] and not row[f'{base}_{ch}_detected']
                fa = row[f'{k}_C_state_nonzero_newly_undetected'] or row[f'{k}_B_unknown_newly_undetected']
                fb = row[f'{base}_margin_median'] > 0 and row[f'{c}_margin_median'] <= 0
                fc = row[f'{base}_state2_frac'] > 0.5 and row[f'{c}_state0_frac'] > 0.5
                fd = row[f'{base}_C_occupancy'] - row[f'{c}_C_occupancy'] >= 0.5
                row[f'{k}_flag_a_lost'], row[f'{k}_flag_b_margin'] = fa, fb
                row[f'{k}_flag_c_state2_to_0'], row[f'{k}_flag_d_occupancy'] = fc, fd
                row[f'{k}_absorption_flag'] = bool(fa or fb or fc or fd)
            evrows.append(row)
        print(m, 'evaluated', sorted(cache), flush=True)

    md = pd.DataFrame(rows)
    md.to_csv(OUT / 'machine_metrics.csv', index=False)
    ev = pd.DataFrame(evrows)
    ev.to_csv(OUT / 'event_table.csv', index=False)
    b3 = pd.DataFrame(b3)
    b3.to_csv(OUT / 'commissioning_b3.csv', index=False)

    # ---- group metrics ------------------------------------------------------
    gm = []
    for (g, cond, ch), s in md.groupby(['group', 'condition', 'channel']):
        gm.append(dict(group=g, condition=cond, channel=ch, n_machines=len(s),
                       **{f'median_{k}': float(s[k].median()) for k in
                          ('auroc', 'auprc', 'f1', 'mcc', 'precision', 'recall',
                           'fa_per_10k_normal', 'state2_rate_eval_normal',
                           'event_detection_rate', 'in_event_occupancy_mean', 'delay_median')},
                       mean_auroc=float(s.auroc.mean()), worst_auroc=float(s.auroc.min()),
                       worst_state2=float(s.state2_rate_eval_normal.max()),
                       worst_fa=float(s.fa_per_10k_normal.max()),
                       events_detected=int(s.events_detected.sum()), n_events=int(s.n_events.sum()),
                       **{f'micro_{k}': v for k, v in prf_mcc(dict(
                           tp=int(s.tp.sum()), fp=int(s.fp.sum()), fn=int(s.fn.sum()),
                           tn=int(s.tn.sum()))).items()}))
    pd.DataFrame(gm).to_csv(OUT / 'group_metrics.csv', index=False)

    # ---- paired comparisons ---------------------------------------------------
    keys = [('B_unknown', 'state2_rate_eval_normal'), ('A_binary', 'fa_per_10k_normal'),
            ('C_state_nonzero', 'fa_per_10k_normal'), ('A_binary', 'auroc'),
            ('B_unknown', 'auroc'), ('A_binary', 'auprc'), ('B_unknown', 'auprc'),
            ('A_binary', 'f1'), ('B_unknown', 'f1'), ('C_state_nonzero', 'f1'),
            ('A_binary', 'mcc'), ('B_unknown', 'mcc'), ('C_state_nonzero', 'mcc'),
            ('A_binary', 'precision'), ('A_binary', 'recall'),
            ('B_unknown', 'precision'), ('B_unknown', 'recall'),
            ('C_state_nonzero', 'event_detection_rate'), ('B_unknown', 'event_detection_rate'),
            ('A_binary', 'event_detection_rate'),
            ('C_state_nonzero', 'in_event_occupancy_mean'),
            ('C_state_nonzero', 'fa_episodes_per_10k_eval_normal'),
            ('B_unknown', 'eqfar1_event_detection_rate')]
    wide = md.pivot_table(index=['machine', 'group', 'flood_group'],
                          columns=['condition', 'channel'],
                          values=sorted({k for _, k in keys})).reset_index()
    rng = np.random.default_rng(SEED)
    paired = []
    for c, base in PAIRS:
        if c not in present or base not in present:
            continue
        for ch, k in keys:
            d = wide[(k, c, ch)] - wide[(k, base, ch)]
            for gname in ('all', 'G1', 'G2', 'G3', 'flooded', 'non_flooded'):
                if gname == 'all':
                    sel = np.ones(len(wide), bool)
                elif gname.startswith('G'):
                    sel = (wide['group'] == int(gname[1])).values
                else:
                    sel = (wide['flood_group'] == gname).values
                med, lo, hi = boot_median_ci(d[sel], rng)
                better = (d[sel] < 0) if k in LOWER_BETTER else (d[sel] > 0)
                paired.append(dict(condition=c, control=base, metric=k, channel=ch, group=gname,
                                   n=int(d[sel].notna().sum()),
                                   control_median=float(wide[(k, base, ch)][sel].median()),
                                   cond_median=float(wide[(k, c, ch)][sel].median()),
                                   delta_median=med, ci_lo=lo, ci_hi=hi,
                                   n_better=int(better.sum()),
                                   worst_delta=float(d[sel].max() if k in LOWER_BETTER else d[sel].min())))
    pdf = pd.DataFrame(paired)
    pdf.to_csv(OUT / 'paired_comparison.csv', index=False)

    # ---- hypotheses -----------------------------------------------------------
    def prow(c, base, metric, ch, g='all'):
        q = pdf[(pdf.condition == c) & (pdf.control == base) & (pdf.metric == metric)
                & (pdf.channel == ch) & (pdf.group == g)]
        return q.iloc[0].to_dict() if len(q) else None

    st2 = md[md.channel == 'B_unknown'].pivot(index='machine', columns='condition',
                                              values='state2_rate_eval_normal')
    au = md[md.channel == 'B_unknown'].pivot(index='machine', columns='condition', values='auroc')

    def ni(c, base):
        if c not in present or base not in present:
            return dict(decidable=False)
        rb = prow(c, base, 'auroc', 'B_unknown')
        rs = prow(c, base, 'state2_rate_eval_normal', 'B_unknown')
        ra = prow(c, base, 'auroc', 'A_binary')
        lost = int(ev[f'{c}_vs_{base}_C_state_nonzero_newly_undetected'].sum())
        gained = int(ev[f'{c}_vs_{base}_C_state_nonzero_newly_detected'].sum())
        nfl_c, nfl_b = int((st2[c] >= 0.05).sum()), int((st2[base] >= 0.05).sum())
        crit = dict(i_auroc_B=bool(rb['ci_lo'] >= -0.02), ii_C_lost=bool(lost <= 6),
                    iii_unknown_far=bool(rs['ci_hi'] <= 0.010 and nfl_c <= nfl_b + 2))
        return dict(decidable=True, supported=all(crit.values()), criteria=crit,
                    auroc_B=rb, state2=rs, C_lost=lost, C_gained=gained,
                    flooded_machines=dict(condition=nfl_c, control=nfl_b),
                    channel_A_auroc=dict(row=ra, meets_minus_0_02=bool(ra['ci_lo'] >= -0.02)),
                    events_C=dict(condition=int(md[(md.condition == c) & (md.channel == 'C_state_nonzero')].events_detected.sum()),
                                  control=int(md[(md.condition == base) & (md.channel == 'C_state_nonzero')].events_detected.sum())))
    h = dict(H1=dict(B1=ni('B1', 'A1'), B2=ni('B2', 'A1')), H2=ni('B2', 'B1'),
             secondary=dict(B2_vs_A2=ni('B2', 'A2'), B1_vs_A2=ni('B1', 'A2')))
    h3 = {}
    for c in ('B1', 'B2'):
        if c not in present:
            continue
        lostm = ev.groupby('machine')[f'{c}_vs_A1_C_state_nonzero_newly_undetected'].sum()
        harmed = []
        for m in st2.index:
            why = []
            if st2.loc[m, c] - st2.loc[m, 'A1'] >= 0.05:
                why.append(f'state2 +{st2.loc[m, c] - st2.loc[m, "A1"]:.3f}')
            if au.loc[m, c] - au.loc[m, 'A1'] <= -0.05:
                why.append(f'aurocB {au.loc[m, c] - au.loc[m, "A1"]:+.3f}')
            if lostm.get(m, 0) >= 1:
                why.append(f'C lost {int(lostm[m])}')
            if why:
                harmed.append(dict(machine=m, reasons=why))
        h3[c] = dict(observed=len(harmed) > 0, n_harmed=len(harmed), harmed=harmed,
                     worst_state2_increase=dict(machine=str((st2[c] - st2['A1']).idxmax()),
                                                delta=float((st2[c] - st2['A1']).max())),
                     worst_aurocB_drop=dict(machine=str((au[c] - au['A1']).idxmin()),
                                            delta=float((au[c] - au['A1']).min())))
    h['H3'] = h3
    h4 = {}
    for c in ('B1', 'B2'):
        if c in present:
            k = f'{c}_vs_A1'
            h4[c] = {f: int(ev[f'{k}_{f}'].sum()) for f in
                     ('flag_a_lost', 'flag_b_margin', 'flag_c_state2_to_0',
                      'flag_d_occupancy', 'absorption_flag')}
    h['H4_flags'] = h4
    if len(b3):
        h['B3'] = {c: dict(not_admitted_median=float(s.not_admitted_rate_eval_normal.median()),
                           shared_state2_median=float(s.shared_state2_rate_eval_normal.median()),
                           machines_not_admitted_ge5pct=int((s.not_admitted_rate_eval_normal >= 0.05).sum()))
                   for c, s in b3.groupby('base_condition')}
    agg = {}
    for cond in sorted(present):
        sub = md[md.condition == cond]
        agg[cond] = {ch: dict(
            micro=dict(**prf_mcc(dict(tp=int(s.tp.sum()), fp=int(s.fp.sum()),
                                      fn=int(s.fn.sum()), tn=int(s.tn.sum()))),
                       events_detected=int(s.events_detected.sum())),
            median={k: float(s[k].median()) for k in
                    ('auroc', 'auprc', 'f1', 'mcc', 'fa_per_10k_normal', 'state2_rate_eval_normal',
                     'event_detection_rate', 'in_event_occupancy_mean', 'delay_median')},
            q25={k: float(s[k].quantile(.25)) for k in ('auroc', 'f1', 'fa_per_10k_normal', 'state2_rate_eval_normal')},
            q75={k: float(s[k].quantile(.75)) for k in ('auroc', 'f1', 'fa_per_10k_normal', 'state2_rate_eval_normal')},
            mean={k: float(s[k].mean()) for k in ('auroc', 'f1', 'state2_rate_eval_normal')},
            worst=dict(auroc=float(s.auroc.min()), state2=float(s.state2_rate_eval_normal.max()),
                       fa=float(s.fa_per_10k_normal.max())))
            for ch, s in sub.groupby('channel')}
        agg[cond]['flooded_machines'] = int((sub[sub.channel == 'B_unknown'].state2_rate_eval_normal >= 0.05).sum())
    (OUT / 'aggregate_summary.json').write_text(json.dumps(dict(aggregates=agg, hypotheses=h),
                                                           indent=1, default=float))
    print(json.dumps(h, indent=1, default=float)[:6000])


if __name__ == '__main__':
    main()
