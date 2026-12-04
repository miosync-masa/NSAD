"""Phase 2B-K evaluation (plan doc/explorations/experiment_plan_smd_phase2b_k.md).

K selection uses ONLY the saved BIC table (selection rule of the detector:
BIC-minimal K among K <= K_max whose smallest cluster has >= 50 reference
frames; fallback K = 1). Evaluation results never feed back into K.

Two alarm rules on the same GMM log-likelihood (score = -ll for AUROC/AUPRC):
  unknown05  ll < 0.5th percentile of in-sample reference ll  (= NSAD channel B rule)
  gmm1pct    -ll > 99th percentile of in-sample reference -ll (= Phase 2A/2B GMM baseline)

Usage::  python -m tests.smd.phase2b_k.evaluate_k
"""

from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd

from tests.smd.paths import REPO_ROOT
from tests.smd.phase2a import blocks as bk
from tests.smd.phase2a.evaluate_phase2a import boot_median_ci, load_cond, metrics_for
from tests.smd.phase2b import groups as gr
from tests.smd.phase2b.absorption_phase2b import H, classify, nearest
from tests.smd.phase2b_k.fit_k import K_GRID, MIN_FRAMES, reference
from tests.smd.smd_datasets import label_events, load_labels, load_test, machine_ids

OUT = REPO_ROOT / 'results' / 'smd_phase2b_k'
P2B = REPO_ROOT / 'results' / 'smd_phase2b'
P1 = REPO_ROOT / 'results' / 'smd_phase1'
KMAXES = (5, 10, 20, 40, 60)
SEED, NB = 20261211, 2000
RULES = ('unknown05', 'gmm1pct')
LOWER_BETTER = ('unknown_rate_eval_normal', 'fa_per_10k_normal')
FOCUS = ('machine-1-8', 'machine-3-5')


def bic_table():
    rows = [json.loads(x) for x in (OUT / 'logs' / 'fit_k.jsonl').read_text().splitlines()]
    t = pd.DataFrame([r for r in rows if r['status'] == 'ok'])
    t = t.sort_values(['group', 'K']).drop_duplicates(['group', 'K'], keep='last')
    return t


def select_K(t: pd.DataFrame, g: int, kmax: int) -> int:
    s = t[(t.group == g) & (t.K <= kmax) & t.eligible]
    return int(s.loc[s.bic.idxmin(), 'K']) if len(s) else 1


def load_gmm(g, K):
    return pickle.loads((OUT / 'gmm' / f'g{g}_K{K}.pkl').read_bytes())


def main():
    rs1 = pd.read_csv(P1 / 'regime_statistics.csv').set_index('machine')
    t = bic_table()
    assert all(len(t[t.group == g]) == len(K_GRID) for g in gr.GROUPS), 'missing K fits'
    sel = {(g, km): select_K(t, g, km) for g in gr.GROUPS for km in KMAXES}
    selrows = [dict(group=g, K_max=km, selected_K=k,
                    bic=float(t[(t.group == g) & (t.K == k)].bic.iloc[0]),
                    fit_s_search_total=float(t[(t.group == g) & (t.K <= km)].fit_s.sum()),
                    selected_model_bytes=int(t[(t.group == g) & (t.K == k)].model_bytes.iloc[0]))
               for (g, km), k in sel.items()]
    pd.DataFrame(selrows).to_csv(OUT / 'selected_K.csv', index=False)
    t.to_csv(OUT / 'bic_vs_K.csv', index=False)
    print(pd.DataFrame(selrows).to_string())

    splits = bk.all_splits()
    curve, mrows, evrows, comp, aud, integ = [], [], [], [], [], []
    nn_cache = {}
    for g in gr.GROUPS:
        clean, mu, sd, mach_idx, pieces = reference(g)
        ms = gr.group_machines(g)
        b2ref = np.load(P2B / 'per_group' / f'g{g}_B2_ref.npz')
        tests = {m: (load_test(m) - mu) / sd for m in ms}
        labels = {m: load_labels(m).astype(int) for m in ms}
        a1 = {m: load_cond(m, 'A1')[0] for m in ms}
        sel_K = sorted({sel[(g, km)] for km in KMAXES})
        for K in K_GRID:
            gmm = load_gmm(g, K)
            rll = gmm.score_samples(clean)
            floor = float(np.percentile(rll, 0.5))
            thr = float(np.percentile(-rll, 99.0))
            q75, q25 = np.percentile(rll, [75, 25])
            iqr = float(abs(q75 - q25)) + 1e-12
            keep = K in sel_K
            if keep:
                rlab = gmm.predict(clean)
                T = np.zeros((K, len(ms)), int)
                np.add.at(T, (rlab, mach_idx), 1)
                Te = np.zeros((K, len(ms)), int)
            for j, m in enumerate(ms):
                sp = splits[m]
                y = labels[m]
                em = bk.eval_mask(sp)
                en = em & (y == 0)
                events = label_events(y)
                ll = gmm.score_samples(tests[m])
                score = -ll
                for rule in RULES:
                    alarm = ll < floor if rule == 'unknown05' else score > thr
                    r = dict(machine=m, group=g, flood_group='flooded' if rs1.loc[m, 'unknown_flooded'] else 'non_flooded',
                             K=K, rule=rule, unknown_rate_eval_normal=float(alarm[en].mean()))
                    r.update(metrics_for(alarm, score, y, em, en, events))
                    curve.append(r)
                if not keep:
                    continue
                unk = ll < floor
                margin = (floor - ll) / iqr
                reg = gmm.predict(tests[m])
                np.add.at(Te, (reg[en], np.full(int(en.sum()), j)), 1)
                if K == 5:                 # integrity: must reproduce B2 channel B
                    b2 = np.load(P2B / 'per_machine' / f'{m}_B2_nsad.npz')
                    integ.append(dict(machine=m, group=g,
                                      max_abs_ll_diff=float(np.max(np.abs(b2['test_log_likelihood'] - ll))),
                                      unknown_mask_identical=bool((b2['test_unknown_mask'].astype(bool) == unk).all()),
                                      floor_diff=float(floor - float(json.loads((P2B / 'per_group' / f'g{g}_B2.json').read_text())['ll_floor'])),
                                      ref_ll_max_abs_diff=float(np.max(np.abs(rll - b2ref['ref_log_likelihood'])))))
                a1u = a1[m]['test_unknown_mask'].astype(bool)
                a1mg = a1[m]['test_severity_margin']
                for i, (s, e) in enumerate(events):
                    vals, cnt = np.unique(reg[s:e], return_counts=True)
                    rg = int(vals[np.argmax(cnt)])
                    row = dict(machine=m, group=g, K=K, event_index=i, start=s, end=e, length=e - s,
                               detected=bool(unk[s:e].any()), occupancy=float(unk[s:e].mean()),
                               margin_median=float(np.median(margin[s:e])), majority_regime=rg,
                               A1_detected=bool(a1u[s:e].any()), A1_occupancy=float(a1u[s:e].mean()),
                               A1_margin_median=float(np.median(a1mg[s:e])))
                    row['flag_a_lost'] = row['A1_detected'] and not row['detected']
                    row['flag_b_margin'] = row['A1_margin_median'] > 0 and row['margin_median'] <= 0
                    row['flag_c_unknown_to_known'] = row['A1_occupancy'] > 0.5 and row['occupancy'] < 0.5
                    row['flag_d_occupancy'] = row['A1_occupancy'] - row['occupancy'] >= 0.5
                    row['absorption_flag'] = bool(row['flag_a_lost'] or row['flag_b_margin']
                                                  or row['flag_c_unknown_to_known'] or row['flag_d_occupancy'])
                    row['newly_detected'] = row['detected'] and not row['A1_detected']
                    if row['absorption_flag']:
                        key = (m, i)
                        if key not in nn_cache:            # K-independent (same reference)
                            Q = tests[m][s:e]
                            d_own = nearest(Q, clean[mach_idx == j])
                            d_oth = nearest(Q, clean[mach_idx != j])
                            nn_cache[key] = (float((d_oth < d_own).mean()), float(np.median(d_own)),
                                             float(np.median(d_oth)))
                        fo, do, dt = nn_cache[key]
                        rowT = T[rg]
                        row.update(frac_nearest_ref_other_machine=fo, median_nn_dist_own=do,
                                   median_nn_dist_other=dt,
                                   regime_own_machine_share=float(rowT[j] / max(rowT.sum(), 1)),
                                   regime_class=classify(float(np.exp(H(rowT))), rowT.max() / max(rowT.sum(), 1))
                                   if rowT.sum() else 'empty',
                                   cross_machine_candidate=fo > 0.5)
                    evrows.append(row)
            if keep:
                hm = H(T.sum(axis=0))
                hmr = float(sum(T[k].sum() / T.sum() * H(T[k]) for k in range(K) if T[k].sum()))
                cls = [classify(float(np.exp(H(T[k]))), T[k].max() / T[k].sum()) for k in range(K) if T[k].sum()]
                Tne = Te.sum(axis=0)
                hme = H(Tne)
                hmre = float(sum(Te[k].sum() / Te.sum() * H(Te[k]) for k in range(K) if Te[k].sum()))
                comp.append(dict(group=g, K=K, n_machines=len(ms), H_machine=hm,
                                 H_machine_given_regime=hmr, normalized_MI=1 - hmr / hm,
                                 normalized_MI_eval_normal=1 - hmre / hme if hme > 0 else np.nan,
                                 n_shared=cls.count('shared'), n_mixed=cls.count('mixed'),
                                 n_machine_specific=cls.count('machine-specific'),
                                 regimes_per_machine_median=float(np.median((T > 0).sum(axis=0))),
                                 machines_with_own_specific_regime=int(len({int(T[k].argmax()) for k in range(K)
                                                                            if T[k].sum() and T[k].max() / T[k].sum() >= 0.8})),
                                 per_regime=json.dumps([dict(regime=k, n=int(T[k].sum()),
                                                             dominant=ms[int(T[k].argmax())],
                                                             dominant_share=float(T[k].max() / max(T[k].sum(), 1)),
                                                             effective=float(np.exp(H(T[k]))) if T[k].sum() else 0.0)
                                                        for k in range(K)])))
            print('group', g, 'K', K, 'done', flush=True)

    cv = pd.DataFrame(curve)
    cv.to_csv(OUT / 'k_curve_metrics.csv', index=False)
    evd = pd.DataFrame(evrows)
    evd.to_csv(OUT / 'event_table.csv', index=False)
    pd.DataFrame(comp).to_csv(OUT / 'regime_machine_composition.csv', index=False)
    ig = pd.DataFrame(integ)
    ig.to_csv(OUT / 'integrity_k5_vs_b2.csv', index=False)

    # ---- K_max conditions + controls -------------------------------------------
    rows = []
    for km in KMAXES:
        for g in gr.GROUPS:
            k = sel[(g, km)]
            s = cv[(cv.group == g) & (cv.K == k)].copy()
            s['condition'] = f'KM{km}'
            s['selected_K'] = k
            rows.append(s)
    md = pd.concat(rows, ignore_index=True)
    b2m = pd.read_csv(P2B / 'machine_metrics.csv')
    ctl = b2m[(b2m.channel == 'B_unknown') & b2m.condition.isin(['A1', 'A2', 'B2'])].copy()
    ctl['rule'] = 'unknown05'
    ctl['unknown_rate_eval_normal'] = ctl['fa_per_10k_normal'] / 1e4   # channel-B alarm rate on eval-normal
    bl = pd.read_csv(P2B / 'baseline_comparison.csv')
    bl = bl[(bl.method == 'gmm_likelihood_only') & bl.condition.isin(['A1', 'A2', 'B2'])].copy()
    bl['rule'] = 'gmm1pct'
    bl['unknown_rate_eval_normal'] = np.nan
    bl['flood_group'] = bl.machine.map(lambda m: 'flooded' if rs1.loc[m, 'unknown_flooded'] else 'non_flooded')
    cols = ['machine', 'group', 'flood_group', 'condition', 'rule', 'unknown_rate_eval_normal',
            'auroc', 'auprc', 'precision', 'recall', 'f1', 'mcc', 'fa_per_10k_normal',
            'events_detected', 'n_events', 'event_detection_rate', 'in_event_occupancy_mean',
            'delay_median', 'tp', 'fp', 'fn', 'tn']
    allm = pd.concat([md.reindex(columns=cols + ['selected_K']), ctl.reindex(columns=cols),
                      bl.reindex(columns=cols)], ignore_index=True)
    allm.to_csv(OUT / 'machine_metrics.csv', index=False)

    # unknown rate under gmm1pct for baseline rows = its FA on eval-normal frames
    allm.loc[allm.rule == 'gmm1pct', 'unknown_rate_eval_normal'] = \
        allm.loc[allm.rule == 'gmm1pct', 'fa_per_10k_normal'] / 1e4

    # ---- paired comparisons -------------------------------------------------------
    rng = np.random.default_rng(SEED)
    metrics = ('unknown_rate_eval_normal', 'auroc', 'auprc', 'f1', 'mcc', 'precision', 'recall',
               'fa_per_10k_normal', 'event_detection_rate', 'in_event_occupancy_mean')
    pairs = [(f'KM{k}', c) for k in KMAXES for c in ('A1', 'A2', 'B2')] + \
            [(f'KM{k}', 'KM5') for k in KMAXES if k != 5]
    paired = []
    for rule in RULES:
        w = allm[allm.rule == rule].pivot_table(index=['machine', 'group', 'flood_group'],
                                                 columns='condition', values=list(metrics)).reset_index()
        for c, base in pairs:
            for mt in metrics:
                if (mt, c) not in w or (mt, base) not in w:
                    continue
                d = w[(mt, c)] - w[(mt, base)]
                for gname in ('all', 'G1', 'G2', 'G3', 'flooded', 'non_flooded'):
                    if gname == 'all':
                        msk = np.ones(len(w), bool)
                    elif gname.startswith('G'):
                        msk = (w['group'] == int(gname[1])).values
                    else:
                        msk = (w['flood_group'] == gname).values
                    med, lo, hi = boot_median_ci(d[msk], rng)
                    better = (d[msk] < 0) if mt in LOWER_BETTER else (d[msk] > 0)
                    paired.append(dict(rule=rule, condition=c, control=base, metric=mt, group=gname,
                                       n=int(d[msk].notna().sum()), control_median=float(w[(mt, base)][msk].median()),
                                       cond_median=float(w[(mt, c)][msk].median()), delta_median=med,
                                       ci_lo=lo, ci_hi=hi, n_better=int(better.sum())))
    pdf = pd.DataFrame(paired)
    pdf.to_csv(OUT / 'paired_comparison.csv', index=False)

    # ---- group / overall aggregates ------------------------------------------------
    agg = []
    for (cond, rule), s in allm.groupby(['condition', 'rule']):
        for gname, ss in [('all', s)] + [(f'G{g}', s[s.group == g]) for g in gr.GROUPS]:
            if ss.empty:
                continue
            agg.append(dict(condition=cond, rule=rule, group=gname, n=len(ss),
                            selected_K=json.dumps(sorted(set(ss.selected_K.dropna().astype(int))))
                            if 'selected_K' in ss and ss.selected_K.notna().any() else '',
                            **{f'median_{k}': float(ss[k].median()) for k in metrics},
                            mean_auroc=float(ss.auroc.mean()), worst_auroc=float(ss.auroc.min()),
                            worst_unknown_rate=float(ss.unknown_rate_eval_normal.max()),
                            flooded_machines=int((ss.unknown_rate_eval_normal >= 0.05).sum()),
                            events_detected=int(ss.events_detected.sum()),
                            micro_precision=float(ss.tp.sum() / max(ss.tp.sum() + ss.fp.sum(), 1)),
                            micro_recall=float(ss.tp.sum() / max(ss.tp.sum() + ss.fn.sum(), 1))))
    ag = pd.DataFrame(agg)
    ag.to_csv(OUT / 'group_metrics.csv', index=False)

    # ---- pre-registered reading -----------------------------------------------------
    def prow(c, base, mt, rule='unknown05', g='all'):
        q = pdf[(pdf.rule == rule) & (pdf.condition == c) & (pdf.control == base) & (pdf.metric == mt) & (pdf.group == g)]
        return q.iloc[0].to_dict()
    u = allm[allm.rule == 'unknown05'].pivot(index='machine', columns='condition', values='unknown_rate_eval_normal')
    verdict = {}
    for km in KMAXES:
        c = f'KM{km}'
        ra, rs = prow(c, 'A1', 'auroc'), prow(c, 'A1', 'unknown_rate_eval_normal')
        ev_c = evd[evd.apply(lambda r: sel[(r.group, km)] == r.K, axis=1)]
        lost = int(ev_c.flag_a_lost.sum())
        crit = dict(i_auroc=bool(ra['ci_lo'] >= -0.02), ii_lost_le_6=bool(lost <= 6),
                    iii_unknown_far=bool(rs['ci_hi'] <= 0.010 and (u[c] >= 0.05).sum() <= (u['A1'] >= 0.05).sum() + 2))
        verdict[c] = dict(selected_K={f'G{g}': sel[(g, km)] for g in gr.GROUPS}, criteria_vs_A1=crit,
                          meets_all_vs_A1=all(crit.values()), auroc_vs_A1=ra, unknown_vs_A1=rs,
                          B_lost_vs_A1=lost, B_gained_vs_A1=int(ev_c.newly_detected.sum()),
                          absorption_flags=int(ev_c.absorption_flag.sum()),
                          cross_machine_candidates=int(ev_c.get('cross_machine_candidate', pd.Series(dtype=bool)).fillna(False).astype(bool).sum()),
                          flooded=int((u[c] >= 0.05).sum()),
                          vs_KM5=dict(auroc=prow(c, 'KM5', 'auroc') if km != 5 else None,
                                      unknown=prow(c, 'KM5', 'unknown_rate_eval_normal') if km != 5 else None))
    k5_reproduces = bool(len(ig) == 28 and ig.unknown_mask_identical.all())
    larger = [verdict[f'KM{k}'] for k in KMAXES if k != 5 and any(sel[(g, k)] > 5 for g in gr.GROUPS)]
    if not k5_reproduces:
        cap = 'invalid: KM5 does not reproduce B2 channel B'
    elif not verdict['KM5']['meets_all_vs_A1'] and any(v['meets_all_vs_A1'] for v in larger):
        cap = 'supported'
    elif any((v['vs_KM5']['auroc']['ci_lo'] > 0) or (v['vs_KM5']['unknown']['ci_hi'] < 0)
             or v['flooded'] < verdict['KM5']['flooded'] for v in larger):
        cap = 'partially supported'
    else:
        cap = 'not supported'
    focus = {m: allm[(allm.machine == m) & (allm.rule == 'unknown05')][
        ['condition', 'unknown_rate_eval_normal', 'auroc', 'auprc', 'f1', 'events_detected', 'n_events']]
        .set_index('condition').round(4).to_dict('index') for m in FOCUS}
    summary = dict(selected_K={f'KM{km}': {f'G{g}': sel[(g, km)] for g in gr.GROUPS} for km in KMAXES},
                   k5_reproduces_B2_channel_B=k5_reproduces, capacity_hypothesis=cap,
                   verdict=verdict, focus_machines=focus,
                   group3={c: ag[(ag.condition == c) & (ag.rule == 'unknown05') & (ag.group == 'G3')]
                           [['median_auroc', 'median_unknown_rate_eval_normal', 'flooded_machines', 'events_detected']]
                           .round(4).to_dict('records') for c in ['A1', 'A2', 'B2'] + [f'KM{k}' for k in KMAXES]})
    (OUT / 'aggregate_summary.json').write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps(dict(selected_K=summary['selected_K'], k5_reproduces=k5_reproduces,
                          capacity=cap), indent=1))


if __name__ == '__main__':
    main()
