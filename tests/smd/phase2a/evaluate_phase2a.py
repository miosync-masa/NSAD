"""Phase 2A evaluation on the common evaluation set (plan §5–§6).

Usage::  python -m tests.smd.phase2a.evaluate_phase2a
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from tests.smd.metrics import confusion, prf_mcc, ranking, runs
from tests.smd.paths import REPO_ROOT
from tests.smd.phase2a import blocks as bk
from tests.smd.smd_datasets import label_events, load_labels, machine_ids

OUT = REPO_ROOT / 'results' / 'smd_phase2a'
PER = OUT / 'per_machine'
P1 = REPO_ROOT / 'results' / 'smd_phase1'
CHS = ('A_binary', 'B_unknown', 'C_state_nonzero', 'D_state1_exclusive')
LADDER = ('L10', 'L25', 'L50', 'L75')
SEED = 20261208
NB = 2000


def load_cond(m, cond):
    if cond == 'A0':
        p = np.load(P1 / 'per_machine' / f'{m}_nsad.npz')
        js = json.loads((P1 / 'per_machine' / f'{m}_nsad.json').read_text())
        return p, js
    c = 'A1' if cond == 'L100' else cond
    f = PER / f'{m}_{c}_nsad.npz'
    if not f.exists():
        return None, None
    return np.load(f), json.loads((PER / f'{m}_{c}_nsad.json').read_text())


def channel_arrays(p):
    st = p['test_state']
    al = {'A_binary': p['test_binary'].astype(bool),
          'B_unknown': p['test_unknown_mask'].astype(bool),
          'C_state_nonzero': st != 0, 'D_state1_exclusive': st == 1}
    sc = {'A_binary': p['test_score'], 'B_unknown': p['test_severity_margin'],
          'C_state_nonzero': None, 'D_state1_exclusive': None}
    return al, sc


def metrics_for(alarm, score, y, em, en, events):
    """em = evaluation mask, en = eval-normal mask (full timeline)."""
    r = confusion(alarm[em], y[em])
    r.update(prf_mcc(r))
    r.update(ranking(None if score is None else score[em], y[em]))
    det, delays, occ = 0, [], []
    for s, e in events:
        hit = np.flatnonzero(alarm[s:e])
        occ.append(float(alarm[s:e].mean()))
        if len(hit):
            det += 1
            delays.append(int(hit[0]))
    r['n_events'] = len(events)
    r['events_detected'] = det
    r['event_detection_rate'] = det / len(events) if events else np.nan
    r['delay_median'] = float(np.median(delays)) if delays else np.nan
    r['in_event_occupancy_mean'] = float(np.mean(occ)) if occ else np.nan
    yb = y.astype(bool)
    fae = sum(1 for s, e in runs(alarm) if not yb[s:e].any() and en[s:e].any())
    r['fa_episodes'] = fae
    r['fa_episodes_per_10k_eval_normal'] = 1e4 * fae / max(en.sum(), 1)
    if score is not None:                          # equal-FAR diagnostic (1%)
        thr = np.quantile(score[en], 0.99)
        a2 = score > thr
        r['eqfar1_event_detection_rate'] = float(np.mean([a2[s:e].any() for s, e in events]))
        r['eqfar1_recall'] = float(a2[yb].mean())
    return r


def boot_median_ci(x, rng, n=NB):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return (np.nan, np.nan, np.nan)
    b = [np.median(rng.choice(x, len(x))) for _ in range(n)]
    return (float(np.median(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)))


def main():
    rs1 = pd.read_csv(P1 / 'regime_statistics.csv').set_index('machine')
    splits = bk.all_splits()
    conds = ['A0', 'A1', 'A2'] + list(LADDER)
    rows, ev_rows, absorb = [], [], []
    for m in machine_ids():
        sp = splits[m]
        y = load_labels(m).astype(int)
        em = bk.eval_mask(sp)
        en = em & (y == 0)
        events = label_events(y)
        grp = 'flooded' if rs1.loc[m, 'unknown_flooded'] else 'non_flooded'
        a1_ref = np.zeros(len(y), bool)
        for src, a, b in bk.select(sp, 'A1'):
            if src == 'test':
                a1_ref[a:b] = True
        ref_idx = np.flatnonzero(a1_ref)
        cache = {}
        for cond in conds:
            p, js = load_cond(m, cond)
            if p is None:
                continue
            al, sc = channel_arrays(p)
            cache[cond] = (p, al)
            n_ref = js.get('n_ref_frames', sp['n_train']) if cond != 'A0' else sp['n_train']
            st2 = float(p['test_unknown_mask'][en].mean())
            mg = p['test_severity_margin']
            for ch in CHS:
                r = dict(machine=m, group=grp, condition=cond, channel=ch,
                         K=js['K_eff'], n_ref_frames=n_ref,
                         state2_rate_eval_normal=st2,
                         margin_median_eval_normal=float(np.median(mg[en])),
                         margin_median_anomaly=float(np.median(mg[y == 1])),
                         bic_per_K=json.dumps(js['bic_per_K']),
                         regime_population=json.dumps(np.bincount(
                             p['test_regimes'][en], minlength=js['K_eff']).tolist()))
                r.update(metrics_for(al[ch], sc[ch], y, em, en, events))
                rows.append(r)
        # per-event table + absorption audit (A0 vs A1 vs A2)
        for i, (s, e) in enumerate(events):
            d = (int(np.min(np.abs(ref_idx - np.clip(ref_idx, s, e - 1))))
                 if len(ref_idx) else np.nan)
            row = dict(machine=m, group=grp, event_index=i, start=s, end=e,
                       length=e - s, dist_to_nearest_A1_test_ref=d)
            for cond in ('A0', 'A1', 'A2'):
                if cond not in cache:
                    continue
                p, al = cache[cond]
                row[f'{cond}_margin_median'] = float(np.median(p['test_severity_margin'][s:e]))
                row[f'{cond}_score_median'] = float(np.median(p['test_score'][s:e]))
                for ch in CHS:
                    row[f'{cond}_{ch}_detected'] = bool(al[ch][s:e].any())
                row[f'{cond}_C_occupancy'] = float(al['C_state_nonzero'][s:e].mean())
            for cond in ('A1', 'A2'):
                if f'{cond}_A_binary_detected' in row:
                    row[f'{cond}_delta_margin'] = row[f'{cond}_margin_median'] - row['A0_margin_median']
                    for ch in CHS:
                        row[f'{cond}_{ch}_newly_undetected'] = (
                            row[f'A0_{ch}_detected'] and not row[f'{cond}_{ch}_detected'])
                        row[f'{cond}_{ch}_newly_detected'] = (
                            not row[f'A0_{ch}_detected'] and row[f'{cond}_{ch}_detected'])
            absorb.append(row)
        print(m, 'evaluated', sorted(cache), flush=True)

    md = pd.DataFrame(rows)
    md.to_csv(OUT / 'machine_metrics.csv', index=False)
    ab = pd.DataFrame(absorb)
    ab.to_csv(OUT / 'anomaly_absorption_audit.csv', index=False)

    # ---- paired comparison vs A0 -------------------------------------------
    keys = [('B_unknown', 'state2_rate_eval_normal'), ('A_binary', 'fa_per_10k_normal'),
            ('C_state_nonzero', 'fa_per_10k_normal'), ('A_binary', 'auroc'),
            ('B_unknown', 'auroc'), ('A_binary', 'auprc'), ('B_unknown', 'auprc'),
            ('A_binary', 'f1'), ('B_unknown', 'f1'), ('C_state_nonzero', 'f1'),
            ('A_binary', 'mcc'), ('C_state_nonzero', 'mcc'),
            ('C_state_nonzero', 'event_detection_rate'),
            ('A_binary', 'event_detection_rate'), ('B_unknown', 'event_detection_rate'),
            ('C_state_nonzero', 'in_event_occupancy_mean'),
            ('C_state_nonzero', 'fa_episodes_per_10k_eval_normal'),
            ('A_binary', 'eqfar1_event_detection_rate'),
            ('B_unknown', 'eqfar1_event_detection_rate')]
    wide = md.pivot_table(index=['machine', 'group'], columns=['condition', 'channel'],
                          values=sorted({k for _, k in keys} | {'events_detected'}))
    comp_rows, paired = [], []
    rng = np.random.default_rng(SEED)
    for m, grp in wide.index:
        r = dict(machine=m, group=grp)
        for ch, k in keys + [('C_state_nonzero', 'events_detected')]:
            for cond in ('A0', 'A1', 'A2'):
                try:
                    r[f'{k}|{ch}|{cond}'] = float(wide.loc[(m, grp), (k, cond, ch)])
                except KeyError:
                    r[f'{k}|{ch}|{cond}'] = np.nan
            for cond in ('A1', 'A2'):
                r[f'{k}|{ch}|d_{cond}'] = r[f'{k}|{ch}|{cond}'] - r[f'{k}|{ch}|A0']
        comp_rows.append(r)
    comp = pd.DataFrame(comp_rows)
    comp.to_csv(OUT / 'phase1_phase2a_comparison.csv', index=False)
    for ch, k in keys:
        for cond in ('A1', 'A2'):
            for g in ('all', 'flooded', 'non_flooded'):
                sub = comp if g == 'all' else comp[comp.group == g]
                col = f'{k}|{ch}|d_{cond}'
                med, lo, hi = boot_median_ci(sub[col], rng)
                paired.append(dict(metric=k, channel=ch, condition=cond, group=g,
                                   n=int(sub[col].notna().sum()),
                                   a0_median=float(sub[f'{k}|{ch}|A0'].median()),
                                   cond_median=float(sub[f'{k}|{ch}|{cond}'].median()),
                                   delta_median=med, ci_lo=lo, ci_hi=hi,
                                   n_improved=int((sub[col] < 0).sum()) if 'rate_eval' in k or 'fa_' in k
                                   else int((sub[col] > 0).sum())))
    pdf = pd.DataFrame(paired)
    pdf.to_csv(OUT / 'paired_comparison.csv', index=False)

    # ---- aggregates, flooded counts, hypotheses -----------------------------
    agg = {}
    for cond in conds:
        sub = md[md.condition == cond]
        if sub.empty:
            continue
        a = dict(n_machines=int(sub.machine.nunique()))
        st = sub[sub.channel == 'B_unknown'].set_index('machine').state2_rate_eval_normal
        a['flooded_machines'] = int((st >= 0.05).sum())
        a['flooded_among_phase1_flooded'] = int((st[[m for m in st.index if rs1.loc[m, 'unknown_flooded']]] >= 0.05).sum())
        for ch in CHS:
            s = sub[sub.channel == ch]
            a[ch] = dict(
                micro=dict(**prf_mcc(dict(tp=int(s.tp.sum()), fp=int(s.fp.sum()),
                                          fn=int(s.fn.sum()), tn=int(s.tn.sum()))),
                           events_detected=int(s.events_detected.sum()),
                           n_events=int(s.n_events.sum())),
                median={k: float(s[k].median()) for k in
                        ('auroc', 'auprc', 'f1', 'mcc', 'fa_per_10k_normal',
                         'event_detection_rate', 'delay_median', 'in_event_occupancy_mean',
                         'state2_rate_eval_normal', 'fa_episodes_per_10k_eval_normal')},
                q25={k: float(s[k].quantile(.25)) for k in ('auroc', 'f1', 'fa_per_10k_normal')},
                q75={k: float(s[k].quantile(.75)) for k in ('auroc', 'f1', 'fa_per_10k_normal')})
        agg[cond] = a

    def row(metric, ch, cond, g='all'):
        q = pdf[(pdf.metric == metric) & (pdf.channel == ch) & (pdf.condition == cond) & (pdf.group == g)]
        return q.iloc[0].to_dict()
    h = {}
    r1 = row('state2_rate_eval_normal', 'B_unknown', 'A1')
    h['H1'] = dict(supported=bool(r1['ci_hi'] < 0), all=r1,
                   flooded=row('state2_rate_eval_normal', 'B_unknown', 'A1', 'flooded'),
                   non_flooded=row('state2_rate_eval_normal', 'B_unknown', 'A1', 'non_flooded'))
    ra, rb = row('auroc', 'A_binary', 'A1'), row('auroc', 'B_unknown', 'A1')
    ev0 = agg['A0']['C_state_nonzero']['micro']['events_detected']
    ev1 = agg['A1']['C_state_nonzero']['micro']['events_detected'] if 'A1' in agg else np.nan
    h['H2'] = dict(supported=bool(ra['ci_lo'] >= -0.02 and rb['ci_lo'] >= -0.02 and ev0 - ev1 <= 6),
                   auroc_A=ra, auroc_B=rb, events_C_A0=ev0, events_C_A1=ev1,
                   newly_undetected_C=int(ab.get('A1_C_state_nonzero_newly_undetected',
                                                 pd.Series(dtype=bool)).sum()),
                   newly_detected_C=int(ab.get('A1_C_state_nonzero_newly_detected',
                                               pd.Series(dtype=bool)).sum()))
    r3 = row('state2_rate_eval_normal', 'B_unknown', 'A2')
    h['H3'] = dict(supported=bool(r3['ci_hi'] < 0), all=r3,
                   flooded=row('state2_rate_eval_normal', 'B_unknown', 'A2', 'flooded'))
    # H5 machine-3-4
    m = 'machine-3-4'
    sub = ab[ab.machine == m]
    h5 = dict(state2_eval_normal={c: float(md[(md.machine == m) & (md.condition == c)
                                              & (md.channel == 'B_unknown')].state2_rate_eval_normal.iloc[0])
                                  for c in ('A0', 'A1', 'A2') if c in agg},
              events=sub[['event_index', 'start', 'length'] +
                         [c for c in sub.columns if c.endswith('C_state_nonzero_detected')
                          or c.endswith('margin_median')]].to_dict('records'))
    h['H5'] = h5
    (OUT / 'aggregate_summary.json').write_text(json.dumps(dict(aggregates=agg, hypotheses=h),
                                                           indent=1, default=float))

    # ---- coverage ladder ----------------------------------------------------
    lad = md[md.condition.isin(['A0', 'A2', 'A1'] + list(LADDER))].copy()
    pool = {mm: sum(c.length for c in splits[mm]['pool']) for mm in machine_ids()}
    lad['pool_fraction'] = lad.n_ref_frames / lad.machine.map(pool)
    lad = lad.pivot_table(index=['machine', 'group', 'condition', 'n_ref_frames', 'pool_fraction'],
                          columns='channel',
                          values=['state2_rate_eval_normal', 'fa_per_10k_normal', 'auroc',
                                  'auprc', 'event_detection_rate', 'f1'])
    lad.columns = [f'{a}|{b}' for a, b in lad.columns]
    lad.reset_index().to_csv(OUT / 'coverage_ladder.csv', index=False)
    # ---- computational profile (A0 from Phase 1 logs) ----------------------
    prof = []
    for mm in machine_ids():
        try:
            r = json.loads((P1 / 'logs' / f'{mm}_nsad.log').read_text())
            prof.append(dict(machine=mm, condition='A0', n_ref_frames=r['n_train'],
                             n_blocks=1, K_selected=r['K_selected'], fit_s=r['fit_s'],
                             inference_s=r['inference_s'], test_fps=r['test_fps'],
                             peak_rss_mb=r['peak_rss_mb'], status=r['status'],
                             note='Phase 1 fit includes an extra in-sample train pass'))
        except Exception:
            pass
        for cond in ('A1', 'A2') + LADDER:
            f = OUT / 'logs' / f'{mm}_{cond}.log'
            if f.exists():
                try:
                    r = json.loads(f.read_text())
                except Exception:
                    r = dict(machine=mm, condition=cond, status='error (see log)')
                prof.append({k: r.get(k) for k in ('machine', 'condition', 'n_ref_frames',
                                                    'n_blocks', 'K_selected', 'fit_s',
                                                    'inference_s', 'test_fps',
                                                    'peak_rss_mb', 'status')})
    pd.DataFrame(prof).to_csv(OUT / 'computational_profile.csv', index=False)
    print(json.dumps(h, indent=1, default=float)[:4000])


if __name__ == '__main__':
    main()
