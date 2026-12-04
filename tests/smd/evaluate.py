"""SMD Phase 1 — label evaluation of saved predictions (E1, E2, E4).

Reads ``results/smd_phase1/per_machine/*_nsad.npz`` (produced label-free by
``tests.smd.run_benchmark``) and the official test labels.

Outputs: machine_metrics.csv, event_metrics.csv, channel_complementarity.csv,
regime_statistics.csv, e1_e2_summary.json, computational_profile.csv.

Usage::  python -m tests.smd.evaluate
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from tests.smd.metrics import channel_metrics, event_detection, runs
from tests.smd.paths import LOGS, PER_MACHINE, RESULTS
from tests.smd.smd_datasets import (group_of, label_events, load_labels,
                                    load_test, load_train, machine_ids)

CHANNELS = ('A_binary', 'B_unknown', 'C_state_nonzero', 'D_state1_exclusive')


def load_pred(m: str) -> dict:
    return dict(np.load(PER_MACHINE / f'{m}_nsad.npz'))


def channels(p: dict, prefix: str = 'test'):
    a = p[f'{prefix}_binary'].astype(bool)
    b = p[f'{prefix}_unknown_mask'].astype(bool)
    st = p[f'{prefix}_state']
    alarms = {'A_binary': a, 'B_unknown': b, 'C_state_nonzero': st != 0,
              'D_state1_exclusive': st == 1}
    scores = {'A_binary': p[f'{prefix}_score'],
              'B_unknown': p[f'{prefix}_severity_margin'],
              'C_state_nonzero': None, 'D_state1_exclusive': None}
    return alarms, scores


def _entropy(counts):
    p = np.asarray(counts, dtype=float)
    p = p[p > 0] / p.sum()
    return float(-(p * np.log(p)).sum())


def regime_stats(m, p, y, summ, audit_row):
    K = summ['K_eff']
    reg_te, reg_tr = p['test_regimes'], p['train_regimes']
    norm = ~y.astype(bool)
    occ_tr = np.bincount(reg_tr, minlength=K) / len(reg_tr)
    occ_te = np.bincount(reg_te[norm], minlength=K) / max(norm.sum(), 1)
    occ_te_anom = (np.bincount(reg_te[~norm], minlength=K) / max((~norm).sum(), 1)
                   if (~norm).any() else np.full(K, np.nan))
    durs = [e - s for k in range(K) for s, e in runs(reg_te == k)]
    trans = np.zeros((K, K), dtype=int)
    for a, b in zip(reg_te[:-1], reg_te[1:]):
        trans[a, b] += 1
    n_switch = int((reg_te[1:] != reg_te[:-1]).sum())
    ll_tr = p['train_log_likelihood']
    ll_te_n = p['test_log_likelihood'][norm]
    unk_n = float(p['test_unknown_mask'][norm].mean())
    row = dict(
        machine=m, group=group_of(m), K_selected=K,
        bic_per_K=json.dumps(summ['bic_per_K']),
        occupancy_train=json.dumps(np.round(occ_tr, 4).tolist()),
        occupancy_test_normal=json.dumps(np.round(occ_te, 4).tolist()),
        occupancy_test_anomaly=json.dumps(np.round(occ_te_anom, 4).tolist()),
        occupancy_entropy_train=_entropy(occ_tr),
        occupancy_entropy_test_normal=_entropy(occ_te),
        regime_run_median=float(np.median(durs)) if durs else np.nan,
        regime_run_p90=float(np.percentile(durs, 90)) if durs else np.nan,
        regime_runs=len(durs),
        transitions_test=n_switch,
        transition_rate_per_1k_test=1e3 * n_switch / max(len(reg_te) - 1, 1),
        transition_matrix_test=json.dumps(trans.tolist()),
        transition_rate_per_1k_train=1e3 * int(
            (reg_tr[1:] != reg_tr[:-1]).sum()) / max(len(reg_tr) - 1, 1),
        conf_median_train=float(np.median(p['train_regime_confidence'])),
        conf_median_test_normal=float(np.median(p['test_regime_confidence'][norm])),
        ll_floor=summ['ll_floor'], ll_clean_iqr=summ['ll_clean_iqr'],
        ll_median_train=float(np.median(ll_tr)),
        ll_median_test_normal=float(np.median(ll_te_n)),
        margin_median_test_normal=float(np.median(p['test_severity_margin'][norm])),
        margin_p90_test_normal=float(np.percentile(p['test_severity_margin'][norm], 90)),
        margin_median_test_anomaly=(float(np.median(p['test_severity_margin'][~norm]))
                                    if (~norm).any() else np.nan),
        ks_ll_train_vs_test_normal=float(ks_2samp(ll_tr, ll_te_n).statistic),
        unknown_rate_train_insample=float(p['train_unknown_mask'].mean()),
        unknown_rate_test_normal=unk_n,
        binary_far_train_insample=float(p['train_binary'].mean()),
        binary_far_test_normal=float(p['test_binary'][norm].mean()),
        frac_test_outside_train_range=audit_row['n_test_outside_train_range'] / len(y),
        n_const_train_varying_test=int(audit_row['n_const_train_but_varying_test']),
    )
    row['single_regime'] = K == 1
    row['unknown_flooded'] = unk_n >= 0.05
    row['shift_confounded'] = bool(row['unknown_flooded'] and (
        row['n_const_train_varying_test'] > 0
        or row['frac_test_outside_train_range'] >= 0.5))
    return row


def const_channel_attribution(m, p, audit_row):
    """H0-port check: fraction of State-2 test frames in which a train-constant
    channel departs from its train value."""
    cols = audit_row['const_train_channels']
    if not isinstance(cols, str) or not cols:
        return np.nan, np.nan
    idx = [int(c[2:]) for c in cols.split(';')]
    tr, te = load_train(m), load_test(m)
    dep = (te[:, idx] != tr[0, idx]).any(axis=1)
    unk = p['test_unknown_mask'].astype(bool)
    frac_unknown_with_dep = float(dep[unk].mean()) if unk.any() else np.nan
    frac_dep_unknown = float(unk[dep].mean()) if dep.any() else np.nan
    return frac_unknown_with_dep, frac_dep_unknown


def main():
    audit = pd.read_csv(RESULTS / 'dataset_audit.csv').set_index('machine')
    mrows, erows, crows, rrows = [], [], [], []
    pooled = {c: {'alarm': [], 'score': [], 'y': []} for c in CHANNELS}
    for mi, m in enumerate(machine_ids()):
        p = load_pred(m)
        summ = json.loads((PER_MACHINE / f'{m}_nsad.json').read_text())
        y = load_labels(m)
        ev = label_events(y)
        alarms, scores = channels(p)
        for c in CHANNELS:
            r = dict(machine=m, group=group_of(m), channel=c, K=summ['K_eff'])
            r.update(channel_metrics(alarms[c], scores[c], y, ev))
            mrows.append(r)
            pooled[c]['alarm'].append(alarms[c])
            pooled[c]['score'].append(scores[c])
            pooled[c]['y'].append(y)
        det = {c: event_detection(alarms[c], ev) for c in CHANNELS}
        for i, (s, e) in enumerate(ev):
            r = dict(machine=m, event_index=i, start=s, end=e, length=e - s,
                     prev_gap=(s - ev[i - 1][1]) if i else s)
            for c in CHANNELS:
                r[f'{c}_detected'] = det[c][i]['detected']
                r[f'{c}_delay'] = det[c][i]['delay']
            a, b = r['A_binary_detected'], r['B_unknown_detected']
            r['complementarity'] = ('both' if a and b else 'binary_only' if a
                                    else 'unknown_only' if b else 'neither')
            r['margin_median_in_event'] = float(np.median(
                p['test_severity_margin'][s:e]))
            r['score_median_in_event'] = float(np.median(p['test_score'][s:e]))
            erows.append(r)
        # frame-level complementarity
        A, B = alarms['A_binary'], alarms['B_unknown']
        yb = y.astype(bool)
        for lab, sel in (('anomaly_frames', yb), ('normal_frames', ~yb)):
            n = int(sel.sum())
            crows.append(dict(
                machine=m, level='frame', subset=lab, n=n,
                both=int((A & B & sel).sum()),
                binary_only=int((A & ~B & sel).sum()),
                unknown_only=int((~A & B & sel).sum()),
                neither=int((~A & ~B & sel).sum())))
        ec = pd.Series([r['complementarity'] for r in erows if r['machine'] == m])
        crows.append(dict(machine=m, level='event', subset='events', n=len(ev),
                          both=int((ec == 'both').sum()),
                          binary_only=int((ec == 'binary_only').sum()),
                          unknown_only=int((ec == 'unknown_only').sum()),
                          neither=int((ec == 'neither').sum())))
        rr = regime_stats(m, p, y, summ, audit.loc[m])
        rr['frac_unknown_frames_with_const_channel_departure'], \
            rr['frac_const_departure_frames_unknown'] = \
            const_channel_attribution(m, p, audit.loc[m])
        rrows.append(rr)
        print(m, 'done', flush=True)

    md = pd.DataFrame(mrows)
    md.to_csv(RESULTS / 'machine_metrics.csv', index=False)
    pd.DataFrame(erows).to_csv(RESULTS / 'event_metrics.csv', index=False)
    pd.DataFrame(crows).to_csv(RESULTS / 'channel_complementarity.csv', index=False)
    pd.DataFrame(rrows).to_csv(RESULTS / 'regime_statistics.csv', index=False)

    # aggregates: macro / median / IQR / worst + micro
    keys = ['precision', 'recall', 'f1', 'mcc', 'auroc', 'auprc',
            'fa_per_10k_normal', 'event_detection_rate', 'delay_median',
            'fa_episodes_per_10k_normal', 'pa_f1_reference_only']
    summary = {}
    for c in CHANNELS:
        sub = md[md.channel == c]
        agg = {}
        for k in keys:
            v = sub[k].astype(float)
            agg[k] = dict(macro_mean=float(v.mean()), median=float(v.median()),
                          q25=float(v.quantile(.25)), q75=float(v.quantile(.75)),
                          min=float(v.min()), max=float(v.max()),
                          worst_machine=(sub.loc[v.idxmin(), 'machine']
                                         if k not in ('fa_per_10k_normal',
                                                      'fa_episodes_per_10k_normal',
                                                      'delay_median')
                                         else sub.loc[v.idxmax(), 'machine'])
                          if v.notna().any() else None)
        from tests.smd.metrics import confusion, prf_mcc, ranking
        al = np.concatenate(pooled[c]['alarm'])
        yy = np.concatenate(pooled[c]['y'])
        micro = prf_mcc(confusion(al, yy))
        if pooled[c]['score'][0] is not None:
            micro.update(ranking(np.concatenate(pooled[c]['score']), yy))
        micro['events_detected'] = int(sub.events_detected.sum())
        micro['n_events'] = int(sub.n_events.sum())
        agg['micro'] = micro
        summary[c] = agg
    (RESULTS / 'e1_e2_summary.json').write_text(json.dumps(summary, indent=1))

    # computational profile from run logs
    prof = []
    for m in machine_ids():
        f = LOGS / f'{m}_nsad.log'
        try:
            prof.append(json.loads(f.read_text()))
        except Exception:
            prof.append(dict(machine=m, status='missing or error (see log)'))
    pd.DataFrame(prof).to_csv(RESULTS / 'computational_profile.csv', index=False)
    print(json.dumps({c: summary[c]['micro'] for c in CHANNELS}, indent=1))


if __name__ == '__main__':
    main()
