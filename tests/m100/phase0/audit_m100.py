"""M100 Phase 0 — structural audit of the rack-0 time-aggregated anomaly-detection files.

Writes results/m100_phase0/{feature_dictionary, feature_group_mapping, node_summary,
event_summary, missingness_summary, normal_candidate_segments, sensor_plausibility,
gap_summary, label_concurrency}.csv

No NSAD code is used; nothing is fitted. Thresholds that are heuristics (plausibility
bounds, normal-candidate buffer) are declared here and reported as such.

Usage::  python -m tests.m100.phase0.audit_m100
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from tests.m100.phase0.m100_data import (AGGS, NAGIOS_STATE, RESULTS, STEP, base_metric,
                                          classify, describe, ipmi_doc, load_node, node_files)

# --- declared heuristics -------------------------------------------------------------------
NORMAL_BUFFER = pd.Timedelta('6h')     # distance from any label>0, NaN label or missing row
NORMAL_MIN_LEN = pd.Timedelta('24h')   # minimum contiguous normal-candidate segment
PLAUSIBLE = {                          # physically implausible bounds on 15-min avg (heuristic)
    'temperature': (5.0, 110.0),
    'power': (0.0, 5000.0),
    'rotational speed': (1.0, 30000.0),    # 0 RPM on a powered node flagged
    'voltage': (1.0, 400.0),
    'current': (0.0, 500.0),
}
STUCK_ROWS = 96                        # identical avg for >= 24 h
MERGE_GAP = pd.Timedelta('1h')         # events closer than this form one episode


def rack_of(node: int):
    return node // 20 if node < 980 else None


def grid(df: pd.DataFrame) -> pd.DataFrame:
    """Reindex to the regular 15-min grid between first and last timestamp; adds 'present'."""
    t = df.set_index('timestamp')
    idx = pd.date_range(t.index.min(), t.index.max(), freq=STEP)
    g = t.reindex(idx)
    g['present'] = g.index.isin(t.index)
    return g


def runs(mask: np.ndarray):
    m = np.r_[False, mask, False].astype(int)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    doc = ipmi_doc()
    files = node_files()
    nodes = list(files)

    # ---------------------------------------------------------------- feature dictionary
    allcols, per_node_cols = {}, {}
    for n in nodes:
        cols = list(pd.read_parquet(files[n]).columns)
        per_node_cols[n] = set(cols)
        for c in cols:
            allcols.setdefault(c, []).append(n)
    fd = []
    for c, ns in sorted(allcols.items()):
        b, a = base_metric(c)
        if c == 'timestamp':
            fd.append(dict(column=c, base_metric=c, aggregation='', is_aggregate_statistic=False,
                           feature_group='Index', subsystem='', physical_quantity='time',
                           description='start of the 15-min window (UTC); resample origin start_day (step1.py)',
                           unit='UTC', n_nodes_present=len(ns)))
            continue
        if c == 'value':
            fd.append(dict(column=c, base_metric=c, aggregation='', is_aggregate_statistic=False,
                           feature_group='Label', subsystem='Nagios batchs::client::state',
                           physical_quantity='categorical state',
                           description='Nagios state of batchs::client::state, left-joined on timestamp (step2.py): '
                                       '0 OK, 1 WARNING, 2 CRITICAL, 3 UNKNOWN; NA = no Nagios record',
                           unit='', n_nodes_present=len(ns)))
            continue
        r = dict(column=c, base_metric=b, aggregation=a, is_aggregate_statistic=True,
                 aggregation_definition={'avg': 'sum/len of raw samples in window',
                                         'std': 'population std (np.std) of raw samples',
                                         'min': 'min of raw samples', 'max': 'max of raw samples'}[a],
                 n_nodes_present=len(ns))
        r.update(classify(b))
        r.update(describe(b, doc))
        r['unit_of_column'] = r['unit'] if a in ('avg', 'min', 'max', 'std') else ''
        fd.append(r)
    fd = pd.DataFrame(fd)
    fd.to_csv(RESULTS / 'feature_dictionary.csv', index=False)

    fm = (fd[fd.is_aggregate_statistic == True]                                     # noqa: E712
          .groupby('base_metric')
          .agg(feature_group=('feature_group', 'first'), subsystem=('subsystem', 'first'),
               physical_quantity=('physical_quantity', 'first'), unit=('unit', 'first'),
               taxonomy_basis=('taxonomy_basis', 'first'), description=('description', 'first'),
               n_columns=('column', 'count'), n_nodes_present=('n_nodes_present', 'max'))
          .reset_index())
    fm.to_csv(RESULTS / 'feature_group_mapping.csv', index=False)
    qty = fm.set_index('base_metric').physical_quantity.to_dict()

    # ---------------------------------------------------------------- per node
    G = {n: grid(load_node(n)) for n in nodes}
    tmin = min(g.index.min() for g in G.values())
    tmax = max(g.index.max() for g in G.values())
    full = pd.date_range(tmin, tmax, freq=STEP)
    lab = pd.DataFrame({n: G[n]['value'].reindex(full) for n in nodes})
    pres = pd.DataFrame({n: G[n]['present'].reindex(full).fillna(False).astype(bool) for n in nodes})

    nsum, evs, miss, segs, plaus, gaps = [], [], [], [], [], []
    for n in nodes:
        g = G[n]
        feats = [c for c in g.columns if c not in ('value', 'present')]
        avgc = [c for c in feats if c.endswith('_avg')]
        present = g.present.values
        v = g['value']
        anom = (v.fillna(0) > 0).values & present
        lab_na = v.isna().values & present
        feat_nan_any = g[feats].isna().any(axis=1).values & present
        feat_nan_all = g[feats].isna().all(axis=1).values & present

        # gaps (absent rows)
        gr = runs(~present)
        for s, e in gr:
            gaps.append(dict(node=n, start=g.index[s], end=g.index[e - 1] + STEP, rows=e - s,
                             hours=(e - s) * 0.25,
                             label_before=v.iloc[s - 1] if s > 0 else pd.NA,
                             label_after=v.iloc[e] if e < len(g) else pd.NA))

        # events: maximal runs of label in {2,3} (any >0) on the grid
        er = runs(anom)
        conc = (lab.fillna(0) > 0).sum(axis=1)
        for i, (s, e) in enumerate(er):
            seg = g.iloc[s:e]
            before = g.iloc[max(0, s - 96):s]
            st = seg['value'].dropna().astype(int)
            t0, t1 = g.index[s], g.index[e - 1] + STEP
            evs.append(dict(
                node=n, event_index=i, start=t0, end=t1, rows=e - s, duration_h=(e - s) * 0.25,
                states=','.join(f'{NAGIOS_STATE[k]}({k}):{c}' for k, c in st.value_counts().sort_index().items()),
                prev_row_absent=bool(s > 0 and not present[s - 1]),
                next_row_absent=bool(e < len(g) and not present[e]),
                prev_label_na=bool(s > 0 and lab_na[s - 1]),
                next_label_na=bool(e < len(g) and lab_na[e]),
                feature_rows_all_nan_frac=float(feat_nan_all[s:e].mean()),
                feature_rows_any_nan_frac=float(feat_nan_any[s:e].mean()),
                total_power_median_event=float(seg['total_power_avg'].median()) if 'total_power_avg' in seg else np.nan,
                total_power_median_24h_before=float(before['total_power_avg'].median()) if len(before) else np.nan,
                other_nodes_in_anomaly_median=float((conc.loc[t0:t1 - STEP] - 1).median()),
                other_nodes_in_anomaly_max=int((conc.loc[t0:t1 - STEP] - 1).max())))

        # missingness per metric
        for b in sorted({base_metric(c)[0] for c in feats}):
            cs = [f'{b}_{a}' for a in AGGS if f'{b}_{a}' in g]
            x = g.loc[present, f'{b}_avg'] if f'{b}_avg' in g else pd.Series(dtype=float)
            xs = x.dropna()
            stuck = max((e - s for s, e in runs((xs.diff() == 0).values)), default=0) + 1 if len(xs) else 0
            miss.append(dict(node=n, base_metric=b, n_present_rows=int(present.sum()),
                             nan_frac_avg=float(x.isna().mean()) if len(x) else 1.0,
                             nan_frac_any_agg=float(g.loc[present, cs].isna().any(axis=1).mean()),
                             nan_frac_in_anomaly=float(x[anom[present]].isna().mean()) if anom.any() else np.nan,
                             nan_frac_in_label_ok=float(x[(v.fillna(-1) == 0).values[present]].isna().mean()),
                             n_unique_avg=int(xs.nunique()),
                             constant=bool(xs.nunique() <= 1),
                             std_avg=float(xs.std()) if len(xs) > 1 else np.nan,
                             longest_identical_run_rows=int(stuck),
                             stuck_ge_24h=bool(stuck >= STUCK_ROWS)))
            q = qty.get(b)
            if q in PLAUSIBLE and len(xs):
                lo, hi = PLAUSIBLE[q]
                mn = g.loc[present, f'{b}_min'] if f'{b}_min' in g else xs
                mx = g.loc[present, f'{b}_max'] if f'{b}_max' in g else xs
                plaus.append(dict(node=n, base_metric=b, physical_quantity=q, lo=lo, hi=hi,
                                  frac_avg_below=float((xs < lo).mean()), frac_avg_above=float((xs > hi).mean()),
                                  frac_min_below=float((mn.dropna() < lo).mean()),
                                  frac_max_above=float((mx.dropna() > hi).mean()),
                                  frac_min_gt_max=float((mn > mx).mean()),
                                  avg_p01=float(xs.quantile(.001)), avg_p50=float(xs.median()),
                                  avg_p999=float(xs.quantile(.999))))
        miss.append(dict(node=n, base_metric='value (Nagios label)', n_present_rows=int(present.sum()),
                         nan_frac_avg=float(lab_na[present].mean())))

        # normal-candidate segments
        bad = ~present | anom | lab_na | feat_nan_any
        bad_idx = np.flatnonzero(bad)
        ok = (v.fillna(-1) == 0).values & present & ~feat_nan_any
        buf = int(NORMAL_BUFFER / STEP)
        if len(bad_idx):
            near = np.zeros(len(g), bool)
            for k in bad_idx:
                near[max(0, k - buf):k + buf + 1] = True
            ok &= ~near
        for s, e in runs(ok):
            if (e - s) * STEP >= NORMAL_MIN_LEN:
                segs.append(dict(node=n, start=g.index[s], end=g.index[e - 1] + STEP, rows=e - s,
                                 hours=(e - s) * 0.25,
                                 total_power_median=float(g['total_power_avg'].iloc[s:e].median())))
        nseg = [x for x in segs if x['node'] == n]

        vc = v[present].value_counts(dropna=False)
        dur = np.array([(e - s) * 0.25 for s, e in er])
        mrow = [x for x in miss if x['node'] == n and 'constant' in x]
        nsum.append(dict(
            node=n, rack=rack_of(n), position_in_rack=(n % 20) if n < 980 else None,
            source_file=str(files[n].relative_to(files[n].parents[2])),
            n_columns=len(per_node_cols[n]), n_base_metrics=len({base_metric(c)[0] for c in feats}),
            n_cpu_core_temp_sensors=len({base_metric(c)[0] for c in feats if '_core' in c and 'gpu' not in c}),
            first=g.index.min(), last=g.index.max() + STEP, span_days=(g.index.max() - g.index.min()) / pd.Timedelta('1D'),
            grid_rows=len(g), present_rows=int(present.sum()), coverage=float(present.mean()),
            n_gaps=len(gr), longest_gap_h=max((e - s for s, e in gr), default=0) * 0.25,
            total_gap_h=sum(e - s for s, e in gr) * 0.25,
            label_ok_0=int(vc.get(0, 0)), label_warning_1=int(vc.get(1, 0)), label_critical_2=int(vc.get(2, 0)),
            label_unknown_3=int(vc.get(3, 0)), label_na=int(lab_na.sum()),
            anomaly_frac_of_labeled=float(anom.sum() / max((~lab_na & present).sum(), 1)),
            n_events=len(er), event_median_h=float(np.median(dur)) if len(dur) else np.nan,
            event_max_h=float(dur.max()) if len(dur) else np.nan, event_total_h=float(dur.sum()),
            rows_any_feature_nan=int(feat_nan_any.sum()), rows_all_feature_nan=int(feat_nan_all.sum()),
            n_constant_metrics=sum(x['constant'] for x in mrow),
            n_stuck_ge_24h_metrics=sum(x['stuck_ge_24h'] for x in mrow),
            normal_candidate_segments=len(nseg), normal_candidate_h=sum(x['hours'] for x in nseg)))

    ev = pd.DataFrame(evs)
    # merged episodes: events of one node separated by <= MERGE_GAP (any rows in between)
    ep = []
    for n, s in ev.groupby('node'):
        cur = 0
        prev_end = None
        for i, r in s.sort_values('start').iterrows():
            if prev_end is not None and r.start - prev_end > MERGE_GAP:
                cur += 1
            ep.append((i, cur))
            prev_end = r.end
    ev['episode_id'] = pd.Series(dict(ep))
    epi = ev.groupby(['node', 'episode_id']).agg(start=('start', 'min'), end=('end', 'max'),
                                                  n_events=('event_index', 'count'),
                                                  labelled_h=('duration_h', 'sum')).reset_index()
    epi['span_h'] = (epi.end - epi.start) / pd.Timedelta('1h')
    epi.to_csv(RESULTS / 'episode_summary.csv', index=False)
    for r in nsum:
        e = epi[epi.node == r['node']]
        r.update(n_episodes_merged_1h=len(e), episode_span_median_h=float(e.span_h.median()) if len(e) else np.nan,
                 episode_span_max_h=float(e.span_h.max()) if len(e) else np.nan)
    pd.DataFrame(nsum).to_csv(RESULTS / 'node_summary.csv', index=False)
    ev.to_csv(RESULTS / 'event_summary.csv', index=False)
    pd.DataFrame(miss).to_csv(RESULTS / 'missingness_summary.csv', index=False)
    pd.DataFrame(segs).to_csv(RESULTS / 'normal_candidate_segments.csv', index=False)
    pd.DataFrame(plaus).to_csv(RESULTS / 'sensor_plausibility.csv', index=False)
    gp = pd.DataFrame(gaps)
    gp.to_csv(RESULTS / 'gap_summary.csv', index=False)

    # ---------------------------------------------------------------- system-wide structure
    rack = [n for n in nodes if n < 980]
    daily = pd.DataFrame({
        'nodes_present': pres[rack].sum(axis=1), 'nodes_label_na': (lab[rack].isna() & pres[rack]).sum(axis=1),
        'nodes_critical': (lab[rack] == 2).sum(axis=1), 'nodes_unknown': (lab[rack] == 3).sum(axis=1),
        'nodes_ok': (lab[rack] == 0).sum(axis=1)})
    daily.resample('1D').mean().to_csv(RESULTS / 'label_concurrency.csv')
    # common gaps / common NA-label periods (all rack nodes)
    common_absent = runs((~pres[rack]).all(axis=1).values)
    common_na = runs(((lab[rack].isna()) & pres[rack]).sum(axis=1).ge(len(rack) - 1).values)
    allanom = runs(((lab[rack].fillna(0) > 0).sum(axis=1) >= len(rack) - 2).values)

    def span(r):
        return [dict(start=str(full[s]), end=str(full[e - 1] + STEP), hours=(e - s) * 0.25) for s, e in r if e - s >= 4]
    ts_mod = all(((G[n].index.minute % 15 == 0) & (G[n].index.second == 0)).all() for n in nodes)
    summ = dict(nodes=nodes, rack0_nodes=rack, rack0_missing_ids=sorted(set(range(20)) - set(rack)),
                span=[str(tmin), str(tmax + STEP)], timestamps_on_15min_grid=bool(ts_mod),
                common_absent_periods=span(common_absent), common_label_na_periods=span(common_na),
                rack_wide_anomaly_periods=span(allanom),
                events_total=int(len(ev)), episodes_total_merged_1h=int(len(epi)),
                episode_span_h_quantiles=epi.span_h.quantile([.1, .25, .5, .75, .9, 1]).to_dict(),
                events_rackwide_share=float((ev.other_nodes_in_anomaly_median >= 12).mean()),
                events_isolated_share=float((ev.other_nodes_in_anomaly_median == 0).mean()), events_by_node=ev.groupby('node').size().to_dict(),
                event_duration_h_quantiles=ev.duration_h.quantile([.1, .25, .5, .75, .9, 1]).to_dict(),
                heuristics=dict(normal_buffer=str(NORMAL_BUFFER), normal_min_len=str(NORMAL_MIN_LEN),
                                plausible=PLAUSIBLE, stuck_rows=STUCK_ROWS))
    (RESULTS / 'audit_summary.json').write_text(json.dumps(summ, indent=1, default=str))
    print(json.dumps({k: v for k, v in summ.items() if k not in ('events_by_node',)}, indent=1, default=str)[:4000])


if __name__ == '__main__':
    main()
