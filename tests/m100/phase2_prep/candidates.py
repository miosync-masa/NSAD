"""Phase 2 prep §6 — high-resolution candidate periods for Rack 30 (listing + byte estimates only).

NOTHING IS DOWNLOADED. Candidates are selected by declared physical / metadata criteria from the
15-min Rack-30 audit (never by any detection result). For each candidate the needed raw IPMI and
Ganglia metrics, the UTC day range, the raw-parquet row-group days and an estimated byte volume
are given.

Byte model (inputs: results/m100_phase0b/raw_tar_metric_sizes_*.csv, raw_parquet_probe_*.json,
raw_rowgroup_pruning_*.json):
* one parquet member per metric-month for the whole system; node pruning is ineffective (Phase 0B);
* IPMI: row groups hold one "local day" [D-1 22:00 UTC, D 22:00 UTC) (observed for 20-07); bytes for
  one metric-day ~= metric-month bytes / (RG_DAYS_FRAC * days in month), RG_DAYS_FRAC = 26/31 (the
  only measured case: total_power 20-07 has row groups on 26 distinct days);
* Ganglia: the first row groups of ganglia cpu_user 20-07 each span many days, so day pruning is NOT
  established -> the whole metric-month is counted;
* metric-month sizes come from the nearest indexed month (20-07 for 2020-03..08, 20-10 for
  2020-09..2021-12, 22-07 for 2022). Months other than 20-07/20-10/22-07 are therefore estimates and
  each needs a tar-header index (Range reads, ~21 MB for 2020 tars, ~70 MB for 22-07) before use.

Outputs: results/m100_phase2_prep/high_res_candidates.csv, high_res_candidates_summary.json
Run: ``PYTHONPATH=. python -m tests.m100.phase2_prep.candidates``
"""

from __future__ import annotations

import collections
import json
import re

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from tests.m100.phase2_prep.common import CACHE, HIGH_W, P0B, RES, WIN, node_files

RG_DAYS_FRAC = 26 / 31
INDEXED = {'20-07': '7588815_20-07', '20-10': '7588815_20-10', '22-07': '7590565_22-07'}
INDEX_COST_MB = {'2020': 21, '2021': 40, '2022': 70}   # 2021: assumption (between measured 2020 and 2022)
FAN_RAMP_RPM = 4800.0     # fan_mean_avg >= 4800 RPM: ramp above the ~4530 RPM plateau (declared)
HIGH_RUN_H = 6.0
PAD = pd.Timedelta('2h')

IPMI_POWER = ['total_power', 'ps0_input_power', 'ps1_input_power', 'p0_power', 'p1_power', 'p0_mem_power', 'p1_mem_power']
IPMI_GPU = [f'gpu{g}_core_temp' for g in (0, 1, 3, 4)]
IPMI_FANS = [f'fan{m}_{k}' for m in range(4) for k in range(2)]
GANGLIA_UTIL = ['cpu_user', 'cpu_idle', 'load_one', 'mem_free', 'bytes_in', 'bytes_out']


def core_subset(min_per_socket=2):
    """Greedy set of p{s}_core{Y}_temp metrics giving every rack-30 node >= 2 sensors per socket."""
    have = {}
    for n, f in node_files().items():
        cols = pq.read_schema(f).names
        have[n] = {c[:-4] for c in cols if re.match(r'p\d_core\d+_temp_avg$', c)}
    chosen = []
    for s in (0, 1):
        need = {n: min_per_socket for n in have}
        cand = collections.Counter(c for v in have.values() for c in v if c.startswith(f'p{s}_'))
        while any(v > 0 for v in need.values()):
            best = max(cand, key=lambda c: (sum(1 for n in have if need[n] > 0 and c in have[n]), cand[c], c))
            chosen.append(best)
            for n in have:
                if best in have[n] and need[n] > 0:
                    need[n] -= 1
            del cand[best]
    return sorted(chosen)


def metric_sizes():
    out = {}
    for m, key in INDEXED.items():
        s = pd.read_csv(P0B / f'raw_tar_metric_sizes_{key}.csv')
        out[m] = {(r.plugin, r.metric): int(r.bytes) for r in s.itertuples()}
    return out


def ref_month(ym: str) -> str:
    if ym <= '20-08':
        return '20-07'
    if ym <= '21-12':
        return '20-10'
    return '22-07'


def rg_days(t0: pd.Timestamp, t1: pd.Timestamp):
    """Local days D whose row group [D-1 22:00, D 22:00) UTC intersects [t0, t1)."""
    a = (t0 + pd.Timedelta('2h')).floor('D')
    b = (t1 - pd.Timedelta('1us') + pd.Timedelta('2h')).floor('D')
    return list(pd.date_range(a, b, freq='D'))


def estimate(t0, t1, ipmi, ganglia, sizes):
    days = rg_days(t0, t1)
    ib, gb, months = 0.0, 0.0, set()
    for d in days:
        ym = d.strftime('%y-%m')
        months.add(ym)
        rm = ref_month(ym)
        for m in ipmi:
            b = sizes[rm].get(('ipmi_pub', m), np.nan)
            ib += b / (RG_DAYS_FRAC * d.days_in_month)
    for ym in sorted(months):
        for m in ganglia:
            gb += sizes[ref_month(ym)].get(('ganglia_pub', m), np.nan)
    basis = 'measured month index' if all(m in INDEXED for m in months) else 'nearest indexed month (estimate)'
    return days, sorted(months), ib, gb, basis


def runs(mask: pd.Series):
    """Maximal True runs on a regular 15-min series indexed by window_start -> list of (start, end_excl)."""
    m = mask.values.astype(bool)
    t = mask.index
    out = []
    i = 0
    while i < len(m):
        if m[i]:
            j = i
            while j + 1 < len(m) and m[j + 1] and t[j + 1] - t[j] == WIN:
                j += 1
            out.append((t[i], t[j] + WIN))
            i = j + 1
        else:
            i += 1
    return out


def union_episodes(per_node: list[tuple[int, pd.Timestamp, pd.Timestamp]], join_gap=pd.Timedelta(0)):
    ev = sorted(per_node, key=lambda x: x[1])
    groups = []
    for n, a, b in ev:
        if groups and a <= groups[-1]['end'] + join_gap:
            g = groups[-1]
            g['end'] = max(g['end'], b)
            g['nodes'].add(n)
            g['node_hours'] += (b - a).total_seconds() / 3600
        else:
            groups.append({'start': a, 'end': b, 'nodes': {n}, 'node_hours': (b - a).total_seconds() / 3600})
    return groups


def main():
    sizes = metric_sizes()
    cores = core_subset()
    O = pd.read_parquet(CACHE / 'rack30_obs.parquet',
                        columns=['node_id', 'window_start', 'row_state', 'total_power_avg', 'fan_mean_avg', 'ambient_avg',
                                 'power_off_like', 'job_info_coverage'])
    C = pd.read_csv(RES / 'cohorts_rack30.csv', parse_dates=['job_start', 'job_end'])
    pm0, pm1 = pd.Timestamp('2020-05-05', tz='UTC'), pd.Timestamp('2020-10-14', tz='UTC')
    in_pm = lambda a: pm0 <= a < pm1
    cands = []

    def add(cat, t0, t1, nodes, evidence, ipmi, ganglia):
        days, months, ib, gb, basis = estimate(t0, t1, ipmi, ganglia, sizes)
        cands.append({'category': cat, 'utc_start': t0, 'utc_end': t1, 'nodes': ' '.join(map(str, sorted(nodes))),
                      'n_nodes': len(nodes), 'in_pm100_period': in_pm(t0), 'evidence': evidence,
                      'rowgroup_local_days': f'{days[0].date()}..{days[-1].date()} ({len(days)} d)', 'n_rowgroup_days': len(days),
                      'months': ' '.join(months), 'ipmi_metrics': ' '.join(ipmi), 'ganglia_metrics': ' '.join(ganglia),
                      'n_ipmi_metrics': len(ipmi), 'n_ganglia_metrics': len(ganglia),
                      'est_ipmi_MB': round(ib / 1e6, 1), 'est_ganglia_MB': round(gb / 1e6, 1),
                      'est_total_MB': round((ib + gb) / 1e6, 1), 'size_basis': basis})

    # ---- A. same-job start / end (cohorts; physical availability criteria only)
    A = C[(C['n_rack30_nodes'] >= 4) & (C['co_running_h'] >= 1) & (C['common_obs_windows'] >= 4)
          & (C['start_d_totP_k+1_vs_k-1_n_nodes'] >= 0.75 * C['n_rack30_nodes'])
          & (C['end_d_totP_k+1_vs_k-1_n_nodes'] >= 0.75 * C['n_rack30_nodes'])]
    A = A.sort_values(['n_rack30_nodes', 'co_running_h'], ascending=[False, True]).head(6)
    for _, r in A.iterrows():
        add('same_job_start_end', r.job_start.floor('15min') - PAD, r.job_end.ceil('15min') + PAD, r.nodes.split(),
            f'PM100 job {r.job_id}: {r.n_rack30_nodes} rack-30 nodes (of {r.num_nodes_alloc}), {r.co_running_h:.1f} h, '
            f'{r.num_gpus_alloc} GPUs (job total); between-node range of start step dP {r["start_d_totP_k+1_vs_k-1_between_node_range"]:.0f} W, '
            f'dCPU-T {r["start_d_cpuT_k+1_vs_k-1_between_node_range"]:.1f} C; end step dCPU-T range '
            f'{r["end_d_cpuT_k+1_vs_k-1_between_node_range"]:.1f} C',
            IPMI_POWER + IPMI_GPU + cores + ['ambient'], GANGLIA_UTIL)
    # ---- B. sustained high load (per node runs > 1000 W for >= 6 h; rack-level union)
    per = []
    for n, g in O.groupby('node_id'):
        s = g.set_index('window_start')['total_power_avg'] > HIGH_W
        per += [(n, a, b) for a, b in runs(s) if (b - a) >= pd.Timedelta(hours=HIGH_RUN_H)]
    G = union_episodes(per)
    G = sorted(G, key=lambda g: -g['node_hours'])
    pick = [g for g in G if in_pm(g['start'])][:3] + [g for g in G if not in_pm(g['start'])][:2]
    for g in pick:
        add('sustained_high_load', g['start'] - PAD, g['end'] + PAD, g['nodes'],
            f"total_power_avg > {HIGH_W:.0f} W for >= {HIGH_RUN_H:.0f} h on {len(g['nodes'])} nodes, {g['node_hours']:.0f} node-h",
            IPMI_POWER + IPMI_GPU + cores + IPMI_FANS + ['ambient'], ['cpu_user', 'load_one'])
    hi_summary = {'n_node_runs_ge6h': len(per), 'n_rack_episodes': len(G),
                  'rack_episodes_in_pm100': sum(in_pm(g['start']) for g in G)}
    # ---- C. cooling-state changes (fan ramp above plateau)
    per = []
    for n, g in O.groupby('node_id'):
        s = g.set_index('window_start')['fan_mean_avg'] >= FAN_RAMP_RPM
        per += [(n, a, b) for a, b in runs(s) if (b - a) >= pd.Timedelta(hours=1)]
    G = sorted(union_episodes(per), key=lambda g: -g['node_hours'])
    pick = [g for g in G if in_pm(g['start'])][:3] + [g for g in G if not in_pm(g['start'])][:2]
    Oi = O.set_index('window_start').sort_index()
    for g in pick:
        sl = Oi.loc[g['start']:g['end'] - WIN]
        sl = sl[sl['node_id'].isin(g['nodes'])]
        add('cooling_state_change', g['start'] - PAD, g['end'] + PAD, g['nodes'],
            f"fan_mean_avg >= {FAN_RAMP_RPM:.0f} RPM (plateau ~4530) for >= 1 h on {len(g['nodes'])} nodes, {g['node_hours']:.0f} node-h; "
            f"median total_power {sl['total_power_avg'].median():.0f} W, median inlet {sl['ambient_avg'].median():.1f} C",
            IPMI_FANS + ['ambient', 'pcie', 'total_power', 'ps0_input_power', 'ps1_input_power', 'p0_power', 'p1_power'] + IPMI_GPU + cores,
            ['cpu_user', 'load_one'])
    fan_summary = {'n_node_runs_ge1h': len(per), 'n_rack_episodes': len(G), 'rack_episodes_in_pm100': sum(in_pm(g['start']) for g in G)}
    # ---- D. between-node response differences (balanced CPU power, different thermal residual)
    D = C[(C['common_obs_windows'] >= 8) & (C['loadbal_cpuP_cv_median'] <= 0.05) & C['resid_node_mean_range_degC'].notna()]
    D = D.sort_values('resid_node_mean_range_degC', ascending=False).head(5)
    for r in D.itertuples():
        add('between_node_response', r.job_start.floor('15min') - PAD, r.job_end.ceil('15min') + PAD, r.nodes.split(),
            f'PM100 job {r.job_id}: {r.n_rack30_nodes} nodes, CPU-power CV {r.loadbal_cpuP_cv_median:.3f} (balanced), '
            f'node-mean residual range {r.resid_node_mean_range_degC:.1f} C (raw cpuT range {r.raw_cpuT_node_mean_range_degC:.1f} C), '
            f'inlet range {r.inletT_between_node_range_median:.1f} C',
            IPMI_POWER + IPMI_GPU + cores + ['ambient', 'pcie'] + IPMI_FANS, GANGLIA_UTIL)
    # ---- E. power-off and recovery
    per = []
    for n, g in O.groupby('node_id'):
        s = g.set_index('window_start')['power_off_like'].fillna(False)
        per += [(n, a, b) for a, b in runs(s)]
    G = union_episodes(per, join_gap=pd.Timedelta('1h'))
    wide = sorted([g for g in G if len(g['nodes']) >= 10], key=lambda g: g['start'])
    local = sorted([g for g in G if len(g['nodes']) <= 2], key=lambda g: -g['node_hours'])
    pick = ([g for g in wide if in_pm(g['start'])][:1] + [g for g in wide if not in_pm(g['start'])][:1]
            + [g for g in local if in_pm(g['start'])][:2] + [g for g in local if not in_pm(g['start'])][:2])
    for g in pick:
        add('power_off_recovery', g['start'] - PAD, g['end'] + pd.Timedelta('4h'), g['nodes'],
            f"all 8 fans window-min < 100 RPM on {len(g['nodes'])} node(s), {g['node_hours']:.1f} node-h "
            f"({'rack-wide' if len(g['nodes']) >= 10 else 'node-local'})",
            IPMI_FANS + ['total_power', 'ps0_input_power', 'ps1_input_power', 'ps0_output_volta', 'ps1_output_volta',
                         'ambient', 'p0_vdd_temp', 'p1_vdd_temp', 'p0_power', 'p1_power'] + IPMI_GPU,
            ['boottime', 'load_one', 'cpu_idle'])
    off_summary = {'n_node_episodes': len(per), 'n_grouped_episodes': len(G), 'rack_wide_ge10_nodes': len(wide),
                   'node_local_le2_nodes': len(local)}
    # ---- clock-sync pilot (plan only): 7 local days with many rack-30 job starts, inside one indexed month (20-07)
    add('clock_sync_pilot', pd.Timestamp('2020-07-06 22:00', tz='UTC'), pd.Timestamp('2020-07-13 22:00', tz='UTC'),
        list(node_files()), 'report §5.3 plan: cross-correlate IPMI power steps with Ganglia cpu/load steps at PM100 job starts',
        ['total_power', 'p0_power', 'p1_power', 'ps0_input_power', 'ps1_input_power'], ['cpu_user', 'cpu_idle', 'load_one'])

    X = pd.DataFrame(cands)
    X.insert(0, 'candidate_id', [f'{c[:4]}_{i:02d}' for i, c in enumerate(X['category'])])
    X.to_csv(RES / 'high_res_candidates.csv', index=False)
    # combined (deduplicated) cost
    ipmi_keys, gang_keys = set(), set()
    for r in X.itertuples():
        for d in rg_days(r.utc_start, r.utc_end):
            for m in r.ipmi_metrics.split():
                ipmi_keys.add((m, d))
        for ym in r.months.split():
            for m in r.ganglia_metrics.split():
                gang_keys.add((m, ym))
    ib = sum(sizes[ref_month(d.strftime('%y-%m'))].get(('ipmi_pub', m), 0) / (RG_DAYS_FRAC * d.days_in_month) for m, d in ipmi_keys)
    gb = sum(sizes[ref_month(ym)].get(('ganglia_pub', m), 0) for m, ym in gang_keys)
    months = sorted({ym for r in X.itertuples() for ym in r.months.split()})
    idx_mb = sum(INDEX_COST_MB['20' + ym[:2]] for ym in months if ym not in INDEXED)
    summ = {'n_candidates': len(X), 'by_category': X['category'].value_counts().to_dict(),
            'cpu_core_temp_subset': cores, 'high_load': hi_summary, 'fan_ramp': fan_summary, 'power_off': off_summary,
            'combined_dedup_ipmi_GB': round(ib / 1e9, 3), 'combined_dedup_ganglia_GB': round(gb / 1e9, 3),
            'months_touched': months, 'months_needing_tar_index': [m for m in months if m not in INDEXED],
            'tar_index_cost_MB_est': idx_mb, 'assumptions': {'RG_DAYS_FRAC': RG_DAYS_FRAC, 'INDEX_COST_MB': INDEX_COST_MB,
                                                             'FAN_RAMP_RPM': FAN_RAMP_RPM, 'HIGH_RUN_H': HIGH_RUN_H}}
    json.dump(summ, open(RES / 'high_res_candidates_summary.json', 'w'), indent=1, default=str)
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 120)
    print(X[['candidate_id', 'utc_start', 'utc_end', 'n_nodes', 'months', 'n_rowgroup_days', 'est_ipmi_MB', 'est_ganglia_MB', 'est_total_MB', 'size_basis']].to_string())
    print(X[['candidate_id', 'nodes', 'evidence']].to_string())
    print(json.dumps(summ, indent=1, default=str))


if __name__ == '__main__':
    main()
