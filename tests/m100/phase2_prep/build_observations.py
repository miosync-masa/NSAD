"""Phase 2 prep §4.1 — Rack-30 job-conditioned observation dataset + basic Rack-30 audit.

Outputs
-------
cache (gitignored, large):
* ``cache/rack30_obs.parquet``      one row per (node, 15-min window) on the full grid
                                    2020-03-09 .. 2022-09-28 (absent rows kept as ``row_absent``);
* ``cache/rack30_job_window_long.parquet``  one row per (node, window, PM100 job);
* ``cache/rack30_jobs.parquet``     one row per (PM100 job, rack-30 node) pair.
results (committed, small):
* ``column_dictionary.csv``          every column of the three tables, with availability class
                                    (a) ``online_safe`` / (b) ``post_job_only_FORBIDDEN_online``;
* ``rack30_node_audit.csv``          per-node span, missing rows, labels, power-state occupancy,
                                    power-off-like counts;
* ``rack30_monthly_audit.csv``       the same per month (rack-level sums);
* ``obs_summary.json``               coverage boundaries and headline counts.

No model is fitted; nothing here uses labels to set a parameter.
Run: ``PYTHONPATH=. python -m tests.m100.phase2_prep.build_observations``
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from tests.m100.phase2_prep.common import (CACHE, FAN_OFF_RPM, HIGH_W, IDLE_W, KEY_FEATURES, PM100_FILE,
                                           PM100_META, RAW_JT_JULY, RES, WIN, WIN_S, coverage_class,
                                           load_node_features, load_pm100_all_times, node_files, nodes_hash,
                                           parse_cores_on_node, pm100_coverage, s_to_ts, ts_to_s,
                                           window_overlaps)

LABEL = {0: 'OK', 1: 'WARNING', 2: 'CRITICAL', 3: 'UNKNOWN'}


# --------------------------------------------------------------------------- jobs
def rack30_jobs(rack_nodes: list[int]) -> pd.DataFrame:
    """(job, rack-30 node) pairs with job metadata as published. No allocation is inferred."""
    t = pq.read_table(PM100_FILE, columns=PM100_META)
    flat = pc.list_flatten(t['nodes'])
    parent = pc.list_parent_indices(t['nodes'])
    hit = pc.is_in(flat, value_set=__import__('pyarrow').array(rack_nodes, type=flat.type))
    rows = np.unique(np.asarray(parent)[np.asarray(hit)])
    J = t.take(rows).to_pandas()
    J['nodes_list'] = J['nodes'].map(lambda a: [int(v) for v in a])
    J['allocated_nodes_hash'] = J['nodes_list'].map(nodes_hash)
    J['n_rack30_nodes_with_file'] = J['nodes_list'].map(lambda a: sum(n in set(rack_nodes) for n in a))
    for col, out in (('node_power_consumption', 'job_mean_node_power_per_node'),
                     ('cpu_power_consumption', 'job_mean_cpu_power_per_node'),
                     ('mem_power_consumption', 'job_mean_mem_power_per_node')):
        J[out] = [float(np.mean(a)) / nn if len(a) else np.nan for a, nn in zip(J[col], J['num_nodes_alloc'])]
        J[out.replace('job_mean', 'job_n_samples').replace('_per_node', '')] = J[col].map(len)
    J = J.drop(columns=['node_power_consumption', 'cpu_power_consumption', 'mem_power_consumption'])
    P = J.explode('nodes_list').rename(columns={'nodes_list': 'node_id'})
    P['node_id'] = P['node_id'].astype(int)
    P = P[P['node_id'].isin(rack_nodes)].copy()
    P['cores_alloc_on_node'] = [parse_cores_on_node(s, n) for s, n in zip(P['cores_allocated'], P['node_id'])]
    P = P.drop(columns=['nodes', 'cores_allocated'])
    P['job_power_exact_per_node'] = P['num_nodes_alloc'] == 1
    return P.reset_index(drop=True)


def long_table(P: pd.DataFrame) -> pd.DataFrame:
    st, en = ts_to_s(P['start_time']), ts_to_s(P['end_time'])
    idx, wst, ov = window_overlaps(st, en)
    L = pd.DataFrame({'node_id': P['node_id'].values[idx], 'window_start': s_to_ts(wst.astype(np.int64)),
                      'job_id': P['job_id'].values[idx]})
    tau = wst + WIN_S
    L['overlap_s'] = ov
    L['job_overlap_fraction'] = ov / WIN_S
    L['job_elapsed_at_window_end_s'] = tau - st[idx]
    L['job_started_in_window'] = (st[idx] >= wst) & (st[idx] < tau)
    L['job_ended_in_window'] = (en[idx] >= wst) & (en[idx] < tau)        # known at tau
    L['job_ended_by_window_end'] = en[idx] <= tau                          # known at tau
    L['job_running_at_window_end'] = (st[idx] <= tau) & (en[idx] > tau)
    keep = ['start_time', 'submit_time', 'time_limit', 'num_nodes_req', 'num_nodes_alloc', 'allocated_nodes_hash',
            'n_rack30_nodes_with_file', 'num_cores_req', 'num_cores_alloc', 'cores_alloc_on_node', 'num_gpus_req',
            'num_gpus_alloc', 'mem_req', 'mem_alloc', 'partition', 'qos', 'shared',
            'end_time', 'run_time', 'job_state', 'job_mean_node_power_per_node', 'job_mean_cpu_power_per_node',
            'job_mean_mem_power_per_node', 'job_power_exact_per_node']
    for k in keep:
        L[k] = P[k].iloc[idx].reset_index(drop=True)   # keeps tz-aware dtypes
    L = L.rename(columns={'start_time': 'job_start', 'end_time': 'job_end', 'run_time': 'job_run_time_s',
                          'job_state': 'job_final_state', 'submit_time': 'job_submit',
                          'time_limit': 'time_limit_min'})
    # job end "as known at window end": the end time if it has already happened, else NaT
    L['job_end_if_known_at_window_end'] = L['job_end'].where(L['job_ended_by_window_end'])
    return L.sort_values(['node_id', 'window_start', 'job_start']).reset_index(drop=True)


def window_summary(L: pd.DataFrame) -> pd.DataFrame:
    L = L.assign(_ovpos=(L['overlap_s'] > 0).astype(int))
    g = L.groupby(['node_id', 'window_start'])
    S = pd.DataFrame({'n_jobs_listed': g.size(),
                      'n_jobs_overlapping': g['_ovpos'].sum(),
                      'max_job_overlap_fraction': g['job_overlap_fraction'].max(),
                      'sum_job_overlap_fraction': g['job_overlap_fraction'].sum().clip(upper=1.0),
                      'any_job_start_in_window': g['job_started_in_window'].any(),
                      'any_job_end_in_window': g['job_ended_in_window'].any(),
                      'any_job_running_at_window_end': g['job_running_at_window_end'].any()})
    dom = L.loc[L.groupby(['node_id', 'window_start'])['job_overlap_fraction'].idxmax()].set_index(['node_id', 'window_start'])
    dcols = {'job_id': 'dom_job_id', 'job_start': 'dom_job_start', 'job_elapsed_at_window_end_s': 'dom_job_elapsed_at_window_end_s',
             'num_nodes_alloc': 'dom_num_nodes_alloc', 'allocated_nodes_hash': 'dom_allocated_nodes_hash',
             'n_rack30_nodes_with_file': 'dom_n_rack30_nodes_with_file', 'cores_alloc_on_node': 'dom_cores_alloc_on_node',
             'num_cores_alloc': 'dom_num_cores_alloc', 'num_gpus_alloc': 'dom_num_gpus_alloc', 'num_gpus_req': 'dom_num_gpus_req',
             'mem_req': 'dom_mem_req', 'mem_alloc': 'dom_mem_alloc', 'time_limit_min': 'dom_time_limit_min',
             'qos': 'dom_qos', 'partition': 'dom_partition',
             'job_end': 'dom_job_end', 'job_run_time_s': 'dom_job_run_time_s', 'job_final_state': 'dom_job_final_state',
             'job_mean_node_power_per_node': 'dom_job_mean_node_power_per_node',
             'job_end_if_known_at_window_end': 'dom_job_end_if_known_at_window_end'}
    S = S.join(dom[list(dcols)].rename(columns=dcols))
    return S.reset_index()


def raw_july_overlap(rack_nodes, pm100_ids: set) -> pd.DataFrame:
    """July-2020 cross-check with the raw M100 job_table (includes non-exclusive jobs)."""
    j = pd.read_parquet(RAW_JT_JULY, columns=['job_id', 'nodes', 'start_time', 'end_time'])
    j = j[j['start_time'].notna() & j['end_time'].notna() & (j['end_time'] >= j['start_time'])]
    j['nl'] = j['nodes'].map(lambda s: [int(v) for v in str(s).strip('[]').split(',') if v.strip().isdigit()])
    e = j.explode('nl').dropna(subset=['nl'])
    e['nl'] = e['nl'].astype(int)
    e = e[e['nl'].isin(rack_nodes)].reset_index(drop=True)
    e['in_pm100'] = e['job_id'].astype('int64').isin(pm100_ids)
    idx, wst, ov = window_overlaps(ts_to_s(e['start_time']), ts_to_s(e['end_time']))
    D = pd.DataFrame({'node_id': e['nl'].values[idx], 'window_start': s_to_ts(wst.astype(np.int64)),
                      'ov': ov / WIN_S, 'in_pm100': e['in_pm100'].values[idx]})
    D['ov_non'] = np.where(D['in_pm100'], 0.0, D['ov'])
    R = D.groupby(['node_id', 'window_start']).agg(rawjt_overlap_fraction=('ov', 'sum'),
                                                    rawjt_nonpm100_overlap_fraction=('ov_non', 'sum'))
    return R.clip(upper=1.0).reset_index()


# --------------------------------------------------------------------------- main
def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    files = node_files()
    rack_nodes = list(files)
    allj = load_pm100_all_times()
    cov = pm100_coverage(allj)
    print('PM100 coverage', {k: str(v) for k, v in cov.items() if k != 'start_gaps'}, 'gaps', len(cov['start_gaps']))

    P = rack30_jobs(rack_nodes)
    P.to_parquet(CACHE / 'rack30_jobs.parquet', index=False)
    L = long_table(P)
    L.to_parquet(CACHE / 'rack30_job_window_long.parquet', index=False)
    S = window_summary(L)
    print('jobs', P['job_id'].nunique(), 'job-node pairs', len(P), 'long rows', len(L))

    # ---- node features on the full grid
    feats = {n: load_node_features(n) for n in rack_nodes}
    t0 = min(f['window_start'].min() for f in feats.values())
    t1 = max(f['window_start'].max() for f in feats.values())
    grid = pd.date_range(t0, t1, freq=WIN, tz='UTC')
    parts = []
    for n, f in feats.items():
        assert f['window_start'].is_unique
        g = f.set_index('window_start').reindex(grid)
        g.index.name = 'window_start'
        g = g.reset_index()
        g.insert(0, 'node_id', np.int16(n))
        g['row_present'] = g['window_start'].isin(f['window_start'])
        parts.append(g)
    O = pd.concat(parts, ignore_index=True)
    O['window_end'] = O['window_start'] + WIN
    O['all_features_nan'] = O['all_features_nan'].fillna(True).astype(bool)
    # missingness
    O['row_state'] = np.select(
        [~O['row_present'], O['all_features_nan'], O[KEY_FEATURES].isna().any(axis=1)],
        ['row_absent', 'all_features_nan', 'key_feature_nan'], 'complete')
    O['label_state'] = np.where(~O['row_present'], 'row_absent',
                                O['nagios_value'].map(LABEL).fillna('NA').astype(str))
    # ---- job info coverage + summary join
    O['job_info_coverage'] = coverage_class(O['window_start'], cov).values
    O = O.merge(S, on=['node_id', 'window_start'], how='left')
    inside = O['job_info_coverage'] != 'job_info_unavailable'
    for k in ('n_jobs_listed', 'n_jobs_overlapping'):
        O[k] = O[k].where(~inside | O[k].notna(), 0).astype('Int16')
    for k in ('max_job_overlap_fraction', 'sum_job_overlap_fraction'):
        O[k] = O[k].where(~inside | O[k].notna(), 0.0)
    for k in ('any_job_start_in_window', 'any_job_end_in_window', 'any_job_running_at_window_end'):
        O[k] = O[k].astype('boolean').where(~inside | O[k].notna(), False)
    # ---- online-safe: time since the last PM100 job end / start on this node, at window end
    tau_s = ts_to_s(O['window_end'])
    O['time_since_last_job_end_s'] = np.nan
    O['time_since_last_job_start_s'] = np.nan
    for n in rack_nodes:
        m = (O['node_id'] == n).values
        for col, src in (('time_since_last_job_end_s', 'end_time'), ('time_since_last_job_start_s', 'start_time')):
            E = np.sort(ts_to_s(P.loc[P['node_id'] == n, src]))
            k = np.searchsorted(E, tau_s[m], side='right') - 1
            v = np.where(k >= 0, tau_s[m] - E[np.clip(k, 0, None)], np.nan)
            O.loc[m, col] = v
    for col in ('time_since_last_job_end_s', 'time_since_last_job_start_s'):
        O.loc[~inside, col] = np.nan
    # ---- July 2020 raw job-table cross-check
    R = raw_july_overlap(rack_nodes, set(P['job_id'].astype('int64')))
    O = O.merge(R, on=['node_id', 'window_start'], how='left')
    jul = (O['window_start'] >= pd.Timestamp('2020-07-01', tz='UTC')) & (O['window_start'] < pd.Timestamp('2020-07-31', tz='UTC'))
    for k in ('rawjt_overlap_fraction', 'rawjt_nonpm100_overlap_fraction'):
        O[k] = O[k].where(~jul | O[k].notna(), 0.0)
        O.loc[~jul, k] = np.nan
    # ---- power level (physical, declared thresholds)
    O['power_level'] = np.select([O['total_power_avg'].isna(), O['total_power_avg'] < IDLE_W,
                                  O['total_power_avg'] <= HIGH_W], ['nan', 'idle_lt440W', 'mid_440_1000W'], 'high_gt1000W')
    O['power_off_like'] = (O['n_fans_min_valid'] == 8) & (O['n_fans_min_below_100'] == 8)
    O['any_fan_below_100'] = O['n_fans_min_below_100'] > 0
    O = O.sort_values(['node_id', 'window_start']).reset_index(drop=True)
    O.to_parquet(CACHE / 'rack30_obs.parquet', index=False)
    print('obs rows', len(O), 'cols', O.shape[1])

    # ---- column dictionary
    write_column_dictionary(O, L, P)
    # ---- audit
    audit(O, cov, P, L)


# --------------------------------------------------------------------------- dictionary
ONLINE, FORBID, ID = 'a_online_safe', 'b_post_job_only_FORBIDDEN_online', 'identifier'


def _cls(col: str) -> tuple[str, str, str]:
    """(availability class, role, description)."""
    post = {'job_end': 'job end time (known only after the job ends)',
            'dom_job_end': 'end time of the dominant job (known only after it ends)',
            'job_run_time_s': 'total job duration end-start (known only after the job ends)',
            'dom_job_run_time_s': 'total duration of dominant job (post-job)',
            'run_time': 'total job duration (post-job)', 'end_time': 'job end time (post-job)',
            'job_final_state': 'final Slurm state (COMPLETED/FAILED/...) (post-job)', 'job_state': 'final Slurm state (post-job)',
            'dom_job_final_state': 'final Slurm state of dominant job (post-job)',
            'job_mean_node_power_per_node': 'PM100 node power series mean / num_nodes_alloc, W (full-job average; post-job; exact per node only for single-node jobs)',
            'job_mean_cpu_power_per_node': 'PM100 CPU power series mean / num_nodes_alloc, W (post-job)',
            'job_mean_mem_power_per_node': 'PM100 memory power series mean / num_nodes_alloc, W (post-job)',
            'dom_job_mean_node_power_per_node': 'full-job average per-node PM100 power of dominant job (post-job)',
            'job_n_samples_node_power': 'length of PM100 node power list (reveals duration; post-job)',
            'job_n_samples_cpu_power': 'length of PM100 cpu power list (post-job)',
            'job_n_samples_mem_power': 'length of PM100 mem power list (post-job)',
            'job_power_exact_per_node': 'num_nodes_alloc == 1 (metadata; online-safe in itself, flags exactness of post-job power)'}
    if col in post:
        cls = ONLINE if col == 'job_power_exact_per_node' else FORBID
        return cls, 'job metadata', post[col]
    if col in ('node_id', 'window_start', 'job_id', 'dom_job_id'):
        return ID, 'key', {'node_id': 'anonymized node id (= PM100 id, verified Phase 0B)',
                           'window_start': 'start t of 15-min window [t, t+15min), UTC; row known at t+15min',
                           'job_id': 'PM100 job id', 'dom_job_id': 'job with the largest overlap in the window'}[col]
    if col == 'window_end':
        return ONLINE, 'key', 'decision time tau = window_start + 15 min'
    if col in ('nagios_value', 'label_state'):
        return ONLINE, 'LABEL (evaluation target; never a regime-selection input)', 'Nagios batchs::client::state: 0 OK, 2 CRITICAL, 3 UNKNOWN, NA no record; label_state adds row_absent'
    if col in ('row_present', 'all_features_nan', 'n_feature_cols_nan', 'row_state'):
        return ONLINE, 'missingness', 'row_absent / all_features_nan / key_feature_nan / complete (key = ' + ','.join(KEY_FEATURES) + ')'
    if col == 'job_info_coverage':
        return ONLINE, 'missingness (job info)', 'job_info_unavailable (outside PM100) / pm100_left_censored / pm100_start_gap / pm100_covered. job_info_unavailable is NOT idle'
    if col.startswith('rawjt_'):
        return ONLINE, 'job context (cross-check, July 2020 only)', 'overlap fraction with raw M100 job_table jobs (all / non-PM100 = non-exclusive); NaN outside 2020-07-01..07-30'
    if col.startswith('time_since_last_job'):
        return ONLINE, 'job context', 'seconds from the last PM100 job end/start on this node (<= window end) to window end; NaN outside PM100 coverage'
    if col in ('power_level', 'power_off_like', 'any_fan_below_100'):
        return ONLINE, 'physical state (declared thresholds)', f'power_level from total_power_avg (<{IDLE_W:.0f} / {IDLE_W:.0f}-{HIGH_W:.0f} / >{HIGH_W:.0f} W); power_off_like: all 8 fans window-min < {FAN_OFF_RPM:.0f} RPM'
    if col in ('n_jobs_listed', 'n_jobs_overlapping', 'max_job_overlap_fraction', 'sum_job_overlap_fraction',
               'any_job_start_in_window', 'any_job_end_in_window', 'any_job_running_at_window_end',
               'job_overlap_fraction', 'overlap_s', 'job_elapsed_at_window_end_s', 'dom_job_elapsed_at_window_end_s',
               'job_started_in_window', 'job_ended_in_window', 'job_ended_by_window_end', 'job_running_at_window_end',
               'job_end_if_known_at_window_end', 'dom_job_end_if_known_at_window_end'):
        return ONLINE, 'job context', 'computed from job start (and the job end only if it is <= window end)'
    if col.startswith('dom_') or col in ('job_start', 'start_time', 'job_submit', 'submit_time', 'time_limit_min', 'time_limit',
                                          'num_nodes_req', 'num_nodes_alloc', 'allocated_nodes_hash', 'n_rack30_nodes_with_file',
                                          'num_cores_req', 'num_cores_alloc', 'cores_alloc_on_node', 'num_gpus_req', 'num_gpus_alloc',
                                          'mem_req', 'mem_alloc', 'partition', 'qos', 'shared'):
        d = 'PM100 job metadata as published (known at job start). mem_* units NOT verified, no conversion; ' \
            'num_gpus_*/num_cores_*/mem_alloc are job totals; cores_alloc_on_node parsed from cores_allocated; ' \
            'per-node GPU allocation is NOT published'
        return ONLINE, 'job metadata', d
    if col in ('power_class',):
        return ONLINE, 'physical state', ''
    return ONLINE, 'IPMI observation (15-min aggregate of 20 s samples, known at window end)', ''


def _desc_obs(col: str) -> str:
    D = {'psu_input_power_avg': 'ps0_input_power_avg + ps1_input_power_avg, W (= PM100 node power definition, Phase 0B inference)',
         'cpu_power_avg': 'p0_power_avg + p1_power_avg, W', 'cpu_power_max': 'p0_power_max + p1_power_max, W (upper bound)',
         'mem_power_avg': 'p0_mem_power_avg + p1_mem_power_avg, W', 'io_power_avg': 'p0_io_power_avg + p1_io_power_avg, W',
         'cpu_coretemp_mean_avg': 'mean of the two per-socket core-temperature means, degC',
         'gpu_core_temp_mean_avg': 'mean of gpu{0,1,3,4}_core_temp_avg, degC', 'gpu_core_temp_max_max': 'max over GPUs of window max, degC',
         'gpu_mem_temp_mean_avg': 'mean of gpu{0,1,3,4}_mem_temp_avg, degC', 'dimm_temp_mean_avg': 'mean of 16 DIMM temp avgs, degC',
         'dimm_temp_max_max': 'max over DIMMs of window max, degC', 'fan_mean_avg': 'mean over 8 fans of window avg RPM',
         'fan_minfan_avg': 'min over 8 fans of window avg RPM', 'fan_maxfan_avg': 'max over 8 fans of window avg RPM',
         'fan_min_min': 'min over 8 fans of window min RPM', 'fan_max_min': 'max over 8 fans of window min RPM (power_off_like iff < 100)',
         'n_fans_min_below_100': 'number of fans with window min < 100 RPM', 'n_fans_min_valid': 'number of fans with a valid window min',
         'ambient_avg': 'node inlet temperature, degC'}
    if col in D:
        return D[col]
    import re
    m = re.match(r'p(\d)_coretemp_(mean_avg|mincore_avg|maxcore_avg|min_min|max_max)$', col)
    if m:
        return {'mean_avg': 'mean over available core sensors of window avg', 'mincore_avg': 'min over cores of window avg',
                'maxcore_avg': 'max over cores of window avg', 'min_min': 'min over cores of window min',
                'max_max': 'max over cores of window max'}[m.group(2)] + f' (socket {m.group(1)}; sensor sets differ between nodes), degC'
    if re.match(r'p\d_n_core_sensors', col):
        return 'number of core-temperature sensors present in this node file for this socket'
    return 'documented IPMI metric aggregate (see results/m100_phase0/feature_dictionary.csv)'


def write_column_dictionary(O, L, P):
    rows = []
    for table, df in (('cache/rack30_obs.parquet', O), ('cache/rack30_job_window_long.parquet', L),
                      ('cache/rack30_jobs.parquet', P)):
        for c in df.columns:
            cls, role, desc = _cls(c)
            if not desc:
                desc = _desc_obs(c)
            rows.append({'table': table, 'column': c, 'dtype': str(df[c].dtype), 'availability_class': cls,
                         'allowed_for_online_regime_selection': cls == ONLINE and not role.startswith('LABEL'),
                         'role': role, 'description': desc})
    pd.DataFrame(rows).to_csv(RES / 'column_dictionary.csv', index=False)


# --------------------------------------------------------------------------- audit
def audit(O, cov, P, L):
    rows = []
    for n, g in O.groupby('node_id'):
        pres = g[g['row_present']]
        v = pres['nagios_value']
        lab = v.notna().sum()
        tp = pres['total_power_avg']
        rows.append({'node_id': n, 'first_row': str(pres['window_start'].min()), 'last_row': str(pres['window_start'].max()),
                     'grid_windows': len(g), 'rows_present': len(pres), 'rows_absent': int((~g['row_present']).sum()),
                     'rows_all_features_nan': int(pres['all_features_nan'].sum()),
                     'rows_key_feature_nan': int((g['row_state'] == 'key_feature_nan').sum()),
                     'label_ok': int((v == 0).sum()), 'label_warning': int((v == 1).sum()), 'label_critical': int((v == 2).sum()),
                     'label_unknown': int((v == 3).sum()), 'label_na': int(v.isna().sum()),
                     'frac_anomalous_of_labelled': float(((v > 0).sum()) / max(lab, 1)),
                     'power_valid': int(tp.notna().sum()),
                     'frac_idle_lt440W': float((tp < IDLE_W).sum() / max(tp.notna().sum(), 1)),
                     'frac_mid_440_1000W': float(((tp >= IDLE_W) & (tp <= HIGH_W)).sum() / max(tp.notna().sum(), 1)),
                     'frac_high_gt1000W': float((tp > HIGH_W).sum() / max(tp.notna().sum(), 1)),
                     'power_off_like_windows': int(pres['power_off_like'].sum()),
                     'any_fan_below_100_windows': int(pres['any_fan_below_100'].sum()),
                     'n_core_sensors_p0': int(pres['p0_n_core_sensors'].dropna().iloc[0]) if pres['p0_n_core_sensors'].notna().any() else -1,
                     'n_core_sensors_p1': int(pres['p1_n_core_sensors'].dropna().iloc[0]) if pres['p1_n_core_sensors'].notna().any() else -1,
                     'pm100_jobs': int((P['node_id'] == n).sum()),
                     'pm100_node_hours': float(L.loc[L['node_id'] == n, 'overlap_s'].sum() / 3600)})
    A = pd.DataFrame(rows)
    A.to_csv(RES / 'rack30_node_audit.csv', index=False)
    O2 = O[O['row_present']].copy()
    O2['month'] = O2['window_start'].dt.strftime('%Y-%m')
    M = O2.groupby('month').agg(rows=('node_id', 'size'), all_nan=('all_features_nan', 'sum'),
                                label_ok=('nagios_value', lambda s: int((s == 0).sum())),
                                label_critical=('nagios_value', lambda s: int((s == 2).sum())),
                                label_unknown=('nagios_value', lambda s: int((s == 3).sum())),
                                label_na=('nagios_value', lambda s: int(s.isna().sum())),
                                idle=('power_level', lambda s: int((s == 'idle_lt440W').sum())),
                                mid=('power_level', lambda s: int((s == 'mid_440_1000W').sum())),
                                high=('power_level', lambda s: int((s == 'high_gt1000W').sum())),
                                power_off_like=('power_off_like', 'sum'))
    absent = O[~O['row_present']].assign(month=lambda d: d['window_start'].dt.strftime('%Y-%m')).groupby('month').size()
    M['rows_absent'] = absent.reindex(M.index).fillna(0).astype(int)
    M.to_csv(RES / 'rack30_monthly_audit.csv')
    # ---- obs summary
    ins = O[O['job_info_coverage'] != 'job_info_unavailable']
    cov_ok = O[O['job_info_coverage'] == 'pm100_covered']
    pres_cov = cov_ok[cov_ok['row_state'] == 'complete']
    nojob = pres_cov[pres_cov['max_job_overlap_fraction'] == 0]
    jul = O[O['rawjt_overlap_fraction'].notna() & (O['row_state'] == 'complete')]
    s = {'grid': [str(O['window_start'].min()), str(O['window_start'].max())],
         'n_nodes': int(O['node_id'].nunique()), 'obs_rows': int(len(O)),
         'pm100_first_start': str(cov['first_start']), 'pm100_last_start': str(cov['last_start']),
         'pm100_max_run_time_h': cov['max_run_time'].total_seconds() / 3600,
         'pm100_left_censored_until': str(cov['censored_until']),
         'pm100_start_gaps_ge6h': [[str(a), str(b), round((b - a).total_seconds() / 3600, 1)] for a, b in cov['start_gaps']],
         'job_info_coverage_counts': O['job_info_coverage'].value_counts().to_dict(),
         'row_state_counts': O['row_state'].value_counts().to_dict(),
         'label_state_counts': O['label_state'].value_counts().to_dict(),
         'rack30_pm100_jobs': int(P['job_id'].nunique()), 'rack30_job_node_pairs': int(len(P)),
         'long_table_rows': int(len(L)),
         'long_rows_zero_overlap': int((L['overlap_s'] == 0).sum()),
         'windows_in_coverage_with_ge2_jobs': int((ins['n_jobs_overlapping'] >= 2).sum()),
         'windows_in_coverage_with_1_job': int((ins['n_jobs_overlapping'] == 1).sum()),
         'covered_complete_windows': int(len(pres_cov)),
         'covered_complete_no_pm100_job': int(len(nojob)),
         'covered_complete_no_pm100_job_power_level': nojob['power_level'].value_counts().to_dict(),
         'covered_complete_full_pm100_job_power_level': pres_cov[pres_cov['max_job_overlap_fraction'] >= 0.99]['power_level'].value_counts().to_dict(),
         'july2020_complete_windows': int(len(jul)),
         'july2020_no_pm100_job_windows': int((jul['max_job_overlap_fraction'] == 0).sum()),
         'july2020_no_pm100_job_but_raw_job_any': int(((jul['max_job_overlap_fraction'] == 0) & (jul['rawjt_overlap_fraction'] > 0)).sum()),
         'july2020_no_pm100_no_raw_job': int(((jul['max_job_overlap_fraction'] == 0) & (jul['rawjt_overlap_fraction'] == 0)).sum()),
         'july2020_no_job_at_all_power_level': jul[(jul['max_job_overlap_fraction'] == 0) & (jul['rawjt_overlap_fraction'] == 0)]['power_level'].value_counts().to_dict(),
         'july2020_nonpm100_raw_job_only_power_level': jul[(jul['max_job_overlap_fraction'] == 0) & (jul['rawjt_nonpm100_overlap_fraction'] > 0)]['power_level'].value_counts().to_dict(),
         }
    json.dump(s, open(RES / 'obs_summary.json', 'w'), indent=1, default=str)
    pd.set_option('display.width', 250)
    print(A.to_string())
    print(json.dumps(s, indent=1, default=str))


if __name__ == '__main__':
    main()
