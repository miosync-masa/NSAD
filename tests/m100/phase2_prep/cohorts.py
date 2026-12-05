"""Phase 2 prep §4.3 — same-job node cohorts on Rack 30 (descriptive only).

A cohort = the Rack-30 node files allocated to one PM100 job that ran on >= 2 of them.
Because PM100 jobs are exclusive, all cohort nodes run the job over the same interval
[start, end); the co-running time is the job run time (post-hoc quantity, descriptive only).

SAME JOB DOES NOT IMPLY EQUAL WORK PER NODE. Between-node power spread is therefore reported as
a separate load-balance indicator, and thermal differences are shown both raw and as a
descriptive residual after a per-cohort linear fit of CPU temperature on CPU power and inlet
temperature (ordinary least squares, one fixed form, no model selection, nothing is scored).

Outputs:
* results/m100_phase2_prep/cohorts_rack30.csv        one row per cohort
* results/m100_phase2_prep/cohorts_summary.json      distribution summaries
* cache/cohort_node_rack30.parquet                   one row per (cohort, node)
Run: ``PYTHONPATH=. python -m tests.m100.phase2_prep.cohorts``
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from tests.m100.phase2_prep.common import CACHE, RES, WIN

V = ['total_power_avg', 'psu_input_power_avg', 'cpu_power_avg', 'mem_power_avg', 'cpu_coretemp_mean_avg',
     'gpu_core_temp_mean_avg', 'dimm_temp_mean_avg', 'ambient_avg', 'fan_mean_avg']
SHORT = {'total_power_avg': 'totP', 'psu_input_power_avg': 'psuP', 'cpu_power_avg': 'cpuP', 'mem_power_avg': 'memP',
         'cpu_coretemp_mean_avg': 'cpuT', 'gpu_core_temp_mean_avg': 'gpuT', 'dimm_temp_mean_avg': 'dimmT',
         'ambient_avg': 'inletT', 'fan_mean_avg': 'fan'}
MIN_FIT = 8   # >= 8 common windows x nodes per regressor... fixed minimum of pooled rows per cohort = 8 * 3


def main():
    O = pd.read_parquet(CACHE / 'rack30_obs.parquet',
                        columns=['node_id', 'window_start', 'row_state', 'max_job_overlap_fraction'] + V)
    O['node_id'] = O['node_id'].astype(int)
    Oi = O.set_index(['node_id', 'window_start']).sort_index()
    P = pd.read_parquet(CACHE / 'rack30_jobs.parquet')
    L = pd.read_parquet(CACHE / 'rack30_job_window_long.parquet',
                        columns=['node_id', 'window_start', 'job_id', 'job_overlap_fraction'])
    Pc = P[P['n_rack30_nodes_with_file'] >= 2]
    jobs = Pc.groupby('job_id').agg(nodes=('node_id', lambda s: sorted(s)), start=('start_time', 'first'),
                                    end=('end_time', 'first'), run_time_s=('run_time', 'first'),
                                    num_nodes_alloc=('num_nodes_alloc', 'first'), num_gpus_alloc=('num_gpus_alloc', 'first'),
                                    num_cores_alloc=('num_cores_alloc', 'first'), job_state=('job_state', 'first'),
                                    cores_on_nodes=('cores_alloc_on_node', lambda s: sorted(set(s))))
    Lc = L[L['job_id'].isin(jobs.index) & (L['job_overlap_fraction'] >= 0.99)]
    full_w = Lc.groupby('job_id')['window_start'].apply(lambda s: sorted(set(s)))
    rows, nrows = [], []
    for jid, j in jobs.iterrows():
        nodes = j['nodes']
        k = len(nodes)
        W = full_w.get(jid, [])
        r = {'job_id': jid, 'n_rack30_nodes': k, 'num_nodes_alloc': j['num_nodes_alloc'], 'nodes': ' '.join(map(str, nodes)),
             'job_start': j['start'], 'job_end': j['end'], 'co_running_h': j['run_time_s'] / 3600,
             'num_gpus_alloc': j['num_gpus_alloc'], 'num_cores_alloc': j['num_cores_alloc'],
             'cores_on_rack30_nodes': ' '.join(map(str, j['cores_on_nodes'])), 'job_state': j['job_state'],
             'full_windows': len(W)}
        if len(W):
            idx = pd.MultiIndex.from_product([nodes, pd.DatetimeIndex(W)], names=['node_id', 'window_start'])
            X = Oi.reindex(idx)
            comp = (X['row_state'] == 'complete').unstack('node_id')
            common = comp.all(axis=1)
            r['common_obs_windows'] = int(common.sum())
            Xc = X[X.index.get_level_values('window_start').isin(common[common].index)]
        else:
            r['common_obs_windows'] = 0
            Xc = None
        if Xc is not None and len(Xc):
            for c in V:
                M = Xc[c].unstack('node_id')
                rng = (M.max(axis=1) - M.min(axis=1))
                r[f'{SHORT[c]}_between_node_range_median'] = float(rng.median())
                r[f'{SHORT[c]}_between_node_std_median'] = float(M.std(axis=1, ddof=0).median())
                r[f'{SHORT[c]}_cohort_mean'] = float(M.values.mean())
            M = Xc['cpu_power_avg'].unstack('node_id')
            r['loadbal_cpuP_cv_median'] = float((M.std(axis=1, ddof=0) / M.mean(axis=1)).median())
            M = Xc['psu_input_power_avg'].unstack('node_id')
            r['loadbal_psuP_cv_median'] = float((M.std(axis=1, ddof=0) / M.mean(axis=1)).median())
            # descriptive relational residual: cpuT ~ 1 + cpuP + inletT pooled over the cohort
            D = Xc[['cpu_coretemp_mean_avg', 'cpu_power_avg', 'ambient_avg']].dropna()
            if len(D) >= MIN_FIT * 3 and D['cpu_power_avg'].std() > 0 and D['ambient_avg'].std() > 0:
                A = np.column_stack([np.ones(len(D)), D['cpu_power_avg'], D['ambient_avg']])
                beta, *_ = np.linalg.lstsq(A, D['cpu_coretemp_mean_avg'].values, rcond=None)
                res = pd.Series(D['cpu_coretemp_mean_avg'].values - A @ beta, index=D.index)
                nres = res.groupby(level='node_id').mean()
                r['fit_n'] = len(D)
                r['fit_b_cpuP_degC_per_W'] = float(beta[1])
                r['fit_b_inlet'] = float(beta[2])
                r['resid_node_mean_range_degC'] = float(nres.max() - nres.min())
                r['resid_std_degC'] = float(res.std(ddof=0))
                r['raw_cpuT_node_mean_range_degC'] = float(D['cpu_coretemp_mean_avg'].groupby(level='node_id').mean().pipe(lambda s: s.max() - s.min()))
            else:
                nres = pd.Series(dtype=float)
            nm = Xc.groupby(level='node_id')[V].mean()
        else:
            nres = pd.Series(dtype=float)
            nm = pd.DataFrame(columns=V)
        # response after start / recovery after end (per node; window offsets relative to the start/end window)
        sw, ew = pd.Timestamp(j['start']).floor('15min'), pd.Timestamp(j['end']).floor('15min')
        def val(n, t, c):
            try:
                x = Oi.loc[(n, t)]
            except KeyError:
                return np.nan
            return x[c] if x['row_state'] == 'complete' else np.nan
        resp = {}
        for n in nodes:
            d = {'job_id': jid, 'node_id': n, 'resid_mean_degC': nres.get(n, np.nan)}
            for c in V:
                d[f'mean_{SHORT[c]}'] = nm[c].get(n, np.nan) if len(nm) else np.nan
            pre_free = val(n, sw - WIN, 'max_job_overlap_fraction') == 0
            for c in ('total_power_avg', 'cpu_coretemp_mean_avg', 'gpu_core_temp_mean_avg', 'dimm_temp_mean_avg'):
                s = SHORT[c]
                d[f'start_d_{s}_k+1_vs_k-1'] = (val(n, sw + WIN, c) - val(n, sw - WIN, c)) if (pre_free and ew > sw + WIN) else np.nan
                if ew - WIN > sw:
                    for kk in (1, 2, 4):
                        post_free = val(n, ew + kk * WIN, 'max_job_overlap_fraction') == 0
                        d[f'end_d_{s}_k+{kk}_vs_k-1'] = (val(n, ew + kk * WIN, c) - val(n, ew - WIN, c)) if post_free else np.nan
            nrows.append(d)
            resp[n] = d
        R = pd.DataFrame(resp.values())
        for col in [c for c in R.columns if c.startswith(('start_d_', 'end_d_'))]:
            v = R[col].dropna()
            r[f'{col}_n_nodes'] = len(v)
            r[f'{col}_between_node_range'] = float(v.max() - v.min()) if len(v) >= 2 else np.nan
        rows.append(r)
    C = pd.DataFrame(rows).sort_values('job_start')
    C.to_csv(RES / 'cohorts_rack30.csv', index=False)
    N = pd.DataFrame(nrows)
    N.to_parquet(CACHE / 'cohort_node_rack30.parquet', index=False)
    use = C[C['common_obs_windows'] >= 4]
    def q(s):
        s = s.dropna()
        return {'n': int(len(s)), 'p10': float(s.quantile(.1)) if len(s) else None, 'median': float(s.median()) if len(s) else None,
                'p90': float(s.quantile(.9)) if len(s) else None}
    summ = {'n_cohorts': int(len(C)),
            'n_rack30_nodes_distribution': C['n_rack30_nodes'].value_counts().sort_index().to_dict(),
            'cohorts_with_ge1_full_window': int((C['full_windows'] >= 1).sum()),
            'cohorts_with_ge4_common_obs_windows': int(len(use)),
            'cohorts_with_ge4_common_obs_windows_by_size': use['n_rack30_nodes'].value_counts().sort_index().to_dict(),
            'common_obs_node_hours': float((C['common_obs_windows'] * C['n_rack30_nodes']).sum() * 0.25),
            'co_running_h': q(C['co_running_h']),
            'gpus_alloc_zero_cohorts': int((C['num_gpus_alloc'] == 0).sum()),
            'ge4win': {k: q(use[k]) for k in use.columns if k.endswith(('_range_median', '_cv_median', 'resid_node_mean_range_degC',
                                                                         'raw_cpuT_node_mean_range_degC', 'resid_std_degC',
                                                                         'fit_b_cpuP_degC_per_W', '_between_node_range'))}}
    json.dump(summ, open(RES / 'cohorts_summary.json', 'w'), indent=1, default=str)
    print(json.dumps(summ, indent=1, default=str))


if __name__ == '__main__':
    main()
