"""Phase 2 prep §4.2 — operating-state taxonomy (descriptive feasibility, Rack 30).

Reads the cache written by ``build_observations``. Fits nothing. Thresholds are declared
physical heuristics (Phase 0 / 0B values where they exist); none is tuned on Nagios labels and
labels are not read here except to cross-tabulate at the end.

Per-node idle reference (DESCRIPTIVE, NOT CAUSAL): median of each observable over complete
windows inside PM100 coverage with no PM100 job, total power < 440 W and >= 6 h since the
last PM100 job end. It uses the whole PM100 period and therefore is only used to describe
excesses, never as an online quantity.

Outputs (results/m100_phase2_prep/):
* ``idle_reference_by_node.csv``
* ``job_end_recovery_profile.csv`` / ``job_start_response_profile.csv`` (median excess vs k)
* ``state_rules.csv`` (rule table), ``state_counts.csv``, ``state_episode_durations.csv``,
  ``state_by_coverage.csv``, ``cpu_gpu_identifiability.csv``, ``state_label_crosstab.csv``
* cache/rack30_states.parquet (node, window, primary_state, flags)
Run: ``PYTHONPATH=. python -m tests.m100.phase2_prep.states``
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from tests.m100.phase2_prep.common import CACHE, HIGH_W, IDLE_W, RES, WIN, WIN_S, ts_to_s

OBS = ['total_power_avg', 'psu_input_power_avg', 'cpu_power_avg', 'mem_power_avg', 'cpu_coretemp_mean_avg',
       'gpu_core_temp_mean_avg', 'gpu_mem_temp_mean_avg', 'dimm_temp_mean_avg', 'ambient_avg', 'fan_mean_avg']
QUIET_H = 6.0             # idle reference: >= 6 h since last PM100 job end
CLEAN_GAP_H = 4.0         # recovery events: next PM100 job on the node starts >= 4 h after the end
MIN_RUN_H = 1.0           # events: job ran >= 1 h
RECOV_TOL_C = 1.0         # 'thermal excess observed' flag: CPU or GPU temp >= idle ref + 1 degC
RECOV_FRAC = 0.25         # fast recovery complete when median excess <= 25% of last in-job excess
GPU_ACTIVE_C = 5.0        # GPU mean core temperature >= idle ref + 5 degC -> GPU activity observed
CPU_ACTIVE_W = 60.0       # CPU power >= idle ref + 60 W -> CPU activity observed


def idle_reference(O: pd.DataFrame) -> pd.DataFrame:
    m = ((O['job_info_coverage'] != 'job_info_unavailable') & (O['row_state'] == 'complete')
         & (O['max_job_overlap_fraction'] == 0) & (O['total_power_avg'] < IDLE_W)
         & (O['time_since_last_job_end_s'] >= QUIET_H * 3600))
    R = O[m].groupby('node_id')[OBS].median()
    R['n_windows'] = O[m].groupby('node_id').size()
    return R


def event_profiles(O, L, ref, kind: str, krange) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Median excess over idle reference at window offsets k relative to job start / end windows."""
    J = L.drop_duplicates(['node_id', 'job_id'])[['node_id', 'job_id', 'job_start', 'job_end', 'job_run_time_s']]
    J = J.sort_values(['node_id', 'job_start'])
    J['prev_end'] = J.groupby('node_id')['job_end'].shift(1)
    J['next_start'] = J.groupby('node_id')['job_start'].shift(-1)
    J = J[J['job_run_time_s'] >= MIN_RUN_H * 3600]
    if kind == 'end':
        J = J[(J['next_start'].isna()) | (J['next_start'] - J['job_end'] >= pd.Timedelta(hours=CLEAN_GAP_H))]
        anchor = J['job_end'].dt.floor('15min')
    else:
        J = J[(J['prev_end'].isna()) | (J['job_start'] - J['prev_end'] >= pd.Timedelta(hours=CLEAN_GAP_H))]
        anchor = J['job_start'].dt.floor('15min')
    J = J.assign(anchor=anchor)
    Oi = O.set_index(['node_id', 'window_start'])
    rows = []
    for k in krange:
        keys = pd.MultiIndex.from_arrays([J['node_id'].values, pd.DatetimeIndex(J['anchor']) + k * WIN])
        X = Oi.reindex(keys)
        ok = (X['row_state'] == 'complete').to_numpy().copy()
        if kind == 'end' and k > 0:   # exclude windows where another PM100 job already overlaps
            ok &= (X['max_job_overlap_fraction'].fillna(1).values == 0)
        if kind == 'start' and k < 0:
            ok &= (X['max_job_overlap_fraction'].fillna(1).values == 0)
        ex = X[OBS].values - ref.reindex(J['node_id'].values)[OBS].values
        E = pd.DataFrame(ex[ok], columns=OBS)
        r = {'k_windows': k, 'n_events': int(ok.sum())}
        for c in OBS:
            r[f'{c}_excess_median'] = float(E[c].median()) if len(E) else np.nan
            r[f'{c}_excess_p25'] = float(E[c].quantile(.25)) if len(E) else np.nan
            r[f'{c}_excess_p75'] = float(E[c].quantile(.75)) if len(E) else np.nan
        rows.append(r)
    return pd.DataFrame(rows), J


def episodes(states: pd.DataFrame) -> pd.DataFrame:
    """Maximal runs of identical primary_state on consecutive grid windows per node."""
    s = states.sort_values(['node_id', 'window_start'])
    brk = (s['primary_state'] != s['primary_state'].shift()) | (s['node_id'] != s['node_id'].shift())
    s = s.assign(ep=brk.cumsum())
    e = s.groupby('ep').agg(node_id=('node_id', 'first'), state=('primary_state', 'first'),
                            start=('window_start', 'first'), n=('window_start', 'size'))
    e['duration_h'] = e['n'] * 0.25
    return e


def main():
    O = pd.read_parquet(CACHE / 'rack30_obs.parquet')
    L = pd.read_parquet(CACHE / 'rack30_job_window_long.parquet')
    ref = idle_reference(O)
    ref.to_csv(RES / 'idle_reference_by_node.csv')
    endp, Je = event_profiles(O, L, ref, 'end', range(-2, 25))
    stp, Js = event_profiles(O, L, ref, 'start', range(-4, 13))
    endp.to_csv(RES / 'job_end_recovery_profile.csv', index=False)
    stp.to_csv(RES / 'job_start_response_profile.csv', index=False)
    # recovery horizon (fast component): first k >= 1 at which the median CPU AND GPU temperature
    # excess has fallen to <= RECOV_FRAC of its last in-job value (k = -1). The slow residual
    # ("plateau", median over k = 4..16) is reported separately: it does not reach 0 within 6 h and
    # cannot be separated from the choice of idle reference at 15-min resolution.
    pre = endp.set_index('k_windows').loc[-1]
    post = endp[endp['k_windows'] >= 1]
    ok = ((post['cpu_coretemp_mean_avg_excess_median'] <= RECOV_FRAC * pre['cpu_coretemp_mean_avg_excess_median'])
          & (post['gpu_core_temp_mean_avg_excess_median'] <= RECOV_FRAC * pre['gpu_core_temp_mean_avg_excess_median']))
    k_rec = int(post.loc[ok, 'k_windows'].min()) if ok.any() else int(post['k_windows'].max())
    dimm_ok = post['dimm_temp_mean_avg_excess_median'] <= RECOV_FRAC * pre['dimm_temp_mean_avg_excess_median']
    k_rec_dimm = int(post.loc[dimm_ok, 'k_windows'].min()) if dimm_ok.any() else None
    plateau = endp[(endp['k_windows'] >= 4) & (endp['k_windows'] <= 16)][
        ['cpu_coretemp_mean_avg_excess_median', 'gpu_core_temp_mean_avg_excess_median', 'dimm_temp_mean_avg_excess_median',
         'total_power_avg_excess_median']].median().to_dict()
    H_s = k_rec * WIN_S
    print('recovery horizon k =', k_rec, 'windows; dimm', k_rec_dimm)

    # ------------------------------------------------------------------ state rules
    cov = O['job_info_coverage'] != 'job_info_unavailable'
    unavailable = O['row_state'].isin(['row_absent', 'all_features_nan'])
    off = O['power_off_like'].fillna(False).astype(bool)
    nojob = O['max_job_overlap_fraction'].fillna(0) == 0
    since_end_at_ws = O['time_since_last_job_end_s'] - WIN_S      # seconds from last end to window START
    recov = cov & nojob & (O['time_since_last_job_end_s'] <= H_s + WIN_S) & O['time_since_last_job_end_s'].notna()
    conds = [unavailable, off, ~cov,
             cov & O['any_job_start_in_window'].fillna(False).astype(bool),
             cov & O['any_job_end_in_window'].fillna(False).astype(bool),
             cov & (O['max_job_overlap_fraction'] >= 0.99),
             cov & ~nojob,
             recov,
             cov & nojob & (O['total_power_avg'] < IDLE_W),
             cov & nojob & (O['total_power_avg'] >= IDLE_W)]
    names = ['monitoring_unavailable', 'power_off', 'job_info_unavailable', 'job_start', 'job_completion',
             'sustained_workload', 'partial_job_overlap', 'post_job_thermal_recovery', 'idle', 'unattributed_load_no_pm100_job']
    O['primary_state'] = np.select(conds, names, 'unclassified')
    rules = pd.DataFrame({'priority': range(1, len(names) + 1), 'state': names, 'rule': [
        "row_state in {row_absent, all_features_nan}",
        "all 8 fans have window min < 100 RPM (power_off_like)",
        "window outside PM100 coverage (no job information; NOT idle)",
        "a PM100 job on this node starts in [t, t+15min) (includes jobs that also end in the window)",
        "a PM100 job on this node ends in [t, t+15min) and none starts",
        "a single PM100 job covers >= 99% of the window, no start/end inside",
        "PM100 job overlap > 0 but < 99% without a start/end inside (should not occur; diagnostic)",
        f"no PM100 job overlap and last PM100 job end on this node <= {k_rec} windows ({k_rec*15} min) before window start (fast-recovery horizon from job_end_recovery_profile: median CPU and GPU temp excess <= {RECOV_FRAC:.0%} of last in-job excess)",
        f"no PM100 job, beyond recovery horizon, total_power_avg < {IDLE_W:.0f} W",
        f"no PM100 job, beyond recovery horizon, total_power_avg >= {IDLE_W:.0f} W (load from jobs absent from PM100, e.g. non-exclusive jobs; see July raw job_table check)"],
        'inputs': ['missingness', 'IPMI fans', 'coverage', 'PM100 start (online)', 'PM100 end (online at tau)',
                   'PM100 overlap (online)', 'PM100 overlap', 'PM100 end (online) + recovery horizon (descriptive, whole-period)',
                   'PM100 + IPMI total_power', 'PM100 + IPMI total_power']})
    rules.to_csv(RES / 'state_rules.csv', index=False)

    # physical confirmation flags
    R = ref.reindex(O['node_id'].values)
    O['cpu_temp_excess'] = O['cpu_coretemp_mean_avg'].values - R['cpu_coretemp_mean_avg'].values
    O['gpu_temp_excess'] = O['gpu_core_temp_mean_avg'].values - R['gpu_core_temp_mean_avg'].values
    O['cpu_power_excess'] = O['cpu_power_avg'].values - R['cpu_power_avg'].values
    O['thermal_excess_observed'] = (O['cpu_temp_excess'] >= RECOV_TOL_C) | (O['gpu_temp_excess'] >= RECOV_TOL_C)
    g = O.groupby(['node_id'])
    O['d_total_power'] = g['total_power_avg'].diff()

    # ------------------------------------------------------------------ counts and durations
    C = O.groupby('primary_state').agg(windows=('node_id', 'size'), nodes=('node_id', 'nunique'))
    C['node_hours'] = C['windows'] * 0.25
    C['frac_of_all'] = C['windows'] / len(O)
    inc = O[cov]
    C['frac_of_pm100_coverage'] = inc.groupby('primary_state').size().reindex(C.index) / len(inc)
    C['median_total_power'] = O.groupby('primary_state')['total_power_avg'].median()
    C['median_cpu_temp_excess'] = O.groupby('primary_state')['cpu_temp_excess'].median()
    C['median_gpu_temp_excess'] = O.groupby('primary_state')['gpu_temp_excess'].median()
    C['frac_thermal_excess_ge1C'] = O.groupby('primary_state')['thermal_excess_observed'].mean()
    C['median_abs_dpower_vs_prev'] = O.groupby('primary_state')['d_total_power'].apply(lambda s: s.abs().median())
    jul = O['rawjt_overlap_fraction'].notna()
    C['july_frac_with_raw_nonpm100_job'] = O[jul].groupby('primary_state')['rawjt_nonpm100_overlap_fraction'].apply(lambda s: (s > 0).mean())
    C.to_csv(RES / 'state_counts.csv')
    E = episodes(O[['node_id', 'window_start', 'primary_state']])
    D = E.groupby('state')['duration_h'].describe(percentiles=[.5, .9])
    D['total_h'] = E.groupby('state')['duration_h'].sum()
    D.to_csv(RES / 'state_episode_durations.csv')
    B = pd.crosstab(O['primary_state'], O['job_info_coverage'])
    B.to_csv(RES / 'state_by_coverage.csv')
    X = pd.crosstab(O['primary_state'], O['label_state'])
    X.to_csv(RES / 'state_label_crosstab.csv')

    # ------------------------------------------------------------------ CPU / GPU identifiability
    S = O[(O['primary_state'] == 'sustained_workload') & O['dom_num_gpus_alloc'].notna()].copy()
    S['gpu_alloc_meta'] = np.where(S['dom_num_gpus_alloc'] > 0, 'gpus_allocated', 'no_gpus_allocated')
    S['gpu_active_obs'] = S['gpu_temp_excess'] >= GPU_ACTIVE_C
    S['cpu_active_obs'] = S['cpu_power_excess'] >= CPU_ACTIVE_W
    S['observed_mix'] = np.select([S['gpu_active_obs'] & S['cpu_active_obs'], S['gpu_active_obs'], S['cpu_active_obs']],
                                  ['cpu_and_gpu_active', 'gpu_active_only', 'cpu_active_only'], 'neither_above_threshold')
    T = pd.crosstab(S['gpu_alloc_meta'], S['observed_mix'], margins=True)
    q = S.groupby('gpu_alloc_meta')[['gpu_temp_excess', 'cpu_power_excess', 'cpu_temp_excess', 'total_power_avg']].quantile([.1, .5, .9]).unstack()
    q.columns = [f'{a}_p{int(b*100)}' for a, b in q.columns]
    T = T.join(q, how='left')
    T.to_csv(RES / 'cpu_gpu_identifiability.csv')
    # per-job level
    pj = S.groupby('dom_job_id').agg(gpu_alloc=('gpu_alloc_meta', 'first'), gpu_exc=('gpu_temp_excess', 'median'),
                                    cpu_exc=('cpu_power_excess', 'median'))
    pj['mix'] = np.select([(pj.gpu_exc >= GPU_ACTIVE_C) & (pj.cpu_exc >= CPU_ACTIVE_W), pj.gpu_exc >= GPU_ACTIVE_C,
                           pj.cpu_exc >= CPU_ACTIVE_W], ['cpu_and_gpu_active', 'gpu_active_only', 'cpu_active_only'], 'neither')
    pd.crosstab(pj['gpu_alloc'], pj['mix'], margins=True).to_csv(RES / 'cpu_gpu_identifiability_per_job.csv')

    # ------------------------------------------------------------------ boundary identifiability
    st = O[O['primary_state'] == 'job_start']
    en = O[O['primary_state'] == 'job_completion']
    Oi = O.set_index(['node_id', 'window_start'])
    def step(df, a, b):
        x = Oi.reindex(pd.MultiIndex.from_arrays([df['node_id'], df['window_start'] + a * WIN]))['total_power_avg'].values
        y = Oi.reindex(pd.MultiIndex.from_arrays([df['node_id'], df['window_start'] + b * WIN]))['total_power_avg'].values
        return y - x
    ds = step(st, -1, 1)
    de = step(en, -1, 1)
    summ = {'recovery_horizon_windows': k_rec, 'post_end_plateau_excess_k4_16': plateau, 'recovery_horizon_min': k_rec * 15,
            'dimm_recovery_windows': k_rec_dimm,
            'n_clean_end_events': int(len(Je)), 'n_clean_start_events': int(len(Js)),
            'job_start_windows': int(len(st)), 'job_start_dP_next_minus_prev_median': float(np.nanmedian(ds)),
            'job_start_frac_dP_gt100W': float(np.nanmean(ds > 100)),
            'job_completion_windows': int(len(en)), 'job_completion_dP_next_minus_prev_median': float(np.nanmedian(de)),
            'job_completion_frac_dP_lt_minus100W': float(np.nanmean(de < -100)),
            'idle_reference_nodes': int(len(ref)),
            'thresholds': {'IDLE_W': IDLE_W, 'HIGH_W': HIGH_W, 'QUIET_H': QUIET_H, 'CLEAN_GAP_H': CLEAN_GAP_H,
                           'MIN_RUN_H': MIN_RUN_H, 'RECOV_TOL_C': RECOV_TOL_C, 'RECOV_FRAC': RECOV_FRAC, 'GPU_ACTIVE_C': GPU_ACTIVE_C,
                           'CPU_ACTIVE_W': CPU_ACTIVE_W}}
    json.dump(summ, open(RES / 'states_summary.json', 'w'), indent=1)
    keep = ['node_id', 'window_start', 'primary_state', 'job_info_coverage', 'power_level', 'cpu_temp_excess',
            'gpu_temp_excess', 'cpu_power_excess', 'thermal_excess_observed', 'd_total_power']
    O[keep].to_parquet(CACHE / 'rack30_states.parquet', index=False)
    pd.set_option('display.width', 250)
    print(rules[['priority', 'state']].to_string())
    print(C.round(3).to_string()); print(D.round(2).to_string()); print(B.to_string()); print(T.round(2).to_string())
    print(endp[['k_windows', 'n_events', 'total_power_avg_excess_median', 'cpu_coretemp_mean_avg_excess_median',
                'gpu_core_temp_mean_avg_excess_median', 'dimm_temp_mean_avg_excess_median', 'fan_mean_avg_excess_median']].round(2).to_string())
    print(stp[['k_windows', 'n_events', 'total_power_avg_excess_median', 'cpu_coretemp_mean_avg_excess_median',
               'gpu_core_temp_mean_avg_excess_median', 'dimm_temp_mean_avg_excess_median', 'fan_mean_avg_excess_median']].round(2).to_string())
    print(json.dumps(summ, indent=1))
    print(ref.round(1).to_string())


if __name__ == '__main__':
    main()
