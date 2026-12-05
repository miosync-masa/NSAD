"""Phase 0B — are PM100 node IDs the same anonymized IDs as the M100 anomaly-dataset node IDs?

Matching numbers is not evidence. This module tests EMPIRICAL correspondence between

* PM100 (Zenodo 10127767): per job, ``nodes`` (list of anonymized IDs), ``start_time``,
  ``end_time`` and the job-level power series ``node_power_consumption`` (inferred: sum over
  the job's nodes, ~20 s sampling; see ``pm100_audit``), plus ``cpu_`` / ``mem_power_consumption``;
* the 15-min anomaly dataset (Zenodo 7541722): ``M100/anomaly_7541722/rack<k>/<node>.parquet``
  with ``total_power_avg`` etc. (15-min windows, ``resample('15T', origin='start_day')``,
  label = window start, step1.py).

Construction (all on the 15-min grid, label = window start, UTC):

* ``C[m, w]`` = fraction of window w covered by PM100 jobs on PM100 ID m (0..979);
* ``E[m, w]`` = mean PM100 per-node power in window w for ID m (job series / num_nodes_alloc;
  the i-th of L samples is placed at start + (i + 0.5) * run_time / L — an assumption, because
  the sample timestamps are not stored);
* ``P[n, w]`` = anomaly-dataset ``total_power_avg`` of node file n.

Statistics for a pair (parquet node n, PM100 ID m):

1. ``corr``: Pearson correlation over valid windows between P[n] and C[m] (busy indicator);
2. ``mae``: median |P[n, w] - E[m, w]| over windows with C[m, w] >= 0.99 (>= 8 windows);
   ``mae_psu`` / ``mae_cpu`` / ``mae_mem``: the same with ps0+ps1 input power vs PM100 node
   power, p0+p1 power vs PM100 cpu power, p0_mem+p1_mem power vs PM100 mem power;
3. ``hit``: fraction of P[n] "spike" windows (P > node median + 150 W, declared) with C[m] > 0.

Identity mapping m = n is compared with (a) every one of the 980 PM100 IDs (rank of the
identity), (b) random within-rack permutations and (c) random global ID assignments
(1000 draws each, ``SEED = 20260``). Lags -4..+4 windows of ``corr`` check time alignment.

Run: ``python -m tests.m100.phase0b.node_id_compat [rack ...]`` (default: all extracted racks).
Writes ``results/m100_phase0b/node_id_compat_per_node.csv``,
``node_id_compat_summary.json``, ``node_id_compat_lags.csv``, ``node_id_compat_power_defs.csv``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from tests.m100.phase0b.pm100_audit import PM100_FILE, RESULTS, REPO_ROOT

ANOM = REPO_ROOT / 'M100' / 'anomaly_7541722'
SEED = 20260
T0 = pd.Timestamp('2020-05-01', tz='UTC')
T1 = pd.Timestamp('2020-10-16', tz='UTC')
WIN = 900
NW = int((T1 - T0).total_seconds() // WIN)
N_ID = 980
SPIKE_W = 150.0
PARQ_COLS = ['timestamp', 'total_power_avg', 'p0_power_avg', 'p1_power_avg', 'p0_mem_power_avg',
             'p1_mem_power_avg', 'ps0_input_power_avg', 'ps1_input_power_avg']


def pm100_grids():
    """Return C (coverage), E (node power), Ecpu, Emem as (N_ID, NW) arrays."""
    df = pd.read_parquet(PM100_FILE, columns=['nodes', 'start_time', 'end_time', 'run_time', 'num_nodes_alloc',
                                              'node_power_consumption', 'cpu_power_consumption',
                                              'mem_power_consumption'])
    st = ((df['start_time'] - T0).dt.total_seconds()).values
    en = ((df['end_time'] - T0).dt.total_seconds()).values
    nn = df['num_nodes_alloc'].values.astype(float)
    nj = len(df)
    # --- coverage per (job, window)
    w0 = np.floor(st / WIN).astype(int)
    w1 = np.floor(np.maximum(en - 1e-9, st) / WIN).astype(int)
    nwin = w1 - w0 + 1
    jidx = np.repeat(np.arange(nj), nwin)
    off = np.arange(nwin.sum()) - np.repeat(np.cumsum(nwin) - nwin, nwin)
    win = w0[jidx] + off
    ov = np.minimum(en[jidx], (win + 1) * WIN) - np.maximum(st[jidx], win * WIN)
    cov = np.clip(ov / WIN, 0, 1)
    # --- per-(job, window) mean power for the three series
    means = {}
    for col in ['node_power_consumption', 'cpu_power_consumption', 'mem_power_consumption']:
        arrs = df[col].values
        L = np.array([len(a) for a in arrs])
        vals = np.concatenate(arrs).astype(float)
        sj = np.repeat(np.arange(nj), L)
        i = np.arange(L.sum()) - np.repeat(np.cumsum(L) - L, L)
        t = st[sj] + (i + 0.5) * (en[sj] - st[sj]) / L[sj]
        sw = np.floor(t / WIN).astype(int)
        key = sj.astype(np.int64) * (NW + 10) + np.clip(sw, -5, NW + 5)
        uk, inv = np.unique(key, return_inverse=True)
        s = np.bincount(inv, weights=vals / nn[sj])
        c = np.bincount(inv)
        means[col] = pd.Series(s / c, index=uk)
    # --- expand to nodes
    nodes = df['nodes'].values
    k = np.array([len(a) for a in nodes])
    allnodes = np.concatenate(nodes).astype(int)
    pj = np.repeat(np.arange(nj), k)
    C = np.zeros((N_ID, NW))
    # (job, window) rows -> (node, window) rows
    rows_per_job = np.bincount(jidx, minlength=nj)
    start_row = np.cumsum(rows_per_job) - rows_per_job
    # vectorized expansion: for every (job,node) pair, all its windows
    pair_job = pj
    pair_n = rows_per_job[pair_job]
    r_idx = np.repeat(start_row[pair_job], pair_n) + (np.arange(pair_n.sum()) - np.repeat(np.cumsum(pair_n) - pair_n, pair_n))
    r_node = np.repeat(allnodes, pair_n)
    r_win = win[r_idx]
    ok = (r_win >= 0) & (r_win < NW)
    np.add.at(C, (r_node[ok], r_win[ok]), cov[r_idx][ok])
    C = np.clip(C, 0, 1)
    grids = {}
    for col, s in means.items():
        G = np.full((N_ID, NW), np.nan)
        key = jidx.astype(np.int64)[r_idx] * (NW + 10) + r_win
        val = s.reindex(key).values
        good = ok & np.isfinite(val)
        Gs = np.zeros((N_ID, NW)); Gc = np.zeros((N_ID, NW))
        np.add.at(Gs, (r_node[good], r_win[good]), val[good])
        np.add.at(Gc, (r_node[good], r_win[good]), 1)
        with np.errstate(invalid='ignore', divide='ignore'):
            G = np.where(Gc > 0, Gs / Gc, np.nan)
        grids[col] = G
    return C, grids['node_power_consumption'], grids['cpu_power_consumption'], grids['mem_power_consumption']


def parquet_grid(racks):
    files = []
    for r in racks:
        d = ANOM / f'rack{r}'
        files += sorted(d.glob('*.parquet'), key=lambda p: int(p.stem))
    nodes, P, extra = [], [], {}
    for f in files:
        n = int(f.stem)
        x = pd.read_parquet(f, columns=PARQ_COLS)
        x = x[(x['timestamp'] >= T0) & (x['timestamp'] < T1)]
        w = ((x['timestamp'] - T0).dt.total_seconds() // WIN).astype(int).values
        row = np.full(NW, np.nan)
        row[w] = x['total_power_avg'].values
        nodes.append(n)
        P.append(row)
        for c in PARQ_COLS[2:]:
            extra.setdefault(c, []).append(np.full(NW, np.nan))
            extra[c][-1][w] = x[c].values
    return np.array(nodes), np.array(P), {c: np.array(v) for c, v in extra.items()}


def pair_stats(P, C, E, nodes):
    """corr, mae, hit for every (parquet node, PM100 ID) pair: arrays (n_nodes, N_ID)."""
    nn = len(nodes)
    corr = np.full((nn, N_ID), np.nan)
    mae = np.full((nn, N_ID), np.nan)
    hit = np.full((nn, N_ID), np.nan)
    nspike = np.zeros(nn, int)
    for i in range(nn):
        p = P[i]
        m = np.isfinite(p)
        if m.sum() < 100:
            continue
        pv = p[m]
        Cm = C[:, m]
        pc = pv - pv.mean()
        cc = Cm - Cm.mean(axis=1, keepdims=True)
        den = np.sqrt((pc ** 2).sum() * (cc ** 2).sum(axis=1))
        with np.errstate(invalid='ignore', divide='ignore'):
            corr[i] = (cc @ pc) / den
        full = (Cm >= 0.99) & np.isfinite(E[:, m])
        D = np.where(full, np.abs(E[:, m] - pv[None, :]), np.nan)
        cnt = full.sum(axis=1)
        with np.errstate(all='ignore'):
            med = np.nanmedian(D, axis=1)
        mae[i] = np.where(cnt >= 8, med, np.nan)
        spike = pv > np.median(pv) + SPIKE_W
        nspike[i] = int(spike.sum())
        if spike.sum() >= 5:
            hit[i] = (Cm[:, spike] > 0).mean(axis=1)
    return corr, mae, hit, nspike


def mae_matrix(Q, C, G, min_windows=8):
    """median |Q[n, w] - G[m, w]| over windows fully covered by PM100 jobs on m (C >= 0.99)."""
    out = np.full((Q.shape[0], N_ID), np.nan)
    for i in range(Q.shape[0]):
        q = Q[i]
        m = np.isfinite(q)
        if m.sum() < 100:
            continue
        full = (C[:, m] >= 0.99) & np.isfinite(G[:, m])
        D = np.where(full, np.abs(G[:, m] - q[m][None, :]), np.nan)
        with np.errstate(all='ignore'):
            med = np.nanmedian(D, axis=1)
        out[i] = np.where(full.sum(axis=1) >= min_windows, med, np.nan)
    return out


def rank_of_identity(stat_row, n, higher_better=True):
    v = stat_row
    if not np.isfinite(v[n]):
        return np.nan, int(np.isfinite(v).sum())
    valid = np.isfinite(v)
    if higher_better:
        r = 1 + int((v[valid] > v[n]).sum())
    else:
        r = 1 + int((v[valid] < v[n]).sum())
    return r, int(valid.sum())


def perm_tests(stat, nodes, racks_of_nodes, higher_better=True, n_perm=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(nodes))
    valid_nodes = np.isfinite(stat[idx, nodes])
    obs = np.nanmean(stat[idx, nodes])
    within, glob = [], []
    for _ in range(n_perm):
        pm = nodes.copy()
        for r in np.unique(racks_of_nodes):
            sel = np.where(racks_of_nodes == r)[0]
            pm[sel] = rng.permutation(nodes[sel])
        within.append(np.nanmean(stat[idx, pm]))
        g = rng.integers(0, N_ID, size=len(nodes))
        g = np.where(g == nodes, (g + 1) % N_ID, g)
        glob.append(np.nanmean(stat[idx, g]))
    within, glob = np.array(within), np.array(glob)
    if higher_better:
        pw = (1 + (within >= obs).sum()) / (1 + n_perm)
        pg = (1 + (glob >= obs).sum()) / (1 + n_perm)
    else:
        pw = (1 + (within <= obs).sum()) / (1 + n_perm)
        pg = (1 + (glob <= obs).sum()) / (1 + n_perm)
    return {'observed_identity_mean': float(obs), 'n_nodes_with_stat': int(valid_nodes.sum()),
            'within_rack_perm_mean': float(np.nanmean(within)), 'within_rack_perm_p95': float(np.nanpercentile(within, 95 if higher_better else 5)),
            'p_within_rack': float(pw),
            'global_random_mean': float(np.nanmean(glob)), 'global_random_p95': float(np.nanpercentile(glob, 95 if higher_better else 5)),
            'p_global': float(pg), 'n_perm': n_perm, 'seed': seed}


def main(racks=None):
    if racks is None:
        racks = sorted(int(p.name[4:]) for p in ANOM.glob('rack*') if p.is_dir())
    print('racks', racks)
    C, E, Ecpu, Emem = pm100_grids()
    nodes, P, X = parquet_grid(racks)
    rk = nodes // 20
    print('parquet nodes', nodes.tolist())
    corr, mae, hit, nspike = pair_stats(P, C, E, nodes)
    PSU = X['ps0_input_power_avg'] + X['ps1_input_power_avg']
    CPU = X['p0_power_avg'] + X['p1_power_avg']
    MEM = X['p0_mem_power_avg'] + X['p1_mem_power_avg']
    mae_psu = mae_matrix(PSU, C, E)
    mae_cpu = mae_matrix(CPU, C, Ecpu)
    mae_mem = mae_matrix(MEM, C, Emem)
    STATS = [('corr', corr, True), ('mae', mae, False), ('mae_psu', mae_psu, False),
             ('mae_cpu', mae_cpu, False), ('mae_mem', mae_mem, False), ('hit', hit, True)]
    rows = []
    for i, n in enumerate(nodes):
        rc, nc = rank_of_identity(corr[i], n, True)
        rm, nm = rank_of_identity(mae[i], n, False)
        rh, nh = rank_of_identity(hit[i], n, True)
        p = P[i]
        busy = C[n] >= 0.99
        valid = np.isfinite(p)
        rows.append({
            'node': int(n), 'rack': int(n // 20), 'parquet_windows_in_pm100_span': int(valid.sum()),
            'pm100_busy_windows_same_id': int((busy & valid).sum()),
            'pm100_node_hours_same_id': float(C[n].sum() / 4),
            'parquet_frac_windows_gt_1000W': float(np.nanmean(p[valid] > 1000)) if valid.any() else np.nan,
            'n_spike_windows': int(nspike[i]),
            'corr_identity': corr[i, n], 'corr_rank_of_identity': rc, 'corr_n_candidates': nc,
            'corr_best_other_id': int(np.nanargmax(np.where(np.arange(N_ID) == n, -np.inf, corr[i]))) if np.isfinite(corr[i]).any() else -1,
            'corr_best_other': float(np.nanmax(np.where(np.arange(N_ID) == n, np.nan, corr[i]))) if np.isfinite(corr[i]).any() else np.nan,
            'mae_identity_W': mae[i, n], 'mae_rank_of_identity': rm, 'mae_n_candidates': nm,
            'mae_median_other_W': float(np.nanmedian(np.where(np.arange(N_ID) == n, np.nan, mae[i]))) if np.isfinite(mae[i]).sum() > 1 else np.nan,
            **{f'{k}_identity_W': st[i, n] for k, st, _ in STATS[2:5]},
            **{f'{k}_rank_of_identity': rank_of_identity(st[i], n, False)[0] for k, st, _ in STATS[2:5]},
            **{f'{k}_n_candidates': rank_of_identity(st[i], n, False)[1] for k, st, _ in STATS[2:5]},
            **{f'{k}_median_other_W': (float(np.nanmedian(np.where(np.arange(N_ID) == n, np.nan, st[i])))
                                        if np.isfinite(st[i]).sum() > 1 else np.nan) for k, st, _ in STATS[2:5]},
            'hit_identity': hit[i, n], 'hit_rank_of_identity': rh, 'hit_n_candidates': nh,
            'hit_median_other': float(np.nanmedian(np.where(np.arange(N_ID) == n, np.nan, hit[i]))) if np.isfinite(hit[i]).sum() > 1 else np.nan,
        })
    R = pd.DataFrame(rows)
    R.to_csv(RESULTS / 'node_id_compat_per_node.csv', index=False)
    # lags (identity)
    lag_rows = []
    for i, n in enumerate(nodes):
        p = P[i]
        for lag in range(-4, 5):
            c = np.roll(C[n], lag)
            m = np.isfinite(p)
            if lag > 0:
                m[:lag] = False
            elif lag < 0:
                m[lag:] = False
            if m.sum() > 100 and c[m].std() > 0:
                lag_rows.append({'node': int(n), 'lag_windows': lag,
                                 'corr': float(np.corrcoef(p[m], c[m])[0, 1])})
    L = pd.DataFrame(lag_rows)
    L.to_csv(RESULTS / 'node_id_compat_lags.csv', index=False)
    # power definitions (identity, fully covered windows)
    defs = []
    for i, n in enumerate(nodes):
        full = (C[n] >= 0.99) & np.isfinite(P[i]) & np.isfinite(E[n])
        if full.sum() < 8:
            continue
        cpu = X['p0_power_avg'][i] + X['p1_power_avg'][i]
        mem = X['p0_mem_power_avg'][i] + X['p1_mem_power_avg'][i]
        psu = X['ps0_input_power_avg'][i] + X['ps1_input_power_avg'][i]
        defs.append({'node': int(n), 'n_windows': int(full.sum()),
                     'median_pm100_node_W': float(np.median(E[n][full])),
                     'median_parquet_total_power_W': float(np.median(P[i][full])),
                     'median_parquet_psu_in_sum_W': float(np.nanmedian(psu[full])),
                     'median_abs_diff_node_vs_total_power_W': float(np.median(np.abs(E[n][full] - P[i][full]))),
                     'median_abs_diff_node_vs_psu_W': float(np.nanmedian(np.abs(E[n][full] - psu[full]))),
                     'corr_node_vs_total_power': float(np.corrcoef(E[n][full], P[i][full])[0, 1]) if full.sum() > 2 else np.nan,
                     'median_abs_diff_cpu_vs_p0p1_power_W': float(np.nanmedian(np.abs(Ecpu[n][full] - cpu[full]))),
                     'median_pm100_cpu_W': float(np.nanmedian(Ecpu[n][full])), 'median_parquet_p0p1_W': float(np.nanmedian(cpu[full])),
                     'median_abs_diff_mem_vs_p0p1_mem_W': float(np.nanmedian(np.abs(Emem[n][full] - mem[full]))),
                     'median_pm100_mem_W': float(np.nanmedian(Emem[n][full])), 'median_parquet_mem_W': float(np.nanmedian(mem[full]))})
    D = pd.DataFrame(defs)
    D.to_csv(RESULTS / 'node_id_compat_power_defs.csv', index=False)
    summary = {'racks': racks, 'nodes': nodes.tolist(), 'window_grid': f'15 min from {T0} to {T1}, label = window start',
               'spike_rule': f'total_power_avg > node median (in span) + {SPIKE_W} W',
               'sample_time_assumption': 'PM100 sample i of L placed at start + (i+0.5)*run_time/L (timestamps not stored)'}
    for r in racks + ['all']:
        sel = np.ones(len(nodes), bool) if r == 'all' else (rk == r)
        if not sel.any():
            continue
        sub = {}
        for name, st, hb in STATS:
            sub[name] = perm_tests(st[sel], nodes[sel], rk[sel], hb)
        Rs = R[sel]
        sub['n_nodes'] = int(sel.sum())
        sub['identity_rank1_counts'] = {k: int((Rs[f'{k}_rank_of_identity'] == 1).sum()) for k, _, _ in STATS}
        sub['identity_rank_le3_counts'] = {k: int((Rs[f'{k}_rank_of_identity'] <= 3).sum()) for k, _, _ in STATS}
        sub['nodes_with_stat'] = {k: int(Rs[f'{k}_rank_of_identity'].notna().sum()) for k, _, _ in STATS}
        sub['pm100_node_hours_same_ids'] = float(Rs['pm100_node_hours_same_id'].sum())
        if not L.empty:
            Ls = L[L['node'].isin(nodes[sel])].groupby('lag_windows')['corr'].median()
            sub['median_corr_by_lag'] = {int(k): float(v) for k, v in Ls.items()}
        summary[f'rack_{r}'] = sub
    json.dump(summary, open(RESULTS / 'node_id_compat_summary.json', 'w'), indent=1, default=float)
    pd.set_option('display.width', 250)
    print(R.round(3).to_string())
    print(D.round(1).to_string())
    print(json.dumps(summary, indent=1, default=float))


if __name__ == '__main__':
    main([int(a) for a in sys.argv[1:]] or None)
