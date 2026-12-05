"""Phase 0B — rank racks by PM100 workload (usage / availability only).

Uses ONLY the PM100 job table (no anomaly labels, no detector output). Rack = node_id // 20, as
in ``racks_spatial_distribution.md`` (rack k holds IDs 20k..20k+19, k = 0..48; checked below).
Whether PM100 node IDs equal the anomaly-dataset node IDs is assessed separately
(``node_id_compat``); the ranking is by PM100 IDs.

Per rack:
* ``n_jobs`` distinct jobs with >= 1 node in the rack; ``job_node_pairs``;
* ``node_hours`` = sum of run_time over (job, node) pairs in the rack; ``busy_fraction`` =
  node_hours / (20 nodes x PM100 span);
* ``n_nodes_used``;
* ``multinode_jobs_sharing_rack`` = jobs with >= 2 of their nodes in this rack;
  ``multinode_jobs_within_rack`` = multi-node jobs whose nodes are all in this rack;
* power diversity from the per-node job mean power (job-level ``node_power_consumption``
  mean / num_nodes_alloc — the job series is inferred to be the sum over nodes, see pm100_audit),
  duration-weighted: p10/p50/p90, IQR, fraction of node-hours >= 1000 W, Shannon entropy (bits)
  of the 100 W-bin histogram;
* ``n_users`` (anonymized); ``dominant_partition`` (anonymized) and its node-hour share; ``tarball_MB`` from the Zenodo 7541722 record.

``score`` = mean of the per-metric ranks (1 = best) of node_hours, n_jobs,
multinode_jobs_sharing_rack, power_entropy_bits and frac_nh_ge1000W (declared heuristic).

Run: ``python -m tests.m100.phase0b.rack_ranking``
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from tests.m100.phase0b.pm100_audit import PM100_FILE, DOCREPO, RESULTS, REPO_ROOT

# Phase 0B choice (at most 2 candidates; total extra download <= ~1 GB incl. PM100):
CHOSEN = {30: 'candidate 1: rank 1, downloaded in Phase 0B (535 MB, md5 verified)',
          22: 'candidate 2: rank 4, smallest top-5 tarball (448 MB); not downloaded'}
ANOM_RECORD = REPO_ROOT / 'M100' / 'anomaly_7541722' / 'zenodo_record_7541722.json'


def rack_table() -> pd.DataFrame:
    md = (DOCREPO / 'documentation' / 'racks_spatial_distribution.md').read_text()
    rows = []
    for line in md.splitlines():
        m = re.match(r'^(\d+)\|(\d+)\|(\d+)\|([\d, ]+)$', line.strip())
        if m:
            ids = [int(x) for x in m.group(4).split(',')]
            rows.append({'rack': int(m.group(1)), 'X': int(m.group(2)), 'Y': int(m.group(3)),
                         'node_min': min(ids), 'node_max': max(ids), 'n_ids': len(ids),
                         'is_node_div_20': all(i // 20 == int(m.group(1)) for i in ids)})
    return pd.DataFrame(rows)


def job_node_pairs(cols=('job_id', 'nodes', 'start_time', 'end_time', 'run_time', 'num_nodes_alloc',
                         'user_id', 'partition', 'node_power_consumption')) -> pd.DataFrame:
    df = pd.read_parquet(PM100_FILE, columns=list(cols))
    df['pn_power'] = df['node_power_consumption'].map(np.mean) / df['num_nodes_alloc']
    df = df.drop(columns='node_power_consumption')
    e = df.explode('nodes')
    e['node'] = e['nodes'].astype(int)
    e = e.drop(columns='nodes')
    e['rack'] = e['node'] // 20
    return e


def _wq(x, w, q):
    o = np.argsort(x)
    x, w = np.asarray(x)[o], np.asarray(w)[o]
    c = np.cumsum(w) / w.sum()
    return float(np.interp(q, c, x))


def rank_racks(e: pd.DataFrame) -> pd.DataFrame:
    span_h = (e['end_time'].max() - e['start_time'].min()).total_seconds() / 3600
    per_job_rack = e.groupby(['job_id', 'rack']).size().rename('k').reset_index()
    nn = e.drop_duplicates('job_id').set_index('job_id')['num_nodes_alloc']
    per_job_rack['num_nodes'] = per_job_rack['job_id'].map(nn)
    rows = []
    for r, g in e.groupby('rack'):
        w = g['run_time'].clip(lower=1).astype(float).values
        p = g['pn_power'].values
        hist, _ = np.histogram(p, bins=np.arange(0, 2600, 100), weights=w)
        q = hist / hist.sum()
        ent = float(-(q[q > 0] * np.log2(q[q > 0])).sum())
        pj = per_job_rack[per_job_rack['rack'] == r]
        rows.append({
            'rack': int(r), 'n_jobs': int(g['job_id'].nunique()), 'job_node_pairs': int(len(g)),
            'node_hours': float(g['run_time'].sum() / 3600),
            'busy_fraction': float(g['run_time'].sum() / 3600 / (20 * span_h)),
            'n_nodes_used': int(g['node'].nunique()),
            'multinode_jobs_sharing_rack': int((pj['k'] >= 2).sum()),
            'multinode_jobs_within_rack': int(((pj['k'] == pj['num_nodes']) & (pj['num_nodes'] >= 2)).sum()),
            'pn_power_p10_W': _wq(p, w, 0.10), 'pn_power_p50_W': _wq(p, w, 0.50),
            'pn_power_p90_W': _wq(p, w, 0.90),
            'pn_power_iqr_W': _wq(p, w, 0.75) - _wq(p, w, 0.25),
            'frac_nh_ge1000W': float(w[p >= 1000].sum() / w.sum()),
            'power_entropy_bits': ent,
            'n_users': int(g['user_id'].nunique()),
            'dominant_partition': str(g.groupby('partition')['run_time'].sum().idxmax()),
            'dominant_partition_nh_share': float(g.groupby('partition')['run_time'].sum().max() / g['run_time'].sum()),
        })
    R = pd.DataFrame(rows)
    rec = json.load(open(ANOM_RECORD))
    sizes = {int(f['key'].split('.')[0]): f['size'] for f in rec['files'] if f['key'][0].isdigit()}
    md5 = {int(f['key'].split('.')[0]): f['checksum'] for f in rec['files'] if f['key'][0].isdigit()}
    R['tarball_MB'] = R['rack'].map(lambda k: round(sizes.get(k, np.nan) / 1e6, 1))
    R['tarball_md5'] = R['rack'].map(md5)
    keys = ['node_hours', 'n_jobs', 'multinode_jobs_sharing_rack', 'power_entropy_bits', 'frac_nh_ge1000W']
    R['score'] = R[keys].rank(ascending=False).mean(axis=1)
    R = R.sort_values('score').reset_index(drop=True)
    R['span_hours'] = span_h
    return R


def main():
    rt = rack_table()
    rt.to_csv(RESULTS / 'rack_table_parsed.csv', index=False)
    print('rack table: racks', len(rt), 'node//20 consistent:', bool(rt['is_node_div_20'].all()),
          'ids', rt['node_min'].min(), '-', rt['node_max'].max())
    e = job_node_pairs()
    R = rank_racks(e)
    R.to_csv(RESULTS / 'pm100_rack_workload_all.csv', index=False)
    R['phase0b_status'] = R['rack'].map(CHOSEN).fillna('')
    R.to_csv(RESULTS / 'pm100_rack_workload_all.csv', index=False)
    R.head(10).to_csv(RESULTS / 'candidate_loaded_racks.csv', index=False)
    pd.set_option('display.width', 250)
    print(R.round(3).to_string())


if __name__ == '__main__':
    main()
