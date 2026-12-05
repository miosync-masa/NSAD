"""Phase 0B — structural audit of the PM100 job table (Zenodo 10127767).

Reads ``M100/pm100_10127767/job_table.parquet`` (md5-verified, untrusted data; only parsed with
pyarrow/pandas) and writes

* ``results/m100_phase0b/pm100_job_audit.csv`` — one row per column (dtype, non-null fraction,
  n_unique, non-sensitive example, documented meaning, role category);
* ``results/m100_phase0b/pm100_summary.json`` — row counts, time ranges, node-ID range,
  num_nodes distribution, power-list structure, categorical value counts, exclusivity check.

Documentation sources: the M100 ``job_table`` plugin doc
(``M100/exadata_repo/documentation/plugins/job_table.md``) and the PM100 Zenodo description.
The PM100 GitHub repository (structure documentation) is NOT reachable from this environment,
so every PM100-specific column meaning that is not in the M100 doc is marked "not documented
here" and any interpretation is labelled as an empirical inference.

Run: ``python -m tests.m100.phase0b.pm100_audit``
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
PM100 = REPO_ROOT / 'M100' / 'pm100_10127767'
PM100_FILE = PM100 / 'job_table.parquet'
DOCREPO = REPO_ROOT / 'M100' / 'exadata_repo'
RESULTS = REPO_ROOT / 'results' / 'm100_phase0b'

POWER_COLS = ['node_power_consumption', 'mem_power_consumption', 'cpu_power_consumption']

# Role categories (declared here, not documented upstream).
ROLE = {
    'job_id': 'identifier (anonymized)',
    'user_id': 'identifier (anonymized user)',
    'group_id': 'identifier (anonymized group)',
    'nodes': 'node allocation',
    'req_nodes': 'node request',
    'cores_alloc_layout': 'node allocation (per-node core map)',
    'cores_allocated': 'node allocation (per-node core count)',
    'submit_time': 'time', 'eligible_time': 'time', 'start_time': 'time', 'end_time': 'time',
    'run_time': 'runtime', 'time_limit': 'runtime request',
    'num_nodes_req': 'resource request', 'num_cores_req': 'resource request',
    'num_gpus_req': 'resource request', 'mem_req': 'resource request',
    'cores_per_task': 'resource request', 'num_tasks': 'resource request',
    'threads_per_core': 'resource request', 'req_switch': 'resource request',
    'num_nodes_alloc': 'resource allocation', 'num_cores_alloc': 'resource allocation',
    'num_gpus_alloc': 'resource allocation', 'mem_alloc': 'resource allocation',
    'shared': 'scheduling flag',
    'priority': 'scheduling', 'state_reason': 'job outcome', 'job_state': 'job outcome',
    'derived_ec': 'job outcome',
    'partition': 'categorical metadata (anonymized)', 'qos': 'categorical metadata (anonymized)',
    'node_power_consumption': 'power time series (job level)',
    'mem_power_consumption': 'power time series (job level)',
    'cpu_power_consumption': 'power time series (job level)',
}
SENSITIVE_NO_EXAMPLE = {'job_id', 'user_id', 'group_id'}

# PM100 columns with no exact counterpart in job_table.md; notes are explicit inferences.
PM100_ONLY_NOTE = {
    'cores_alloc_layout': 'not in M100 job_table.md (M100 has cpus_alloc_layout "Map: list of cpu allocated per node"); '
                          'observed: dict-like string {node_id: [core indices]}',
    'cores_allocated': 'not in M100 job_table.md (M100 has cpus_allocated "Map: number of cpu allocated per node"); '
                       'observed: dict-like string {node_id: n_cores}',
    'cores_per_task': 'not in M100 job_table.md (M100 has cpus_per_task "Number of processors required for each task")',
    'num_cores_req': 'not in M100 job_table.md; presumably renamed from num_cpus (not verified)',
    'num_cores_alloc': 'not in M100 job_table.md; not documented here',
    'num_nodes_req': 'not in M100 job_table.md; M100 num_nodes: "Number of nodes allocated to the job or the minimum number '
                     'of nodes required by a pending job"',
    'num_nodes_alloc': 'not in M100 job_table.md; observed len(nodes) == num_nodes_alloc for all rows',
    'num_gpus_req': 'not in M100 job_table.md; presumably derived from tres_* strings (not verified)',
    'num_gpus_alloc': 'not in M100 job_table.md; presumably derived from tres_alloc_str (not verified)',
    'mem_req': 'not in M100 job_table.md; unit not documented here',
    'mem_alloc': 'not in M100 job_table.md; unit not documented here',
    'node_power_consumption': 'PM100 Zenodo: "power consumption of the job recorded at Node level"; '
                              'structure/units/sampling not documented here (PM100 GitHub unreachable). '
                              'Observed: list[int32], length ~ run_time/20 s; see summary.power_structure',
    'mem_power_consumption': 'PM100 Zenodo: "... Memory level"; structure not documented here',
    'cpu_power_consumption': 'PM100 Zenodo: "... CPU level"; structure not documented here',
}


def load_job_table_doc() -> dict[str, str]:
    md = (DOCREPO / 'documentation' / 'plugins' / 'job_table.md').read_text()
    out = {}
    for line in md.splitlines():
        m = re.match(r'^\|([a-z0-9_]+)\|(.*)\|([a-z]+)\|$', line.strip())
        if m:
            out[m.group(1)] = f'{m.group(2)} [{m.group(3)}]'
    return out


def _hashable(v):
    if isinstance(v, np.ndarray):
        return tuple(v.tolist())
    return v


def _example(col, s: pd.Series) -> str:
    if col in SENSITIVE_NO_EXAMPLE:
        return '(anonymized integer; not shown)'
    v = s.dropna()
    if v.empty:
        return ''
    x = v.iloc[min(2, len(v) - 1)]
    if isinstance(x, np.ndarray):
        return f'list(len={len(x)}): {x[:5].tolist()}...'
    xs = str(x)
    return xs if len(xs) <= 60 else xs[:57] + '...'


def load() -> pd.DataFrame:
    return pd.read_parquet(PM100_FILE)


def column_audit(df: pd.DataFrame, doc: dict[str, str]) -> pd.DataFrame:
    rows = []
    for c in df.columns:
        s = df[c]
        try:
            nun = s.map(_hashable).nunique(dropna=True)
        except TypeError:
            nun = s.astype(str).nunique()
        nonnull = float(s.notna().mean())
        if c in doc:
            meaning = 'M100 job_table.md: ' + doc[c]
        else:
            meaning = PM100_ONLY_NOTE.get(c, 'not documented here')
        rows.append({'column': c, 'dtype': str(s.dtype) if s.dtype != object else
                     type(s.dropna().iloc[0]).__name__ if s.notna().any() else 'object',
                     'non_null_fraction': round(nonnull, 6), 'n_unique': int(nun),
                     'example': _example(c, s), 'documented_meaning': meaning,
                     'role_category': ROLE.get(c, 'other')})
    return pd.DataFrame(rows)


def power_structure(df: pd.DataFrame) -> dict:
    L = {c: df[c].map(len) for c in POWER_COLS}
    rt = df['run_time'].astype(float)
    ratio = rt / L['node_power_consumption']
    one = df[df['num_nodes_alloc'] == 1]
    v1 = np.concatenate(one['node_power_consumption'].values)
    per_node_mean = df['node_power_consumption'].map(np.mean) / df['num_nodes_alloc']
    # Does the job-level series scale with the node count? (sum over nodes vs mean over nodes)
    g = df.assign(m=df['node_power_consumption'].map(np.mean)).groupby('num_nodes_alloc')['m'].median()
    sample = np.concatenate(df['node_power_consumption'].values[:50000])
    res = {
        'list_lengths_equal_across_power_cols_fraction': float((L['node_power_consumption'] == L['cpu_power_consumption']).mean()),
        'list_length_percentiles_0_1_50_99_100': np.percentile(L['node_power_consumption'], [0, 1, 50, 99, 100]).tolist(),
        'run_time_over_list_length_percentiles_5_25_50_75_95': np.nanpercentile(ratio[rt > 600], [5, 25, 50, 75, 95]).round(2).tolist(),
        'inferred_sampling_period_s': 'median run_time/len ~ 20 s for jobs > 10 min (inference; matches documented 20 s IPMI sampling; not documented for PM100 here)',
        'single_node_job_node_power_percentiles_0_1_5_50_95_99_100_W?': np.percentile(v1, [0, 1, 5, 50, 95, 99, 100]).tolist(),
        'median_of_job_mean_node_power_by_num_nodes': {int(k): float(v) for k, v in g.loc[[1, 2, 4, 8, 16, 32, 64, 128, 256]].items()},
        'per_node_mean_power_percentiles_1_5_50_95_99': np.percentile(per_node_mean, [1, 5, 50, 95, 99]).round(1).tolist(),
        'node_power_values_multiple_of_10_fraction': float((sample % 10 == 0).mean()),
        'interpretation': ('job-level series: the value grows ~linearly with num_nodes_alloc, so it is (inferred) the SUM over the '
                           'job nodes at each sample; per-node power is NOT available per node, only as job sum. Unit inferred W '
                           '(single-node values 500-2200 match IPMI total_power range); not documented here.'),
    }
    return res


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    df = load()
    doc = load_job_table_doc()
    aud = column_audit(df, doc)
    aud.to_csv(RESULTS / 'pm100_job_audit.csv', index=False)

    allnodes = np.concatenate(df['nodes'].values).astype(int)
    e = df[['job_id', 'nodes', 'start_time', 'end_time']].explode('nodes').sort_values(['nodes', 'start_time'])
    e['prev_end'] = e.groupby('nodes')['end_time'].shift()
    overlap_s = (e['prev_end'] - e['start_time']).dt.total_seconds()
    meta = json.load(open(PM100 / 'zenodo_record_10127767.json'))
    f = meta['files'][0]
    nn = df['num_nodes_alloc']
    summary = {
        'source': {'record': 10127767, 'doi': meta.get('doi'), 'title': meta['metadata']['title'],
                   'license': meta['metadata'].get('license', {}).get('id'),
                   'publication_date': meta['metadata'].get('publication_date'),
                   'file': f['key'], 'size_bytes': f['size'], 'zenodo_checksum': f['checksum']},
        'n_rows': int(len(df)), 'n_columns': int(df.shape[1]),
        'n_rows_stated_in_zenodo_description': 231116,
        'job_id_unique': bool(df['job_id'].is_unique),
        'time_ranges_utc': {c: [str(df[c].min()), str(df[c].max())] for c in
                            ['submit_time', 'eligible_time', 'start_time', 'end_time']},
        'run_time_equals_end_minus_start_fraction': float(((df['end_time'] - df['start_time']).dt.total_seconds() == df['run_time']).mean()),
        'run_time_s_percentiles_0_1_50_99_100': np.percentile(df['run_time'], [0, 1, 50, 99, 100]).tolist(),
        'n_jobs_run_time_0': int((df['run_time'] == 0).sum()),
        'nodes_format': 'list<int64> of anonymized node IDs (not a Slurm hostlist string)',
        'node_id_min': int(allnodes.min()), 'node_id_max': int(allnodes.max()),
        'node_id_n_unique': int(len(np.unique(allnodes))),
        'job_node_pairs': int(len(allnodes)),
        'len_nodes_equals_num_nodes_alloc_fraction': float((df['nodes'].map(len) == nn).mean()),
        'num_nodes_req_equals_alloc_fraction': float((df['num_nodes_req'] == nn).mean()),
        'num_nodes_alloc_distribution': {
            '1': int((nn == 1).sum()), '2': int((nn == 2).sum()), '3-4': int(nn.between(3, 4).sum()),
            '5-8': int(nn.between(5, 8).sum()), '9-16': int(nn.between(9, 16).sum()),
            '17-32': int(nn.between(17, 32).sum()), '33-64': int(nn.between(33, 64).sum()),
            '65-128': int(nn.between(65, 128).sum()), '>128': int((nn > 128).sum())},
        'multi_node_jobs': int((nn > 1).sum()), 'max_num_nodes': int(nn.max()),
        'node_hours_total': float((df['run_time'] * nn).sum() / 3600),
        'exclusivity_check': {'job_node_pairs_overlapping_previous_job_on_same_node': int((overlap_s > 0).sum()),
                              'overlapping_by_more_than_60s': int((overlap_s > 60).sum()),
                              'note': 'PM100 description: only jobs running exclusively on the resources'},
        'gpus_per_node_alloc_counts': (df['num_gpus_alloc'] / nn).value_counts().head(6).to_dict(),
        'cores_per_node_alloc_counts': (df['num_cores_alloc'] / nn).value_counts().head(6).to_dict(),
        'categorical_value_counts': {c: df[c].astype(str).value_counts().head(10).to_dict()
                                     for c in ['partition', 'qos', 'job_state', 'shared', 'state_reason']},
        'n_users_anonymized': int(df['user_id'].nunique()), 'n_groups_anonymized': int(df['group_id'].nunique()),
        'missing_from_pm100_vs_m100_job_table_doc': sorted(set(load_job_table_doc()) - set(df.columns)),
        'pm100_columns_not_in_m100_doc': sorted(set(df.columns) - set(load_job_table_doc())),
        'power_structure': power_structure(df),
        'task_categorization_metadata': ('partition (3 values) and qos (8 values) are anonymized integers-as-strings; '
                                         'no job name, account, wckey or application field is present; user_id/group_id '
                                         'anonymized. Requested/allocated cores, GPUs, memory, time_limit, job_state are the '
                                         'only non-anonymized descriptors.'),
    }
    summary['gpus_per_node_alloc_counts'] = {str(k): int(v) for k, v in summary['gpus_per_node_alloc_counts'].items()}
    summary['cores_per_node_alloc_counts'] = {str(k): int(v) for k, v in summary['cores_per_node_alloc_counts'].items()}
    json.dump(summary, open(RESULTS / 'pm100_summary.json', 'w'), indent=1, default=str)
    print(aud.to_string())
    print(json.dumps(summary, indent=1, default=str)[:6000])


if __name__ == '__main__':
    main()
