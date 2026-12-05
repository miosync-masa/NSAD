"""Phase 0B — probe raw M100 parquet members INSIDE a remote monthly tarball via HTTP Range.

Uses the member offsets produced by ``tar_range_index`` and exposes one tar member as a
seekable read-only file object whose ``read`` issues Range requests. pyarrow then reads only
the parquet footer (schema, row groups, column statistics) — a few KB per member — so the
partitioning inside a metric file (e.g. whether row groups are separable by node) can be
documented without downloading the month.

Optionally (``--fetch-member``), a small member is downloaded in full to
``M100/raw_7588815_probe/`` (used for the 8.6 MB monthly ``job_table`` file only).

Downloaded bytes are untrusted data and are only parsed with pyarrow.

Run::

    python -m tests.m100.phase0b.raw_parquet_probe 7588815 20-07
"""

from __future__ import annotations

import io
import json
import sys
import time

import pandas as pd
import pyarrow.parquet as pq
import requests

from tests.m100.phase0b.pm100_audit import RESULTS, REPO_ROOT


class RangeFile(io.RawIOBase):
    def __init__(self, url, start, size, session=None, pause=1.1):
        self.url, self.start, self.size = url, start, size
        self.pos = 0
        self.s = session or requests.Session()
        self.pause = pause
        self.n_req = 0
        self.n_bytes = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b''
        a = self.start + self.pos
        for attempt in range(10):
            time.sleep(self.pause)
            r = self.s.get(self.url, headers={'Range': f'bytes={a}-{a + n - 1}'}, timeout=300)
            if r.status_code == 206:
                break
            if r.status_code == 429:
                time.sleep(float(r.headers.get('Retry-After', 30)) + 1)
                continue
            time.sleep(5)
        else:
            raise RuntimeError('range read failed')
        self.n_req += 1
        self.n_bytes += len(r.content)
        self.pos += len(r.content)
        return r.content

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)


def probe(record: str, month: str, members: list[tuple[str, str]], fetch: list[tuple[str, str]] = ()):
    idx = pd.read_csv(RESULTS / f'raw_tar_index_{record}_{month}.csv', keep_default_na=False)
    url = f'https://zenodo.org/api/records/{record}/files/{month}.tar/content'
    s = requests.Session()
    out = []
    for plugin, metric in members:
        row = idx[(idx['plugin'] == plugin) & (idx['metric'] == metric) & (idx['type'].astype(str) == '0')]
        if row.empty:
            out.append({'plugin': plugin, 'metric': metric, 'present': False})
            continue
        r = row.iloc[0]
        f = RangeFile(url, int(r['offset']) + 512, int(r['size']), s)
        pf = pq.ParquetFile(f)
        md = pf.metadata
        sch = pf.schema_arrow
        rg = []
        for g in range(md.num_row_groups):
            rgm = md.row_group(g)
            d = {'rg': g, 'rows': rgm.num_rows, 'bytes': rgm.total_byte_size}
            for c in range(rgm.num_columns):
                col = rgm.column(c)
                if col.path_in_schema in ('node', 'timestamp') and col.statistics is not None and col.statistics.has_min_max:
                    d[f'{col.path_in_schema}_min'] = str(col.statistics.min)
                    d[f'{col.path_in_schema}_max'] = str(col.statistics.max)
            rg.append(d)
        out.append({'plugin': plugin, 'metric': metric, 'present': True, 'member_bytes': int(r['size']),
                    'num_rows': md.num_rows, 'num_row_groups': md.num_row_groups,
                    'schema': {n: str(t) for n, t in zip(sch.names, sch.types)},
                    'row_groups_head': rg[:5], 'node_stats_available': any('node_min' in d for d in rg),
                    'range_requests': f.n_req, 'bytes_read': f.n_bytes})
        print(json.dumps(out[-1], indent=1, default=str)[:3000], flush=True)
    for plugin, metric in fetch:
        r = idx[(idx['plugin'] == plugin) & (idx['metric'] == metric) & (idx['type'].astype(str) == '0')].iloc[0]
        dest = REPO_ROOT / 'M100' / f'raw_{record}_probe' / month
        dest.mkdir(parents=True, exist_ok=True)
        f = RangeFile(url, int(r['offset']) + 512, int(r['size']), s)
        data = f.read()
        (dest / f'{plugin}__{metric}.parquet').write_bytes(data)
        print('fetched', plugin, metric, len(data), 'bytes')
    json.dump(out, open(RESULTS / f'raw_parquet_probe_{record}_{month}.json', 'w'), indent=1, default=str)


def rowgroup_node_pruning(record: str, month: str, plugin='ipmi_pub', metric='total_power',
                          node_lo=600, node_hi=619):
    """How many row groups (and bytes) would a reader need for nodes node_lo..node_hi?

    Row-group statistics of the string ``node`` column are lexicographic min/max, so a row group
    can be skipped only if every target ID string falls outside [min, max].
    """
    idx = pd.read_csv(RESULTS / f'raw_tar_index_{record}_{month}.csv', keep_default_na=False)
    r = idx[(idx['plugin'] == plugin) & (idx['metric'] == metric) & (idx['type'].astype(str) == '0')].iloc[0]
    url = f'https://zenodo.org/api/records/{record}/files/{month}.tar/content'
    f = RangeFile(url, int(r['offset']) + 512, int(r['size']))
    md = pq.ParquetFile(f).metadata
    targets = [str(i) for i in range(node_lo, node_hi + 1)]
    need, need_bytes, days, n_single = 0, 0, set(), 0
    for g in range(md.num_row_groups):
        rg = md.row_group(g)
        st = {rg.column(c).path_in_schema: rg.column(c).statistics for c in range(rg.num_columns)}
        nmin, nmax = str(st['node'].min), str(st['node'].max)
        days.add(str(st['timestamp'].min)[:10])
        n_single += int(nmin == nmax)
        if any(nmin <= t <= nmax for t in targets):
            need += 1
            need_bytes += rg.total_byte_size
    tot = sum(md.row_group(g).total_byte_size for g in range(md.num_row_groups))
    res = {'record': record, 'month': month, 'plugin': plugin, 'metric': metric, 'member_bytes': int(r['size']),
           'row_groups': md.num_row_groups, 'distinct_rg_start_days': len(days),
           'rg_with_single_node': n_single, 'rg_needed_for_nodes': f'{node_lo}-{node_hi}',
           'rg_needed': need, 'uncompressed_bytes_needed_fraction': need_bytes / tot,
           'range_requests': f.n_req, 'bytes_read': f.n_bytes}
    print(res)
    json.dump(res, open(RESULTS / f'raw_rowgroup_pruning_{record}_{month}_{metric}.json', 'w'), indent=1)
    return res


if __name__ == '__main__':
    if '--rg-pruning' in sys.argv:
        rowgroup_node_pruning(sys.argv[1], sys.argv[2])
        sys.exit(0)
    rec, month = sys.argv[1], sys.argv[2]
    probe(rec, month,
          [('ipmi_pub', 'total_power'), ('ipmi_pub', 'ps0_input_power'), ('ganglia_pub', 'cpu_user'),
           ('ganglia_pub', 'bytes_in'), ('ganglia_pub', 'Gpu0_gpu_utilization'), ('slurm_pub', 'job_id'),
           ('nagios_pub', 'state'), ('job_table', 'job_info_marconi100')],
          fetch=[('job_table', 'job_info_marconi100')] if '--fetch-member' in sys.argv else [])
