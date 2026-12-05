"""Index the members of a remote (uncompressed) tarball on Zenodo WITHOUT downloading it.

The raw M100 records (e.g. Zenodo 7588815) ship one ``YY-MM.tar`` per month. Zenodo answers
HTTP Range requests (206 Partial Content, ``accept-ranges: bytes``), so the tar member
headers (512-byte ustar blocks) can be walked one by one: read header at offset ``o``,
parse name and size, jump to ``o + 512 + ceil(size/512)*512``. Only the headers are
transferred (~1 KB per member).

The output is a member list (path, size) from which per-plugin / per-metric volumes are
derived. Hive partition paths are expected (``year_month=YY-MM/plugin=.../metric=.../*.parquet``),
but nothing is assumed: the path is parsed generically into ``key=value`` parts.

Usage::

    python -m tests.m100.phase0b.tar_range_index 7588815 20-07.tar

Writes ``results/m100_phase0b/raw_tar_index_<record>_<file>.csv`` and a per-(plugin, metric)
summary ``raw_tar_metric_sizes_<record>_<file>.csv``.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parents[3]
RESULTS = REPO_ROOT / 'results' / 'm100_phase0b'


def _parse_octal(field: bytes) -> int:
    if field and field[0] & 0x80:  # base-256 (GNU) encoding for big sizes
        v = int.from_bytes(field[1:], 'big')
        return v
    s = field.split(b'\0', 1)[0].strip()
    return int(s, 8) if s else 0


def index_remote_tar(url: str, total_size: int, max_members: int = 200000,
                     session: requests.Session | None = None, verbose: bool = True,
                     window: int = 128 * 1024, pause: float = 1.1):
    """Walk the ustar headers with Range requests.

    Each request fetches ``window`` bytes starting at the next header; every header that falls
    inside the fetched window is parsed without a new request (small members are therefore
    indexed in bulk). Zenodo rate-limits anonymous clients (HTTP 429), so requests are spaced by
    ``pause`` seconds and 429 answers are retried after ``Retry-After``.
    """
    s = session or requests.Session()
    off = 0
    rows = []
    pending_long_name = None
    t0 = time.time()
    n_req = 0
    n_bytes = 0
    buf_start, buf = -1, b''

    def fetch(o):
        nonlocal n_req, n_bytes
        hi = min(o + window, total_size) - 1
        for attempt in range(12):
            time.sleep(pause)
            try:
                r = s.get(url, headers={'Range': f'bytes={o}-{hi}'}, timeout=120)
            except Exception:  # noqa: BLE001
                time.sleep(5 * (attempt + 1))
                continue
            if r.status_code == 206:
                n_req += 1
                n_bytes += len(r.content)
                return r.content
            if r.status_code == 429:
                wait = float(r.headers.get('Retry-After', 30))
                if verbose:
                    print(f'  429, waiting {wait:.0f}s', flush=True)
                time.sleep(wait + 1)
                continue
            time.sleep(5 * (attempt + 1))
        raise RuntimeError(f'range request failed at offset {o}')

    def get(o, n):
        nonlocal buf_start, buf
        if not (buf_start >= 0 and buf_start <= o and o + n <= buf_start + len(buf)):
            buf_start, buf = o, fetch(o)
        return buf[o - buf_start:o - buf_start + n]

    while off + 512 <= total_size and len(rows) < max_members:
        h = get(off, 512)
        if h == b'\0' * 512:
            break  # end-of-archive marker
        name = h[0:100].split(b'\0', 1)[0].decode('utf-8', 'replace')
        size = _parse_octal(h[124:136])
        typeflag = h[156:157].decode('ascii', 'replace')
        if h[257:262] == b'ustar':
            prefix = h[345:500].split(b'\0', 1)[0].decode('utf-8', 'replace')
            if prefix and h[257:263] == b'ustar\x00':  # POSIX prefix field (not GNU)
                name = prefix + '/' + name
        data_off = off + 512
        nxt = data_off + ((size + 511) // 512) * 512
        if typeflag == 'L':  # GNU long name in the following data block(s)
            pending_long_name = get(data_off, size).split(b'\0', 1)[0].decode('utf-8', 'replace')
            off = nxt
            continue
        if pending_long_name is not None:
            name, pending_long_name = pending_long_name, None
        rows.append({'name': name, 'size': size, 'type': typeflag, 'offset': off})
        off = nxt
        if verbose and len(rows) % 500 == 0:
            print(f'  {len(rows)} members, offset {off / 1e9:.2f} GB, {n_req} req, '
                  f'{time.time() - t0:.0f}s', flush=True)
    df = pd.DataFrame(rows)
    return df, n_req, n_bytes


def parse_partitions(df: pd.DataFrame) -> pd.DataFrame:
    def parts(name):
        d = {}
        for p in name.strip('/').split('/'):
            if '=' in p:
                k, v = p.split('=', 1)
                d[k] = v
        return d
    P = pd.DataFrame([parts(n) for n in df['name']], index=df.index)
    return pd.concat([df, P], axis=1)


def main(record: str, fname: str):
    import json
    meta = requests.get(f'https://zenodo.org/api/records/{record}', timeout=60).json()
    f = [x for x in meta['files'] if x['key'] == fname][0]
    url = f"https://zenodo.org/api/records/{record}/files/{fname}/content"
    print(f'indexing {url} ({f["size"] / 1e9:.2f} GB, {f["checksum"]})')
    df, n_req, n_bytes = index_remote_tar(url, int(f['size']))
    df = parse_partitions(df)
    RESULTS.mkdir(parents=True, exist_ok=True)
    tag = f'{record}_{fname.replace(".tar", "")}'
    df.to_csv(RESULTS / f'raw_tar_index_{tag}.csv', index=False)
    files = df[df['type'].isin(['0', '\x00', ''])]
    gcols = [c for c in ['plugin', 'metric'] if c in files.columns]
    summ = files.groupby(gcols).agg(n_files=('size', 'size'), bytes=('size', 'sum')).reset_index()
    summ.to_csv(RESULTS / f'raw_tar_metric_sizes_{tag}.csv', index=False)
    tot = int(files['size'].sum())
    print(f'members {len(df)}, files {len(files)}, file bytes {tot / 1e9:.3f} GB '
          f'(tar size {f["size"] / 1e9:.3f} GB), requests {n_req}')
    print(summ.groupby('plugin')['bytes'].agg(['size', 'sum']).assign(GB=lambda x: x['sum'] / 1e9))
    json.dump({'record': record, 'file': fname, 'tar_size': f['size'], 'checksum': f['checksum'],
               'n_members': len(df), 'n_files': len(files), 'file_bytes': tot, 'n_range_requests': n_req, 'bytes_transferred': n_bytes,
               'indexed_utc': pd.Timestamp.now('UTC').isoformat()},
              open(RESULTS / f'raw_tar_index_{tag}.json', 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
