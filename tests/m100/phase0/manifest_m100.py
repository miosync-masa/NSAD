"""M100 Phase 0 dataset manifest -> results/m100_phase0/dataset_manifest.json

Usage::  python -m tests.m100.phase0.manifest_m100
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess

import numpy as np
import pandas as pd
import pyarrow

from tests.m100.phase0.m100_data import DATA, DOCREPO, RESULTS, node_files

RETRIEVED_UTC = '2026-12-05T10:56Z'   # download time of 0.tar / other.tar (file mtime)


def h(path, algo):
    d = hashlib.new(algo)
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            d.update(b)
    return d.hexdigest()


def main():
    rec = json.loads((DATA / 'zenodo_record_7541722.json').read_text())
    zf = {f['key']: f for f in rec['files']}
    tars = {}
    for k in ('0.tar', 'other.tar'):
        p = DATA / k
        md5 = h(p, 'md5')
        tars[k] = dict(path=str(p.relative_to(DATA.parents[1])), bytes=p.stat().st_size, md5=md5,
                       sha256=h(p, 'sha256'), zenodo_md5=zf[k]['checksum'], md5_verified=f'md5:{md5}' == zf[k]['checksum'],
                       zenodo_bytes=zf[k]['size'], url=f"https://zenodo.org/records/7541722/files/{k}")
    parquet = {}
    for n, p in node_files().items():
        d = pd.read_parquet(p)
        parquet[str(n)] = dict(file=str(p.relative_to(DATA)), bytes=p.stat().st_size, sha256=h(p, 'sha256'),
                               rows=len(d), columns=d.shape[1])
    repo_head = subprocess.run(['git', '-C', str(DOCREPO), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    nsad_head = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    man = dict(
        phase='NSAD M100 ExaData Phase 0 — dataset acquisition and structural audit',
        dataset=dict(title=rec['metadata']['title'], doi=rec.get('doi'), version=rec['metadata'].get('version'),
                     publication_date=rec['metadata'].get('publication_date'),
                     license=rec['metadata'].get('license'), record_url='https://zenodo.org/records/7541722',
                     record_files=len(rec['files']), record_total_bytes=int(sum(f['size'] for f in rec['files'])),
                     acquired=['0.tar', 'other.tar'], not_acquired=sorted(set(zf) - {'0.tar', 'other.tar'},
                                                                           key=lambda s: (len(s), s))),
        retrieved_utc=RETRIEVED_UTC, tarballs=tars, extracted_parquet=parquet,
        companion_repo=dict(url='https://gitlab.com/ecs-lab/exadata', commit=repo_head,
                            licence_file='CC BY-SA 2.0 Generic (LICENCE file of the repository)',
                            used=['documentation/plugins/ipmi.md', 'documentation/plugins/nagios.md',
                                  'documentation/plugins/job_table.md', 'documentation/racks_spatial_distribution.md',
                                  'parquet_dataset/node_aggregated_data/step1.py',
                                  'parquet_dataset/node_aggregated_data/step2.py',
                                  'examples/anomaly_detection/demo.ipynb (read only, not executed)']),
        paper=dict(doi='10.1038/s41597-023-02174-3', citation='Borghesi, A. et al. M100 ExaData: a data collection '
                   'campaign on the CINECA\'s Marconi100 Tier-0 supercomputer. Sci. Data 10, 288 (2023).',
                   license='CC BY 4.0 (article)'),
        related_records_metadata_only={
            'PM100 (job power, May-Oct 2020)': dict(doi='10.5281/zenodo.10127767', file='job_table.parquet',
                                                   bytes=287154521, license='cc-by-4.0', acquired=False),
            'M100 raw dataset 1 (20-03..20-12)': dict(doi='10.5281/zenodo.7588815', files=10,
                                                     bytes=44651000000, license='cc-by-4.0', acquired=False)},
        storage='M100/ (gitignored); raw data are not committed',
        software=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                      pyarrow=pyarrow.__version__),
        nsad_head_at_manifest=nsad_head)
    (RESULTS / 'dataset_manifest.json').write_text(json.dumps(man, indent=1, default=str))
    print(json.dumps({k: v['md5_verified'] for k, v in tars.items()}), len(parquet), 'parquet files')


if __name__ == '__main__':
    main()
