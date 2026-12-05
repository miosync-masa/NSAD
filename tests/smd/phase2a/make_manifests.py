"""Write normal_block_manifest.csv, split_audit.csv, reference_dataset_manifest.json.

Usage::  python -m tests.smd.phase2a.make_manifests
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from tests.smd.paths import REPO_ROOT
from tests.smd.phase2a import blocks as bk

OUT = REPO_ROOT / 'results' / 'smd_phase2a'
CONDS = ('A0', 'A1', 'A2', 'L10', 'L25', 'L50', 'L75', 'L100')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, audit, refman = [], [], {}
    for m, sp in bk.all_splits().items():
        for c in sp['pool']:
            rows.append(dict(machine_id=m, chunk_id=c.chunk_id, source=c.source,
                             original_start=c.start, original_end=c.end,
                             length=c.length,
                             original_frame_indices=f'{c.source}[{c.start}:{c.end}]',
                             exclusion_margin=bk.MARGIN, guard=bk.GUARD,
                             split_role=c.role))
        for c in sp['eval_chunks']:
            rows.append(dict(machine_id=m, chunk_id=-1, source='test',
                             original_start=c.start, original_end=c.end,
                             length=c.length,
                             original_frame_indices=f'test[{c.start}:{c.end}]',
                             exclusion_margin=bk.MARGIN, guard=bk.GUARD,
                             split_role='eval_normal_chunk'))
        r = sp['role']
        a = dict(machine=m, n_train=sp['n_train'], n_test=sp['n_test'],
                 n_events=len(sp['events']),
                 **{f'test_{k}': int((r == k).sum()) for k in
                    ('test_ref', 'eval_normal', 'anomaly', 'guard')},
                 test_margin_frames=int(sp['margin'].sum()),
                 n_eval_chunks=len(sp['eval_chunks']),
                 n_pool_chunks=len(sp['pool']),
                 pool_frames=int(sum(c.length for c in sp['pool'])))
        refman[m] = {}
        for cond in CONDS:
            p = bk.select(sp, cond)
            n = int(sum(b - s for _, s, b in p))
            a[f'{cond}_ref_frames'] = n
            a[f'{cond}_ref_test_frames'] = int(sum(b - s for src, s, b in p if src == 'test'))
            a[f'{cond}_blocks'] = len(p)
            refman[m][cond] = dict(n_frames=n, blocks=[list(x) for x in p])
        audit.append(a)
    pd.DataFrame(rows).to_csv(OUT / 'normal_block_manifest.csv', index=False)
    df = pd.DataFrame(audit)
    df.to_csv(OUT / 'split_audit.csv', index=False)
    meta = dict(chunk=bk.CHUNK, margin=bk.MARGIN, guard=bk.GUARD,
                stratum=bk.STRATUM, seed_split=bk.SEED_SPLIT,
                seed_order=bk.SEED_ORDER, ladder=list(bk.LADDER),
                note='retrospective normal-reference coverage experiment: '
                     'official test labels select reference candidates and '
                     'define the evaluation region',
                machines=refman)
    (OUT / 'reference_dataset_manifest.json').write_text(json.dumps(meta))
    print(df[['machine', 'A0_ref_frames', 'A1_ref_frames', 'A2_ref_frames',
              'A2_ref_test_frames', 'test_eval_normal', 'test_anomaly',
              'test_guard', 'n_eval_chunks']].to_string())
    print(df[['A1_ref_frames', 'test_eval_normal', 'test_anomaly', 'test_guard']].sum())


if __name__ == '__main__':
    main()
