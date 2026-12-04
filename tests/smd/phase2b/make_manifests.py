"""Phase 2B reference manifests (pre-fit; label-defined roles from Phase 2A).

Writes results/smd_phase2b/:
  group_reference_manifest.csv  one row per reference piece (provenance)
  machine_reference_balance.csv per (group, condition, machine) frame shares
  split_audit.csv               per machine: Phase 2A evaluation set + B1/B2 contributions

Usage::  python -m tests.smd.phase2b.make_manifests
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tests.smd.paths import REPO_ROOT
from tests.smd.phase2a import blocks as bk
from tests.smd.phase2b import groups as gr

OUT = REPO_ROOT / 'results' / 'smd_phase2b'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sp = bk.all_splits()
    rows, bal, audit = [], [], []
    for g in gr.GROUPS:
        for cond in gr.CONDITIONS:
            pieces = gr.group_pieces(g, cond, sp)
            tot = sum(b - a for _, _, a, b in pieces)
            for m, s, a, b in pieces:
                role = 'train_ref' if s == 'train' else 'test_ref'
                rows.append(dict(group_id=g, machine_id=m, source=s, original_start=a,
                                 original_end=b, length=b - a,
                                 original_frame_indices=f'{s}[{a}:{b}]', split_role=role,
                                 reference_condition=cond))
            for m in gr.group_machines(g):
                n = sum(b - a for mm, _, a, b in pieces if mm == m)
                nt = sum(b - a for mm, s, a, b in pieces if mm == m and s == 'test')
                bal.append(dict(group=g, condition=cond, machine=m, ref_frames=n,
                                ref_test_frames=nt, share_of_group=n / tot,
                                n_pieces=sum(1 for p in pieces if p[0] == m),
                                group_total=tot))
    for m, s in sp.items():
        r = s['role']
        a = dict(machine=m, group=gr.group_of(m), n_train=s['n_train'], n_test=s['n_test'],
                 n_events=len(s['events']),
                 eval_normal=int((r == 'eval_normal').sum()), anomaly=int((r == 'anomaly').sum()),
                 guard=int((r == 'guard').sum()), test_ref_pool=int((r == 'test_ref').sum()))
        for cond in gr.CONDITIONS:
            ps = [p for p in gr.group_pieces(gr.group_of(m), cond, sp) if p[0] == m]
            a[f'{cond}_own_frames'] = int(sum(b - x for _, _, x, b in ps))
            a[f'{cond}_group_frames'] = int(sum(b - x for _, _, x, b in
                                                gr.group_pieces(gr.group_of(m), cond, sp)))
        audit.append(a)
    pd.DataFrame(rows).to_csv(OUT / 'group_reference_manifest.csv', index=False)
    b = pd.DataFrame(bal)
    b.to_csv(OUT / 'machine_reference_balance.csv', index=False)
    a = pd.DataFrame(audit)
    a.to_csv(OUT / 'split_audit.csv', index=False)
    print(b.groupby(['group', 'condition']).agg(total=('ref_frames', 'sum'),
                                                 min_share=('share_of_group', 'min'),
                                                 max_share=('share_of_group', 'max')))
    print(a[['eval_normal', 'anomaly', 'n_events']].sum())


if __name__ == '__main__':
    main()
