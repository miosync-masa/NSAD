"""Phase 2B step 2 — group definition and cross-machine channel compatibility
audit (label-free: official train/test values only, no labels).

Public information (OmniAnomaly README, commit 7fb0e0a): SMD has 28
machines in 3 entity groups (machine-<group>-<index>), 38 dimensions, values
distributed already scaled; no channel names, units or scaling procedure are
published. Nothing here infers channel meaning.

Outputs (results/smd_phase2b/):
  channel_compatibility_audit.csv  per group × channel statistics
  machine_scaling_audit.csv        per machine evidence about publisher scaling
  machine_pair_similarity.csv      pairwise correlation-structure distance
  channel_audit_summary.json

Usage::  python -m tests.smd.phase2b.channel_audit
"""

from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd

from tests.smd.paths import REPO_ROOT
from tests.smd.smd_datasets import load_test, load_train, machine_ids

OUT = REPO_ROOT / 'results' / 'smd_phase2b'


def group_of(m: str) -> int:
    return int(m.split('-')[1])


def corr(X):
    sd = X.std(axis=0)
    ok = sd > 0
    C = np.zeros((X.shape[1], X.shape[1]))
    if ok.sum() >= 2:
        C[np.ix_(ok, ok)] = np.corrcoef(X[:, ok], rowvar=False)
    return C, ok


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ms = machine_ids()
    stats, scal, corrs, oks = {}, [], {}, {}
    for m in ms:
        tr, te = load_train(m), load_test(m)
        al = np.vstack([tr, te])
        stats[m] = dict(mean=tr.mean(0), sd=tr.std(0), const=tr.std(0) == 0)
        scal.append(dict(machine=m, group=group_of(m),
                         n_ch_trainval_min0=int((al.min(0) == 0).sum()),
                         n_ch_trainval_max1=int((al.max(0) == 1).sum()),
                         n_ch_train_max1=int((tr.max(0) == 1).sum()),
                         n_ch_test_max1=int((te.max(0) == 1).sum()),
                         n_ch_test_above_1=int((te.max(0) > 1).sum()),
                         n_ch_const_train=int(stats[m]['const'].sum()),
                         n_ch_const_all=int((al.std(0) == 0).sum())))
        corrs[m], oks[m] = corr(tr)
    scal = pd.DataFrame(scal)
    scal.to_csv(OUT / 'machine_scaling_audit.csv', index=False)

    rows = []
    for g in (1, 2, 3):
        gm = [m for m in ms if group_of(m) == g]
        M = np.array([stats[m]['mean'] for m in gm])
        S = np.array([stats[m]['sd'] for m in gm])
        Cst = np.array([stats[m]['const'] for m in gm])
        for c in range(M.shape[1]):
            within = float(np.median(S[:, c]))
            between = float(M[:, c].std())
            rows.append(dict(group=g, channel=f'ch{c:02d}', n_machines=len(gm),
                             n_const_train=int(Cst[:, c].sum()),
                             machine_mean_median=float(np.median(M[:, c])),
                             machine_mean_min=float(M[:, c].min()),
                             machine_mean_max=float(M[:, c].max()),
                             between_machine_sd_of_means=between,
                             within_machine_sd_median=within,
                             between_over_within=between / within if within > 0 else np.nan))
    ca = pd.DataFrame(rows)
    ca.to_csv(OUT / 'channel_compatibility_audit.csv', index=False)

    pr = []
    for a, b in itertools.combinations(ms, 2):
        ok = oks[a] & oks[b]
        d = float(np.abs(corrs[a] - corrs[b])[np.ix_(ok, ok)].mean()) if ok.sum() > 1 else np.nan
        pr.append(dict(machine_a=a, machine_b=b, same_group=group_of(a) == group_of(b),
                       n_shared_nonconst=int(ok.sum()), mean_abs_corr_diff=d,
                       const_pattern_jaccard=float(
                           (stats[a]['const'] & stats[b]['const']).sum()
                           / max((stats[a]['const'] | stats[b]['const']).sum(), 1))))
    pr = pd.DataFrame(pr)
    pr.to_csv(OUT / 'machine_pair_similarity.csv', index=False)

    summ = dict(
        public_info='SMD README: 28 machines, 3 groups, 38 dims; no channel names, '
                    'units or scaling procedure published; channels are ch00..ch37.',
        corr_diff_within_group_median=float(pr[pr.same_group].mean_abs_corr_diff.median()),
        corr_diff_across_group_median=float(pr[~pr.same_group].mean_abs_corr_diff.median()),
        corr_diff_by_group={g: float(pr[pr.same_group & pr.machine_a.map(group_of).eq(g)]
                                     .mean_abs_corr_diff.median()) for g in (1, 2, 3)},
        const_jaccard_within_median=float(pr[pr.same_group].const_pattern_jaccard.median()),
        const_jaccard_across_median=float(pr[~pr.same_group].const_pattern_jaccard.median()),
        between_over_within_median_by_group=ca.groupby('group').between_over_within.median().to_dict(),
        channels_between_gt_within_by_group=ca[ca.between_over_within > 1].groupby('group').size().to_dict(),
        scaling=dict(machines_all_ch_min0=int((scal.n_ch_trainval_min0 + scal.n_ch_const_all >= 38).sum()),
                     median_ch_max1_train_or_test=float(scal.n_ch_trainval_max1.median()),
                     machines_with_test_above_1=int((scal.n_ch_test_above_1 > 0).sum())))
    (OUT / 'channel_audit_summary.json').write_text(json.dumps(summ, indent=1, default=float))
    print(json.dumps(summ, indent=1, default=float))
    print(scal.to_string())


if __name__ == '__main__':
    main()
