"""SMD data audit (all 28 machines) — runs before any detector output exists.

Writes ``results/smd_phase1/dataset_audit.csv`` (one row per machine) and
``results/smd_phase1/channel_audit.csv`` (one row per machine × channel).

Usage::
    python -m tests.smd.audit
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from tests.smd.paths import RESULTS
from tests.smd.smd_datasets import (
    N_DIMS, SOURCE_COMMIT, channel_names, group_of, label_events,
    load_interpretation, load_labels, load_test, load_train, machine_ids)

LOW_VAR = 1e-6          # "extremely small variance" audit flag (std on [0,1] data)


def _dup_count(X: np.ndarray) -> int:
    """Number of frames identical to the immediately preceding frame."""
    if len(X) < 2:
        return 0
    return int(np.all(X[1:] == X[:-1], axis=1).sum())


def _dup_any(X: np.ndarray) -> int:
    """Number of frames that duplicate ANY earlier frame (exact)."""
    _, idx = np.unique(X, axis=0, return_index=True)
    return int(len(X) - len(idx))


def main():
    rows, ch_rows = [], []
    for m in machine_ids():
        tr, te, lab = load_train(m), load_test(m), load_labels(m)
        ev = label_events(lab)
        lens = np.array([e - s for s, e in ev]) if ev else np.array([0])
        interp = load_interpretation(m)
        sd_tr, sd_te = tr.std(axis=0), te.std(axis=0)
        const_tr = sd_tr == 0
        const_te = sd_te == 0
        rows.append(dict(
            machine=m, group=group_of(m),
            n_train=len(tr), n_test=len(te), n_label=len(lab),
            d_train=tr.shape[1], d_test=te.shape[1],
            label_len_match=len(lab) == len(te),
            nan_train=int(np.isnan(tr).sum()), nan_test=int(np.isnan(te).sum()),
            inf_train=int(np.isinf(tr).sum()), inf_test=int(np.isinf(te).sum()),
            n_const_train=int(const_tr.sum()), n_const_test=int(const_te.sum()),
            const_train_channels=';'.join(np.array(channel_names())[const_tr]),
            n_const_train_but_varying_test=int((const_tr & ~const_te).sum()),
            n_lowvar_train=int(((sd_tr > 0) & (sd_tr < LOW_VAR)).sum()),
            dup_consecutive_train=_dup_count(tr),
            dup_consecutive_test=_dup_count(te),
            dup_any_train=_dup_any(tr), dup_any_test=_dup_any(te),
            train_min=float(tr.min()), train_max=float(tr.max()),
            test_min=float(te.min()), test_max=float(te.max()),
            n_test_outside_train_range=int(
                ((te < tr.min(axis=0)) | (te > tr.max(axis=0))).any(axis=1).sum()),
            anomaly_ratio=float(lab.mean()), n_events=len(ev),
            event_len_min=int(lens.min()), event_len_median=float(np.median(lens)),
            event_len_max=int(lens.max()),
            n_interpretation_entries=len(interp),
            labels_values=';'.join(map(str, np.unique(lab))),
        ))
        for j, c in enumerate(channel_names()):
            ch_rows.append(dict(
                machine=m, channel=c,
                train_min=tr[:, j].min(), train_max=tr[:, j].max(),
                train_mean=tr[:, j].mean(), train_std=sd_tr[j],
                test_min=te[:, j].min(), test_max=te[:, j].max(),
                test_mean=te[:, j].mean(), test_std=sd_te[j],
                const_train=bool(const_tr[j]), const_test=bool(const_te[j]),
                frac_test_above_train_max=float((te[:, j] > tr[:, j].max()).mean()),
                frac_test_below_train_min=float((te[:, j] < tr[:, j].min()).mean()),
            ))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / 'dataset_audit.csv', index=False)
    pd.DataFrame(ch_rows).to_csv(RESULTS / 'channel_audit.csv', index=False)
    tot = dict(
        source_commit=SOURCE_COMMIT, machines=len(df), dims=N_DIMS,
        train_frames=int(df.n_train.sum()), test_frames=int(df.n_test.sum()),
        anomaly_frames=int((df.anomaly_ratio * df.n_test).round().sum()),
        anomaly_ratio=float((df.anomaly_ratio * df.n_test).sum() / df.n_test.sum()),
        events=int(df.n_events.sum()),
    )
    print(df.to_string())
    print(json.dumps(tot, indent=1))
    (RESULTS / 'dataset_audit_totals.json').write_text(json.dumps(tot, indent=1))


if __name__ == '__main__':
    main()
